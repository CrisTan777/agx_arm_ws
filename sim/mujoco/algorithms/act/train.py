# 从专家示范做行为克隆。ACT 网络与训练损失由 LeRobot 0.4.4 提供。
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from sim.mujoco.datasets.pick_place_chunks import load_episodes, normalization, sample_chunk
from sim.mujoco.datasets.schema import IMAGE_KEY, STATE_KEY, VISUAL_KEY
from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.tasks.pick_place.environment import IMAGE_SIZE, STAGES
from sim.mujoco.tasks.pick_place.vision import VISUAL_DIM


# CHUNK 是模型输出长度。REPLAN 是评估 CLI 的默认执行步数，复测传入 15。
CHUNK = 20
REPLAN = 5
SEED = 123


def make_policy(device, keypoints=False):
    observation = {STATE_KEY: PolicyFeature(FeatureType.STATE, (7,))}
    if keypoints:
        observation[VISUAL_KEY] = PolicyFeature(FeatureType.ENV, (VISUAL_DIM,))
    else:
        observation[IMAGE_KEY] = PolicyFeature(FeatureType.VISUAL, (3, *IMAGE_SIZE))
    configuration = ACTConfig(
        input_features=observation,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        device=str(device), chunk_size=CHUNK, n_action_steps=REPLAN,
        pretrained_backbone_weights=None, dim_model=128, n_heads=4, dim_feedforward=512,
        n_encoder_layers=2, n_vae_encoder_layers=2, latent_dim=16, kl_weight=0.15, dropout=0.05,
    )
    return ACTPolicy(configuration).to(device)


def normalize_image(image):
    # 从 NHWC 的 uint8 像素转成 NCHW 形状的浮点张量，数值范围为 [-1, 1]。
    return image.movedim(-1, -3).float().mul(1 / 127.5).sub(1).contiguous(memory_format=torch.channels_last)


def batches(episodes, stats, batch_size, device, generator, start_frame=0, state_noise=0.0):
    episode, frame, state, action, padding = sample_chunk(episodes, stats, batch_size, CHUNK, generator, start_frame)
    if state_noise:
        # 复测版给归一化的实测状态加噪声，目标动作保持原样。
        state = state + state_noise * torch.randn(state.shape, device=device, generator=generator)
    batch = {
        STATE_KEY: state,
        "action": action,
        "action_is_pad": padding,
    }
    if VISUAL_KEY in episodes:
        batch[VISUAL_KEY] = episodes[VISUAL_KEY][episode, frame]
    else:
        batch[IMAGE_KEY] = normalize_image(episodes["wrist_rgb"][episode, frame])
    return batch


@torch.inference_mode()
def validation_loss(policy, episodes, stats, device, start_frame):
    # 用推理路径 z=0 预测，每次验证重用相同的抽样种子。只对有效动作元素取平均误差。
    policy.eval()
    generator = torch.Generator(device=device).manual_seed(SEED + 1)
    values = []
    for _ in range(5):
        batch = batches(episodes, stats, 32, device, generator, start_frame)
        prediction = policy.predict_action_chunk(batch)
        mask = ~batch["action_is_pad"]
        values.append((prediction - batch["action"]).abs()[mask].mean().item())
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser(description="Train LeRobot ACT from local PiPER X simulations.")
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--motion-only", action="store_true", help="Use fixed reset settling, then train ACT on motion")
    parser.add_argument("--keypoints", action="store_true", help="Use block features from wrist RGB, with fixed settling")
    parser.add_argument("--residual", action="store_true", help="Fit action residuals around the per-frame demo mean")
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    if args.residual and not args.keypoints:
        parser.error("--residual requires --keypoints")
    device = torch.device(args.device)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    generator = torch.Generator(device=device).manual_seed(SEED)
    run = args.run_dir
    manifest = json.loads((run / "manifest.json").read_text())
    training = load_episodes(manifest, "train", device, run, args.keypoints)
    validation = load_episodes(manifest, "validation", device, run, args.keypoints)
    stats = normalization(training, args.residual)
    policy = make_policy(device, args.keypoints)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=4e-4, weight_decay=1e-4)
    motion_only = args.motion_only or args.keypoints
    variant = "residual" if args.residual else "keypoints" if args.keypoints else "motion" if motion_only else "all"
    # 复测版从静置完毕的第 12 帧开始抽样，推理也用检查点中的 start_frame 同步复位流程。
    start_frame = STAGES[0][1] if motion_only else 0
    suffix = "" if variant == "all" else "_" + variant
    log = run / f"train{suffix}.jsonl"
    latest = run / f"act{suffix}_latest.pt"
    best = run / f"act{suffix}_best.pt"
    best_loss = float("inf")
    start_step = 1
    if args.resume:
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        policy.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["sample_rng"].cpu())
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), device)
        best_loss = checkpoint["best_loss"]
        start_step = checkpoint["step"] + 1
    else:
        log.write_text("")
    started = time.monotonic()
    losses = []
    l1_losses = []
    policy.train()
    print(f"Training ACT on {device}; {training['state'].shape[0]} train and {validation['state'].shape[0]} validation episodes", flush=True)
    for step in range(start_step, args.steps + 1):
        batch = batches(training, stats, args.batch_size, device, generator, start_frame,
                        state_noise=0.035 if motion_only else 0.0)
        optimizer.zero_grad(set_to_none=True)
        # 训练时动作标签也进 CVAE 编码器生成 z。总损失为带掩码的动作 L1 加权重 0.15 的 KL。
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, components = policy(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        losses.append(loss.detach().item())
        l1_losses.append(components["l1_loss"])
        if step % args.interval == 0 or step == args.steps:
            score = validation_loss(policy, validation, stats, device, start_frame)
            policy.train()
            row = {"step": step, "train_loss": float(np.mean(losses)), "train_l1": float(np.mean(l1_losses)),
                   "validation_l1": score, "elapsed_s": round(time.monotonic() - started, 2),
                   "batch_size": args.batch_size, "device": str(device)}
            with log.open("a", encoding="utf-8") as file:
                print(json.dumps(row), file=file)
            print(json.dumps(row), flush=True)
            # latest 带优化器和随机数状态，用于续训。best 按验证集的离线动作误差选择。
            checkpoint = {"step": step, "model": policy.state_dict(), "stats": stats,
                          "optimizer": optimizer.state_dict(), "sample_rng": generator.get_state(),
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                          "best_loss": min(best_loss, score), "start_frame": start_frame, "variant": variant}
            temporary = run / f"act_{variant}.tmp.pt"
            torch.save(checkpoint, temporary)
            temporary.replace(latest)
            if score < best_loss or args.keypoints:
                keys = ("step", "model", "stats", "best_loss", "start_frame", "variant")
                weights = {key: checkpoint[key] for key in keys}
                if args.keypoints:
                    torch.save(weights, temporary)
                    temporary.replace(run / f"act_{variant}_step_{step:06d}.pt")
                if score < best_loss:
                    best_loss = score
                    torch.save(weights, temporary)
                    temporary.replace(best)
            losses.clear()
            l1_losses.clear()


if __name__ == "__main__":
    main()
