"""训练 MLP 和 Diffusion Policy，保存闭环验证可重选的检查点。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from sim.mujoco.datasets.pick_place_chunks import load_episodes, normalization, sample_chunk
from sim.mujoco.datasets.schema import VISUAL_KEY
from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN

from .chunks import CHUNK, DDIM_STEPS, POLICIES, START_FRAME, make_policy
from .diffusion.schedule import CosineSchedule, sample_actions


DEFAULT_DATASET = RUN / "conditioned"
DEFAULT_OUTPUT = RUN.parent / "piper-x-chunks"


def inputs(episodes, stats, batch_size, generator, state_noise=0):
    episode, frame, state, actions, padding = sample_chunk(
        episodes, stats, batch_size, CHUNK, generator, START_FRAME)
    if state_noise:
        state = state + state_noise * torch.randn(state.shape, device=state.device, generator=generator)
    observation = torch.cat((state, episodes[VISUAL_KEY][episode, frame]), dim=-1)
    return observation, actions, padding


def masked_mean(errors, padding):
    """损失按有效动作数归一化，避免尾部占位帧影响梯度和验证指标。"""
    return errors.masked_fill(padding[..., None], 0).sum() / ((~padding).sum() * errors.shape[-1])


@torch.inference_mode()
def validation_l1(policy, method, episodes, stats, schedule, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    validation_batches = []
    ddim_steps = schedule.ddim(DDIM_STEPS)
    for _ in range(5):
        observation, actions, padding = inputs(episodes, stats, 48, generator)
        if method == "diffusion":
            noise = torch.randn(actions.shape, device=device, generator=generator)
            predicted = sample_actions(policy, observation, noise, ddim_steps)
        else:
            predicted = policy(observation)
        validation_batches.append(masked_mean((predicted - actions).abs(), padding))
    return torch.stack(validation_batches).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=POLICIES)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--interval", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.batch_size) < 1:
        parser.error("steps, interval and batch size must be positive")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise_generator = torch.Generator(device=device).manual_seed(args.seed + 2)
    manifest_bytes = (args.dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    output = args.output / args.method
    output.mkdir(parents=True, exist_ok=False)
    metadata = vars(args) | {"dataset": str(args.dataset.resolve()), "output": str(output.resolve()),
                             "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                             "torch": str(torch.__version__)}
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    training = load_episodes(manifest, "train", device, args.dataset, keypoints=True)
    validation = load_episodes(manifest, "validation", device, args.dataset, keypoints=True)
    stats = normalization(training, residual=True)
    policy = make_policy(args.method).to(device)
    diffusion = args.method == "diffusion"
    ema = AveragedModel(policy, multi_avg_fn=get_ema_multi_avg_fn(0.995)) if diffusion else None
    schedule = CosineSchedule(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=4e-4, weight_decay=1e-4)
    running_loss = torch.zeros((), device=device)
    logged_step = 0
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            observation, actions, padding = inputs(training, stats, args.batch_size, generator, state_noise=0.012)
            if diffusion:
                timestep = torch.randint(schedule.training_steps, (len(actions),), device=device,
                                         generator=noise_generator)
                noise = torch.randn(actions.shape, device=device, generator=noise_generator)
                noisy_actions, target = schedule.training_pair(actions, timestep, noise)
                errors = (policy(observation, noisy_actions, timestep) - target).square()
            else:
                errors = (policy(observation) - actions).abs()
            loss = masked_mean(errors, padding)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update_parameters(policy)
            running_loss += loss.detach()
            if step % 500 == 0 or step % args.interval == 0 or step == args.steps:
                evaluation_policy = ema.module if ema is not None else policy
                evaluation_policy.eval()
                held_out_l1 = validation_l1(evaluation_policy, args.method, validation, stats,
                                            schedule, device, args.seed + 1)
                row = {"step": step, "train_loss": running_loss.item() / (step - logged_step),
                       "validation_l1": held_out_l1}
                running_loss.zero_()
                logged_step = step
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                if step % args.interval == 0 or step == args.steps:
                    torch.save({"model": evaluation_policy.state_dict(), "stats": stats, "method": args.method,
                                "step": step, "start_frame": START_FRAME, "chunk": CHUNK,
                                "manifest_sha256": metadata["manifest_sha256"]}, output / f"step_{step:06d}.pt")
                policy.train()


if __name__ == "__main__":
    main()
