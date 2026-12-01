"""微调 SmolVLA 的动作专家，用独立布局的动作误差选权重。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from lerobot.utils.constants import ACTION
from sim.mujoco.tasks.pick_place.instruction import COMMANDS, HORIZON

from ..collect import DEFAULT_RUN
from .data import DEFAULT_OUTPUT, load_manifest, load_split
from .grounded_xy import load_grounder, residual_targets
from .policy import BASE_REVISION, VLM_REVISION, autocast, load_policy, make_batch


def tensors(arrays, device):
    return {name: torch.from_numpy(values).to(device) for name, values in arrays.items()}


def statistics(train):
    stats = {}
    for key, field in (("state", "states"), ("action", "actions")):
        flat = train[field].flatten(0, 2)
        stats[f"{key}_mean"] = flat.mean(dim=0)
        stats[f"{key}_scale"] = flat.std(dim=0).clamp_min(1e-4)
    return stats


def sample(data, prompts, stats, count, chunk, generator, progress_only):
    device = data["images"].device
    layouts = torch.randint(len(data["images"]), (count,), generator=generator, device=device)
    commands = torch.randint(len(COMMANDS), (count,), generator=generator, device=device)
    steps = torch.randint(HORIZON, (count,), generator=generator, device=device)
    # 只取当前回合的动作。尾部不足一块时重复最后一步，作为停稳目标。
    offsets = (steps[:, None] + torch.arange(chunk, device=device)).clamp_max(HORIZON - 1)
    actions = data["actions"][layouts[:, None], commands[:, None], offsets]
    batch = make_batch(data["images"][layouts], data["states"][layouts, commands, steps], commands, prompts, stats, progress_only)
    batch[ACTION] = (actions - stats["action_mean"]) / stats["action_scale"]
    return batch


@torch.no_grad()
def validate(policy, dataset, prompts, stats, batch_size, device, progress_only):
    policy.eval()
    generator = torch.Generator(device=device).manual_seed(82711)
    scores = []
    for _ in range(8):
        data = sample(dataset, prompts, stats, batch_size, policy.config.chunk_size, generator, progress_only)
        shape = (*data[ACTION].shape[:2], policy.config.max_action_dim)
        noise = torch.randn(shape, generator=generator, device=device)
        with autocast(device):
            predicted = policy.predict_action_chunk(data, noise=noise)
        scores.append(float((predicted - data[ACTION]).abs().mean()))
    return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN / "dataset")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "fit")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--flow-steps", type=int, default=5)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=73227)
    parser.add_argument("--progress-only", action="store_true", help="屏蔽关节和开口，仅保留回合进度")
    parser.add_argument("--grounded-xy", action="store_true", help="用语言条件 ACT 的定位头提供 XY 参考，学习水平残差")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.chunk, args.flow_steps, args.validate_every) < 1:
        parser.error("步数和批量需要正数")
    if args.image_size < 64 or args.image_size % 64:
        parser.error("图像尺寸需要是 64 的正整数倍")
    if args.output.exists():
        parser.error(f"输出已存在：{args.output}")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    manifest, digest = load_manifest(args.source)
    policy, prompts = load_policy(device, args.chunk, args.image_size, args.flow_steps)
    train, validation = [tensors(load_split(args.source, manifest, split)[1], device) for split in ("train", "validation")]
    grounding_sha256 = None
    if args.grounded_xy:
        grounder, grounding_sha256 = load_grounder(args.source, device)
        train, validation = [residual_targets(data, grounder) for data in (train, validation)]
    stats = statistics(train)
    parameters = {name: value for name, value in policy.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-4, betas=(.9, .95), weight_decay=1e-10)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    settings = {"manifest_sha256": digest, "base_revision": BASE_REVISION, "vlm_revision": VLM_REVISION,
                "steps": args.steps, "chunk": args.chunk, "image_size": args.image_size, "batch_size": args.batch_size,
                "seed": args.seed, "flow_steps": args.flow_steps, "progress_only": args.progress_only,
                "grounding_sha256": grounding_sha256,
                "trainable_parameters": sum(p.numel() for p in parameters.values()),
                "total_parameters": sum(p.numel() for p in policy.parameters()), "torch": str(torch.__version__),
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)}
    args.output.mkdir(parents=True)
    start = perf_counter()
    best_score = float("inf")
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        loss_total, loss_count = 0., 0
        for step in range(1, args.steps + 1):
            policy.train()
            batch = sample(train, prompts, stats, args.batch_size, args.chunk, generator, args.progress_only)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss, _ = policy(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite flow loss at update {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters.values(), 10.)
            optimizer.step()
            loss_total += float(loss.detach())
            loss_count += 1
            if step == 1 or step % args.validate_every == 0 or step == args.steps:
                score = validate(policy, validation, prompts, stats, args.batch_size, device, args.progress_only)
                row = {"step": step, "flow_loss": loss_total / loss_count, "validation_action_mae": score,
                       "seconds": perf_counter() - start, "allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
                       if device.type == "cuda" else None}
                loss_total, loss_count = 0., 0
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if score < best_score:
                    best_score = score
                    checkpoint = {"settings": settings, "metrics": row,
                                  "stats": {name: value.cpu() for name, value in stats.items()},
                                  "weights": {name: value.detach().cpu() for name, value in parameters.items()}}
                    temporary = args.output / ".best.pt"
                    torch.save(checkpoint, temporary)
                    temporary.replace(args.output / "best.pt")


if __name__ == "__main__":
    main()
