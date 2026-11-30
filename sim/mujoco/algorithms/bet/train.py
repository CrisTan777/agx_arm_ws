"""用相同演示训练分块 BeT 和 MLP 均方回归对照。"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from sim.mujoco.algorithms.mlp.policy import MLPPolicy
from sim.mujoco.datasets.collect_detours import DEFAULT_RUN

from .data import ACTION_DIM, CHUNK, OBSERVATION_DIM, load_dataset
from .policy import BehaviorTransformer, fit_centers, masked_mse, nearest, training_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--clusters", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=6203)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.clusters, args.batch_size) < 1:
        parser.error("steps, clusters and batch size must be positive")
    if (args.run / "weights.pt").exists():
        parser.error("weights already exist; choose a new --run")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    manifest = (args.run / "manifest.json").read_bytes()
    obs, chunks, mask, train, validation, stats = load_dataset(args.run, json.loads(manifest), device)
    centers = fit_centers(chunks[train].flatten(0, 1), args.clusters, generator)
    labels = nearest(chunks, centers)
    bet = BehaviorTransformer(args.clusters).to(device)
    mlp = MLPPolicy(OBSERVATION_DIM, CHUNK, ACTION_DIM).to(device)
    optimizer = torch.optim.AdamW([*bet.parameters(), *mlp.parameters()], lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=6e-5)
    train_indices = torch.tensor(train, device=device)
    with (args.run / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            batch = train_indices[torch.randint(len(train), (args.batch_size,), device=device, generator=generator)]
            inputs = obs[batch].clone()
            inputs[..., :ACTION_DIM] += 0.012 * torch.randn(inputs[..., :ACTION_DIM].shape, device=device,
                                                          generator=generator)
            loss, _, _ = training_loss(bet, inputs, chunks[batch], labels[batch], centers, mask)
            baseline_loss = masked_mse(mlp(inputs), chunks[batch], mask)
            optimizer.zero_grad(set_to_none=True)
            (loss + baseline_loss).backward()
            torch.nn.utils.clip_grad_norm_(bet.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step % 500 == 0 or step == args.steps:
                bet.eval()
                with torch.no_grad():
                    val_loss, focal, offset = training_loss(bet, obs[validation], chunks[validation], labels[validation],
                                                            centers, mask)
                    val_mlp = masked_mse(mlp(obs[validation]), chunks[validation], mask)
                row = {"step": step, "train_bet": loss.item(), "train_mlp": baseline_loss.item(),
                       "validation_bet": val_loss.item(), "validation_focal": focal.item(),
                       "validation_offset_mse": offset.item(), "validation_mlp_mse": val_mlp.item()}
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                bet.train()
    torch.save({"bet": bet.state_dict(), "mlp": mlp.state_dict(), "centers": centers, "stats": stats,
                "steps": args.steps, "seed": args.seed, "batch_size": args.batch_size,
                "manifest_sha256": hashlib.sha256(manifest).hexdigest()}, args.run / "weights.pt")


if __name__ == "__main__":
    main()
