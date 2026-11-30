"""用独立的观测空间动力学检验留出回合的一步与五步预测。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sim.mujoco.algorithms.iql.collect import DEFAULT_DATASET
from sim.mujoco.algorithms.iql.train import read_dataset
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX

from .data import episode_ends, take_windows


DEFAULT_RUN = DEFAULT_DATASET.parent.parent / "piper-x-tdmpc2-placement"
BLOCK_POSITION = slice(7, 10)
POSITION_SCALE_MM = 120.0
HORIZON = 5


class StatePredictor(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(observation_size + ACTION_SIZE, 128), nn.LayerNorm(128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, observation_size))

    def forward(self, obs, actions):
        return obs + self.net(torch.cat((obs, actions), dim=-1))

    def rollout(self, obs, actions):
        predictions = []
        for action in actions.unbind(dim=1):
            obs = self(obs, action)
            predictions.append(obs)
        return torch.stack(predictions, dim=1)


def episode_split(metadata, seed):
    """用回合编号划分完整轨迹，再构造可用的五步起点。"""
    lengths = torch.tensor([row["steps"] for row in metadata["episodes"]])
    if len(lengths) < 2:
        raise ValueError("Prediction diagnostics require at least two complete episodes")
    permutation = np.random.default_rng(seed).permutation(len(lengths))
    count = max(1, len(lengths) // 5)
    validation = torch.zeros(len(lengths), dtype=torch.bool)
    validation[permutation[:count]] = True
    held_out = validation.repeat_interleave(lengths)
    ends = episode_ends(lengths)
    complete = torch.arange(len(ends)) + HORIZON - 1 <= ends
    train_ids = torch.where(complete & ~held_out)[0]
    val_ids = torch.where(complete & held_out)[0]
    if not len(train_ids) or not len(val_ids):
        raise ValueError("Both episode splits need complete five-step windows")
    return train_ids, val_ids, ends, np.sort(permutation[:count]).tolist()


@torch.inference_mode()
def diagnose(model, fields, ends, starts):
    records = []
    for rows in starts.split(512):
        obs, actions, _, next_obs, _, _ = take_windows(fields, ends, rows, HORIZON)
        predictions = model.rollout(obs, actions)
        actual = next_obs[..., BLOCK_POSITION]
        predicted_error = (predictions[..., BLOCK_POSITION] - actual).norm(dim=-1) * POSITION_SCALE_MM
        hold_error = (obs[:, None, BLOCK_POSITION] - actual).norm(dim=-1) * POSITION_SCALE_MM
        crosses_release = (obs[:, RELEASE_PHASE_INDEX] < .5) & (next_obs[:, -1, RELEASE_PHASE_INDEX] >= .5)
        records.append((predicted_error, hold_error, crosses_release))
    learned, persistence, release = (torch.cat(values) for values in zip(*records, strict=True))
    groups = {"all": torch.ones_like(release), "release_crossing": release}
    return {name: {"windows": int(mask.sum()), "model_mae_euclidean_mm": learned[mask].mean(dim=0).tolist(),
                   "persistence_mae_euclidean_mm": persistence[mask].mean(dim=0).tolist()}
            for name, mask in groups.items() if mask.any()}


def plot_metrics(path, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 3.4), layout="constrained", squeeze=False)
    display = {"all": "All held-out windows", "release_crossing": "Windows crossing release"}
    steps = range(1, HORIZON + 1)
    for axis, (name, values) in zip(axes[0], metrics.items(), strict=True):
        axis.plot(steps, values["model_mae_euclidean_mm"], "o-", label="Learned dynamics", color="#126658")
        axis.plot(steps, values["persistence_mae_euclidean_mm"], "o--", label="Hold last position", color="#9b5429")
        axis.set(title=display[name], xlabel="Prediction step", ylabel="Mean block position error (mm)", xticks=list(steps))
        axis.grid(alpha=.23)
        axis.legend(frameon=False)
    figure.savefig(path, dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN / "diagnostics")
    parser.add_argument("--seed", type=int, default=9419)
    parser.add_argument("--updates", type=int, default=2500)
    args = parser.parse_args()
    if args.updates < 1 or args.seed < 0:
        parser.error("use positive updates and a nonnegative seed")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    fields, metadata, digest = read_dataset(args.dataset)
    train_ids, val_ids, ends, validation_episodes = episode_split(metadata, args.seed)
    model = StatePredictor(fields[0].shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-4)
    for update in range(1, args.updates + 1):
        starts = train_ids[torch.randint(len(train_ids), (128,))]
        obs, action, _, actual, _, _ = take_windows(fields, ends, starts, HORIZON)
        predicted = model.rollout(obs, action)
        loss = F.smooth_l1_loss(predicted, actual) + F.mse_loss(predicted[..., BLOCK_POSITION], actual[..., BLOCK_POSITION])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % 500 == 0 or update == args.updates:
            print(f"prediction update={update} loss={float(loss.detach()):.5f}", flush=True)
    metrics = diagnose(model, fields, ends, val_ids)
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"sha256": digest, "split_seed": args.seed, "updates": args.updates,
              "train_episodes": len(metadata["episodes"]) - len(validation_episodes),
              "validation_episodes": validation_episodes, "train_windows": len(train_ids), "metrics": metrics}
    (args.output / "prediction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), args.output / "dynamics.pt")
    plot_metrics(args.output / "prediction_error.png", metrics)


if __name__ == "__main__":
    main()
