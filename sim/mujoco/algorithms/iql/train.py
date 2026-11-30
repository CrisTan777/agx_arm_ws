"""从固定 NPZ 训练行为克隆和 IQL，输出数据摘要、学习日志和模型。"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from sim.mujoco.algorithms.sac.policy import GAMMA, LEARNING_RATE, TAU
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX

from .collect import DEFAULT_DATASET, DEFAULT_RUN, SCHEMA_VERSION
from .policy import Actor, IQL, imitation_loss


MODES = ("bc", "iql")
ARRAYS = ("obs", "action", "reward", "next_obs", "terminal")


def read_dataset(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with np.load(source, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            obs, action, reward, next_obs, terminal = (archive[key] for key in ARRAYS)
            episode = archive["episode"]
    count = len(obs)
    if (metadata["version"] != SCHEMA_VERSION or metadata["reward"] != "sparse" or count < 1
            or obs.ndim != 2 or obs.shape[1] < abs(RELEASE_PHASE_INDEX) or obs.shape != next_obs.shape
            or action.shape != (count, ACTION_SIZE) or reward.shape != (count,)
            or episode.shape != (count,) or terminal.shape != (count,) or terminal.dtype != np.bool_
            or not np.all((reward == 0) | ((reward == 1) & terminal))
            or not all(np.isfinite(values).all() for values in (obs, action, next_obs))
            or (np.abs(action) > 1).any()):
        raise ValueError(f"Invalid placement dataset: {path}")
    lengths = np.asarray([row["steps"] for row in metadata["episodes"]], dtype=np.int64)
    if ((lengths <= 0).any() or sum(lengths) != count
            or not np.array_equal(np.flatnonzero(terminal), lengths.cumsum() - 1)
            or not np.array_equal(episode, np.repeat(np.arange(len(lengths)), lengths))):
        raise ValueError(f"Invalid episode boundaries: {path}")
    floats = (torch.from_numpy(values.astype(np.float32, copy=False)) for values in (obs, action, reward, next_obs))
    return (*floats, torch.from_numpy(terminal)), metadata, digest


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    batch_rng = torch.Generator().manual_seed(args.seed)
    tensors, metadata, digest = read_dataset(args.dataset)
    count, observation_size = tensors[0].shape
    actor = Actor(observation_size)
    optimizer = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    agent = IQL(observation_size, args.expectile, args.inverse_temperature, args.max_weight) if args.mode == "iql" else None
    output = args.run / f"seed-{args.seed}" / args.mode
    output.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {"run": str(args.run.resolve()), "dataset": str(args.dataset.resolve()), "sha256": digest,
                           "transitions": count, "episodes": len(metadata["episodes"]), "observation_size": observation_size,
                           "gamma": GAMMA, "target_rate": TAU, "learning_rate": LEARNING_RATE, "torch": str(torch.__version__)}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    started = time.monotonic()
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for update in range(1, args.updates + 1):
            rows = torch.randint(count, (args.batch,), generator=batch_rng)
            obs, action, reward, next_obs, terminal = (data[rows] for data in tensors)
            weights, metrics = (agent.update(obs, action, reward, next_obs, terminal) if agent
                                else (torch.ones_like(reward), {}))
            active = obs[:, RELEASE_PHASE_INDEX] < 0.5
            actor_loss = imitation_loss(actor(obs), action, active, weights)
            optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            optimizer.step()
            if update % args.log_every == 0 or update == args.updates:
                mean_weight = float((weights * active).sum() / active.sum().clamp(min=1))
                metrics.update(update=update, actor_loss=float(actor_loss.detach()), mean_actor_weight=mean_weight,
                               seconds=round(time.monotonic() - started, 2))
                log.write(json.dumps(metrics) + "\n")
                print(f"{args.mode} seed={args.seed} update={update} actor_loss={metrics['actor_loss']:.4f}", flush=True)

    checkpoint = {"actor": actor.state_dict(), "config": config}
    if agent:
        checkpoint.update(critic=agent.target.state_dict(), value=agent.value.state_dict())
    torch.save(checkpoint, output / "final.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=9241)
    parser.add_argument("--updates", type=int, default=18000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--inverse-temperature", type=float, default=10.0)
    parser.add_argument("--max-weight", type=float, default=100.0)
    args = parser.parse_args()
    if min(args.updates, args.batch, args.log_every) < 1 or args.seed < 0:
        parser.error("use positive training sizes and a nonnegative seed")
    if not (0.5 < args.expectile < 1 and np.isfinite(args.inverse_temperature) and args.inverse_temperature > 0
            and np.isfinite(args.max_weight) and args.max_weight >= 1):
        parser.error("use .5 < expectile < 1, a positive inverse temperature, and a maximum weight of at least 1")
    train(args)


if __name__ == "__main__":
    main()
