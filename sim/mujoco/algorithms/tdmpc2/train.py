"""预训练潜空间模型，再用 MPC 收集在线轨迹并继续更新。"""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from sim.mujoco.algorithms.iql.collect import DEFAULT_DATASET
from sim.mujoco.algorithms.iql.train import read_dataset
from sim.mujoco.algorithms.rlpd.train import DEFAULT_SEEDS
from sim.mujoco.algorithms.sac.train import VALIDATION_COUNT, VALIDATION_SEED, episode, paired_starts
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, Placement, sample_start

from .data import OnlineSequences, episode_ends, mixed_windows, take_windows
from .diagnostics import DEFAULT_RUN, HORIZON
from .model import GAMMA, Learner
from .planner import Planner


def store_episode(buffer, transitions):
    obs, action, reward, next_obs, terminal = zip(*transitions, strict=True)
    buffer.add_episode((torch.from_numpy(np.stack(obs)), torch.from_numpy(np.stack(action)),
                        torch.tensor(reward), torch.from_numpy(np.stack(next_obs)), torch.tensor(terminal)))


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start_rng, action_rng = (np.random.default_rng(seed) for seed in np.random.SeedSequence(args.seed).spawn(2))
    replay_rng = torch.Generator().manual_seed(args.seed + 43)
    prior, metadata, digest = read_dataset(args.dataset)
    if metadata["seed"] in (args.seed, VALIDATION_SEED):
        raise ValueError("Prior collection and validation require distinct seeds")
    ends = episode_ends([item["steps"] for item in metadata["episodes"]])
    scene = build_scene(table_goal=True)
    env, validation = Placement(scene), Placement(scene)
    starts = paired_starts(VALIDATION_SEED, VALIDATION_COUNT)
    env.start(sample_start(start_rng))
    obs = env.observation()
    if prior[0].shape[-1] != obs.size:
        raise ValueError("Prior observations must match the placement environment")
    online = OnlineSequences(args.steps, obs.size)
    agent = Learner(obs.size)
    config = vars(args) | {"run": str(args.run.resolve()), "dataset": str(args.dataset.resolve()), "sha256": digest,
                           "dataset_seed": metadata["seed"], "horizon": HORIZON, "gamma": GAMMA,
                           "observation_size": obs.size, "validation_seed": VALIDATION_SEED,
                           "torch": str(torch.__version__), "mujoco": mujoco.__version__}
    train_planner = Planner(agent.model, samples=args.samples, iterations=args.iterations, seed=args.seed, explore=True)
    eval_planner = Planner(agent.model, samples=args.samples, iterations=args.iterations, seed=VALIDATION_SEED)
    output = args.run / f"seed-{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started = time.monotonic()
    for update in range(1, args.pretrain + 1):
        rows = torch.randint(len(ends), (args.batch,), generator=replay_rng)
        losses = agent.update(take_windows(prior, ends, rows, HORIZON))
        if update % 500 == 0 or update == args.pretrain:
            print(f"seed={args.seed} offline_update={update} latent_loss={losses['consistency_loss']:.5f}", flush=True)

    pending = []
    updates = episodes = successes = 0
    losses = {}
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(args.steps + 1):
            if step:
                if env.release_started:
                    action = np.zeros(ACTION_SIZE, dtype=np.float32)
                elif step <= args.warmup:
                    action = action_rng.uniform(-1, 1, ACTION_SIZE).astype(np.float32)
                else:
                    action = train_planner(torch.from_numpy(obs)).numpy()
                env.act(action)
                next_obs = env.observation()
                pending.append((obs, action, float(env.success), next_obs, bool(env.finished)))
                obs = next_obs
                if env.finished:
                    store_episode(online, pending)
                    pending.clear()
                    episodes += 1
                    successes += env.success
                    env.start(sample_start(start_rng))
                    obs = env.observation()
                if step > args.warmup and online.size and step % args.update_every == 0:
                    losses = agent.update(mixed_windows(online, prior, ends, args.batch, HORIZON, replay_rng))
                    updates += 1

            if step % args.evaluate_every == 0 or step == args.steps:
                eval_planner.latency_ms.clear()
                rows = [episode(validation, eval_planner, start) for start in starts]
                metrics = {"step": step, "offline_updates": args.pretrain, "online_updates": updates,
                           "validation_successes": sum(row["success"] for row in rows), "validation_count": len(rows),
                           "validation_settled": sum(row["settled"] for row in rows), "online_buffer_size": online.size,
                           "episodes": episodes, "training_successes": successes,
                           "median_planning_ms": float(np.median(eval_planner.latency_ms)),
                           "elapsed_s": round(time.monotonic() - started, 2), **losses}
                log.write(json.dumps(metrics) + "\n")
                print(f"seed={args.seed} step={step} validation={metrics['validation_successes']}/{len(rows)} "
                      f"settled={metrics['validation_settled']}/{len(rows)} elapsed_s={metrics['elapsed_s']}", flush=True)
    torch.save({"model": agent.model.state_dict(), "config": config, "step": args.steps}, output / "final.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEEDS[0])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--warmup", type=int, default=512)
    parser.add_argument("--pretrain", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--update-every", type=int, default=2)
    parser.add_argument("--evaluate-every", type=int, default=2000)
    args = parser.parse_args()
    if not 0 <= args.warmup < args.steps or args.pretrain < 0 or args.seed < 0 or args.seed == VALIDATION_SEED:
        parser.error("use a valid warmup, pretraining count and training seed")
    if args.batch < 2 or args.batch % 2 or args.samples < 16 or min(args.iterations, args.update_every, args.evaluate_every) < 1:
        parser.error("use an even batch size, at least 16 candidates and positive intervals")
    train(args)


if __name__ == "__main__":
    main()
