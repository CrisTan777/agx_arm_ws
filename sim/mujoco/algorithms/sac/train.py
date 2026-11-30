"""从抓稳方块开始训练桌面放置。三组共享 MuJoCo 任务与连续动作 SAC。"""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, EPISODE_STEPS, Placement, condition_observation, sample_start

from .policy import GAMMA, LEARNING_RATE, TAU, SAC
from .replay import Replay, Transition


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-sac-placement"
MODES = ("dense", "sparse", "her")
VALIDATION_SEED = 7159
VALIDATION_COUNT = 24
HER_PROBABILITY = 0.8


def paired_starts(seed, count, region="train"):
    rng = np.random.default_rng(seed)
    return [sample_start(rng, region, side=-1 if index % 2 == 0 else 1) for index in range(count)]


@torch.inference_mode()
def episode(env, policy, scenario, capture=None):
    env.start(scenario)
    if capture:
        capture(env, np.zeros(ACTION_SIZE, dtype=np.float32))
    while not env.finished:
        action = policy(torch.from_numpy(env.observation())).numpy()
        env.act(action)
        if capture:
            capture(env, action)
    return {"success": env.success, "settled": env.settled, "dropped": bool(env.dropped), "steps": env.frame,
            "distance_m": float(np.linalg.norm(env.block[:2] - env.goal_xy)), "block_final_m": env.block.tolist(),
            "warnings": env.data.warning.number.tolist()}


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start_rng, action_rng, replay_rng = (np.random.default_rng(seed)
                                       for seed in np.random.SeedSequence(args.seed).spawn(3))
    scene = build_scene(table_goal=True)
    env, validation = Placement(scene), Placement(scene)
    starts = paired_starts(VALIDATION_SEED, VALIDATION_COUNT)
    env.start(sample_start(start_rng))
    state = env.physical_observation()
    state_size, obs_size = state.size, env.observation().size
    replay = Replay(args.capacity, state_size)
    agent = SAC(obs_size)
    output = args.run / f"seed-{args.seed}" / args.mode
    output.mkdir(parents=True, exist_ok=False)
    her_probability = HER_PROBABILITY if args.mode == "her" else 0.0
    config = vars(args) | {"run": str(args.run.resolve()), "observation_size": obs_size, "gamma": GAMMA, "tau": TAU,
                           "learning_rate": LEARNING_RATE, "her_probability": her_probability,
                           "validation_seed": VALIDATION_SEED, "validation_count": VALIDATION_COUNT,
                           "torch": str(torch.__version__), "mujoco": mujoco.__version__}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    transitions = []
    episode_count = training_successes = relabeled_rows = sampled_rows = 0
    losses = None
    started = time.monotonic()
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(args.steps + 1):
            if step:
                xy = env.block[:2].copy()
                if env.release_started:
                    action = np.zeros(ACTION_SIZE, dtype=np.float32)
                elif step <= args.warmup:
                    action = action_rng.uniform(-1, 1, ACTION_SIZE).astype(np.float32)
                else:
                    with torch.inference_mode():
                        obs = condition_observation(state, xy, env.goal_xy)
                        action, _ = agent.actor.sample(torch.from_numpy(obs))
                        action = action.numpy()
                env.act(action)
                next_state = env.physical_observation()
                transitions.append(Transition(state, next_state, xy, env.block[:2].copy(), action, env.settled))
                state = next_state
                if env.finished:
                    replay.add_episode(transitions, env.goal_xy)
                    transitions.clear()
                    episode_count += 1
                    training_successes += env.success
                    env.start(sample_start(start_rng))
                    state = env.physical_observation()

                if step >= args.warmup and replay.size >= args.batch and step % args.update_every == 0:
                    batch, relabeled = replay.sample(replay_rng, args.batch, dense=args.mode == "dense",
                                                     her_probability=her_probability)
                    losses = agent.update(batch)
                    relabeled_rows += relabeled
                    sampled_rows += args.batch

            if step % args.evaluate_every == 0 or step == args.steps:
                results = [episode(validation, agent.actor.command, start) for start in starts]
                metrics = {"step": step, "validation_successes": sum(item["success"] for item in results),
                           "validation_count": len(results), "validation_settled": sum(item["settled"] for item in results),
                           "validation_distance_m": float(np.mean([item["distance_m"] for item in results])),
                           "training_episodes": episode_count, "training_successes": training_successes,
                           "replay_size": replay.size, "sampled_rows": sampled_rows, "relabeled_rows": relabeled_rows,
                           "seconds": round(time.monotonic() - started, 2)}
                if losses is not None:
                    metrics.update(zip(("critic_loss", "actor_loss", "alpha"), losses, strict=True))
                log.write(json.dumps(metrics) + "\n")
                print(f"{args.mode} seed={args.seed} step={step}: "
                      f"validation={metrics['validation_successes']}/{len(results)} "
                      f"settled={metrics['validation_settled']}/{len(results)} "
                      f"seconds={metrics['seconds']}", flush=True)

    torch.save({"actor": agent.actor.state_dict(), "config": config, "step": args.steps}, output / "final.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=7621)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--update-every", type=int, default=2)
    parser.add_argument("--evaluate-every", type=int, default=2500)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.batch, args.capacity, args.update_every, args.evaluate_every) < 1:
        parser.error("training sizes and intervals must be positive")
    if args.warmup > args.steps or args.capacity < max(args.batch, EPISODE_STEPS):
        parser.error("warmup must fit within steps and replay capacity must fit an episode and a batch")
    if args.seed < 0 or args.seed == VALIDATION_SEED:
        parser.error("training needs a nonnegative seed distinct from validation")
    train(args)


if __name__ == "__main__":
    main()
