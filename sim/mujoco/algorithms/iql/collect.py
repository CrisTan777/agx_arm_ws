"""在 PiPER X MuJoCo 任务中预采集固定的离线训练数据。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, XY_STEP, Placement, sample_start


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-iql-placement"
DEFAULT_DATASET = DEFAULT_RUN / "transitions.npz"
STRATEGIES = ("direct", "recovery", "early_release", "wrong_goal")
SCHEMA_VERSION = 1


def sample_trajectory(env, scenario, strategy, rng):
    """混入不同质量的控制轨迹，奖励始终按场景中真正指定的目标计算。"""
    env.start(scenario)
    other_goal = env.goal_xy * (1.0, -1.0)
    detour_steps = int(rng.integers(3, 8))
    release_step = int(rng.integers(1, 5))
    trajectory = []
    while not env.finished:
        obs = env.observation()
        action = np.zeros(ACTION_SIZE, dtype=np.float32)
        if not env.release_started:
            steer_away = strategy == "recovery" and env.frame < detour_steps
            target = other_goal if strategy == "wrong_goal" or steer_away else env.goal_xy
            error = target - env.block[:2]
            action[:2] = np.clip(error / XY_STEP + rng.normal(0.0, 0.12, 2), -1.0, 1.0)
            release = env.frame >= release_step if strategy == "early_release" else (
                not steer_away and np.linalg.norm(error) < 0.007)
            action[2] = 1.0 if release else -1.0
            if release:
                action[:2] = 0.0
        env.act(action)
        trajectory.append((obs, action, float(env.success), env.observation(), env.finished))
    record = {**asdict(scenario), "strategy": strategy, "success": env.success, "steps": len(trajectory),
              "settled": env.settled, "final_xy": env.block[:2].tolist(), "warnings": env.data.warning.number.tolist()}
    return trajectory, record


def collect(destination, seed, per_strategy):
    rng = np.random.default_rng(seed)
    env = Placement(build_scene(table_goal=True))
    transitions, episode_index, episodes = [], [], []
    for strategy in STRATEGIES:
        for index in range(per_strategy):
            trajectory, episode = sample_trajectory(env, sample_start(rng, side=(-1, 1)[index % 2]), strategy, rng)
            transitions.extend(trajectory)
            episode_index.extend([len(episodes)] * len(trajectory))
            episodes.append(episode)
        successes = sum(row["success"] for row in episodes[-per_strategy:])
        print(f"{strategy}: {successes}/{per_strategy} successful", flush=True)
    obs, action, reward, next_obs, terminal = zip(*transitions, strict=True)
    metadata = {"version": SCHEMA_VERSION, "seed": seed, "per_strategy": per_strategy, "reward": "sparse",
                "mujoco": mujoco.__version__, "episodes": episodes}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        archive = Path(temporary) / "transitions.npz"
        np.savez_compressed(archive, obs=np.asarray(obs, dtype=np.float32), action=np.asarray(action, dtype=np.float32),
                            reward=np.asarray(reward, dtype=np.float32), next_obs=np.asarray(next_obs, dtype=np.float32),
                            terminal=np.asarray(terminal, dtype=bool), episode=np.asarray(episode_index, dtype=np.int32),
                            metadata=json.dumps(metadata))
        destination.hardlink_to(archive)
    print(f"Saved {len(episodes)} episodes / {len(transitions)} decisions to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--seed", type=int, default=9231)
    parser.add_argument("--per-strategy", type=int, default=300)
    args = parser.parse_args()
    if args.per_strategy < 2 or args.per_strategy % 2 or args.seed < 0:
        parser.error("use a positive even trial count and a nonnegative seed")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    collect(args.output, args.seed, args.per_strategy)


if __name__ == "__main__":
    main()
