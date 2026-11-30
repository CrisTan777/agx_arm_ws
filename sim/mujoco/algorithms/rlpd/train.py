"""在同一 MuJoCo 任务中训练纯在线对照和带先验数据的 RLPD。"""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from sim.mujoco.algorithms.iql.collect import DEFAULT_DATASET
from sim.mujoco.algorithms.iql.train import read_dataset
from sim.mujoco.algorithms.sac.train import VALIDATION_COUNT, VALIDATION_SEED, episode, paired_starts
from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, Placement, sample_start

from .policy import CRITIC_COUNT, CRITIC_WIDTH, GAMMA, INITIAL_ALPHA, LEARNING_RATE, TARGET_HEADS, TAU, RLPD
from .replay import OnlineReplay, sample_batch


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-rlpd-placement"
MODES = ("online", "rlpd")
DEFAULT_SEEDS = (9311, 9312, 9313)


def training_action(env, actor, obs, action_rng, random):
    if env.release_started:
        return np.zeros(ACTION_SIZE, dtype=np.float32)
    if random:
        return action_rng.uniform(-1, 1, ACTION_SIZE).astype(np.float32)
    with torch.inference_mode():
        return actor.sample(torch.from_numpy(obs))[0].numpy()


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start_rng, action_rng, target_rng = (np.random.default_rng(seed)
                                         for seed in np.random.SeedSequence(args.seed).spawn(3))
    online_rng = torch.Generator().manual_seed(args.seed + 21)
    prior_rng = torch.Generator().manual_seed(args.seed + 43)
    scene = build_scene(table_goal=True)
    env, validation = Placement(scene), Placement(scene)
    starts = paired_starts(VALIDATION_SEED, VALIDATION_COUNT)
    env.start(sample_start(start_rng))
    obs = env.observation()
    prior = None
    provenance = None
    if args.mode == "rlpd":
        prior, metadata, sha256 = read_dataset(args.dataset)
        if prior[0].shape[1] != obs.size or metadata["seed"] in (args.seed, VALIDATION_SEED):
            raise ValueError("Prior data must match the task and use a separate collection seed")
        provenance = {"path": str(args.dataset.resolve()), "sha256": sha256, "seed": metadata["seed"],
                      "episodes": len(metadata["episodes"]), "transitions": len(prior[0])}
    replay = OnlineReplay(args.capacity, obs.size)
    agent = RLPD(obs.size)

    output = args.run / f"seed-{args.seed}" / args.mode
    output.mkdir(parents=True, exist_ok=False)
    config = {key: value for key, value in vars(args).items() if key != "dataset"}
    config.update(run=str(args.run.resolve()), prior=provenance, prior_fraction=0.5 if prior else 0.0,
                  validation_seed=VALIDATION_SEED, validation_count=VALIDATION_COUNT, observation_size=obs.size,
                  gamma=GAMMA, target_rate=TAU, learning_rate=LEARNING_RATE, critic_count=CRITIC_COUNT,
                  critic_width=CRITIC_WIDTH, target_heads=TARGET_HEADS, initial_alpha=INITIAL_ALPHA,
                  backup_entropy=False, reward="sparse", torch=str(torch.__version__), mujoco=mujoco.__version__)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started = time.monotonic()
    updates = prior_rows = training_episodes = training_successes = 0
    losses = {}
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(args.steps + 1):
            if step:
                action = training_action(env, agent.actor, obs, action_rng, random=step <= args.warmup)
                env.act(action)
                next_obs = env.observation()
                replay.add(obs, action, float(env.success), next_obs, env.finished)
                obs = next_obs
                if env.finished:
                    training_episodes += 1
                    training_successes += env.success
                    env.start(sample_start(start_rng))
                    obs = env.observation()
                if step > args.warmup:
                    for _ in range(args.utd):
                        batch, prior_count = sample_batch(replay, prior, args.batch, online_rng, prior_rng)
                        critic_loss, mean_target_abs = agent.update_critic(batch, target_rng)
                        prior_rows += prior_count
                    updates += args.utd
                    actor_loss, alpha = agent.update_actor(batch[0])
                    losses = {"critic_loss": critic_loss, "mean_target_abs": mean_target_abs,
                              "actor_loss": actor_loss, "alpha": alpha}
            if step % args.evaluate_every == 0 or step == args.steps:
                rows = [episode(validation, agent.actor.command, start) for start in starts]
                metrics = {"step": step, "critic_updates": updates, "actor_updates": max(step - args.warmup, 0),
                           "prior_rows": prior_rows, "sampled_rows": updates * args.batch,
                           "validation_successes": sum(row["success"] for row in rows),
                           "validation_count": len(rows), "validation_settled": sum(row["settled"] for row in rows),
                           "validation_warnings": sum(any(row["warnings"]) for row in rows),
                           "training_episodes": training_episodes, "training_successes": training_successes,
                           "seconds": round(time.monotonic() - started, 2), **losses}
                log.write(json.dumps(metrics) + "\n")
                print(f"{args.mode} seed={args.seed} step={step} "
                      f"validation={metrics['validation_successes']}/{len(rows)} seconds={metrics['seconds']}", flush=True)
    torch.save({"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict(), "config": config, "step": args.steps},
               output / "final.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEEDS[0])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--warmup", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=50000)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--evaluate-every", type=int, default=1000)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.batch, args.capacity, args.utd, args.evaluate_every) < 1 or args.batch % 2:
        parser.error("use positive training sizes and an even batch size")
    if args.steps <= args.warmup or args.seed < 0 or args.seed == VALIDATION_SEED:
        parser.error("steps must exceed warmup and the training seed must differ from validation")
    train(args)


if __name__ == "__main__":
    main()
