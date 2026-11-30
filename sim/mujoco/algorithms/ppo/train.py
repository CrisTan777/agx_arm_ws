"""在 MuJoCo 中采样，计算 GAE，再对当前采样批次做 PPO 更新。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.lift import MODES, Lift, sample_start
from sim.mujoco.tasks.pick_place.wrist_lift import WRIST_MODES, WristLift, sample_wrist_start

from .policy import ActorCritic, advantages, clipped_policy_loss, log_probability


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-ppo-lift"
DEFAULT_WRIST_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-ppo-wrist-lift"


def reset_training(env, generator, curriculum, sampler=sample_start):
    scenario = sampler(generator)
    if not curriculum:
        env.start(scenario)
        return
    stage = "pregrasp"
    draw = generator.random()
    if draw < 0.65 * curriculum:
        stage = "grasped"
    elif draw < 0.85 * curriculum:
        stage = "near"
    env.start(scenario, stage)


@torch.inference_mode()
def get_batch(policy, envs, observation, mode, generator, steps, ongoing_returns, curriculum, sampler=sample_start):
    count = len(envs)
    obs = torch.empty(steps, *observation.shape)
    latents = torch.empty(steps, count, 4)
    rewards, values, old_log_prob = (torch.empty(steps, count) for _ in range(3))
    dones = torch.empty(steps, count, dtype=torch.bool)
    completed = []
    for index in range(steps):
        obs[index] = torch.from_numpy(observation)
        distribution = policy.distribution(obs[index])
        latents[index] = distribution.sample()
        old_log_prob[index] = log_probability(distribution, latents[index])
        values[index] = policy.value(obs[index])
        commands = latents[index].tanh().numpy()
        for env_index, env in enumerate(envs):
            reward, done = env.act(commands[env_index], mode)
            rewards[index, env_index] = reward
            dones[index, env_index] = done
            ongoing_returns[env_index] += reward
            if done:
                completed.append((float(ongoing_returns[env_index]), env.success))
                ongoing_returns[env_index] = 0
                reset_training(env, generator, curriculum, sampler)
            observation[env_index] = env.observation(mode)
    bootstrap = policy.value(torch.from_numpy(observation))
    estimated, targets = advantages(rewards, values, dones, bootstrap)
    return (obs.flatten(0, 1), latents.flatten(0, 1), old_log_prob.flatten(),
            estimated.flatten(), targets.flatten()), completed


def update(policy, optimizer, batch, epochs, minibatch):
    obs, latents, old_log_prob, advantage, targets = batch
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    diagnostics = []
    for _ in range(epochs):
        for indices in torch.randperm(len(obs)).split(minibatch):
            distribution = policy.distribution(obs[indices])
            log_prob = log_probability(distribution, latents[indices])
            actor, clip_fraction = clipped_policy_loss(log_prob, old_log_prob[indices], advantage[indices])
            critic = F.mse_loss(policy.value(obs[indices]), targets[indices])
            latent_entropy = distribution.entropy().sum(-1).mean()
            loss = actor + 0.5 * critic - 0.003 * latent_entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            diagnostics.append(clip_fraction.detach())
    return torch.stack(diagnostics).mean().item()


@torch.inference_mode()
def validate(policy, env, scenarios, mode):
    results = []
    for scenario in scenarios:
        env.start(scenario)
        episode_return = 0.0
        while not env.finished:
            action = policy.command(torch.from_numpy(env.observation(mode))).numpy()
            reward, _ = env.act(action, mode)
            episode_return += reward
        results.append((env.success, episode_return))
    return sum(success for success, _ in results), float(np.mean([reward for _, reward in results]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, *WRIST_MODES))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--envs", type=int, default=12)
    parser.add_argument("--rollout", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatch", type=int, default=192)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--curriculum-updates", type=int, default=70,
                        help="Fade out easy starts over this many PPO updates; zero disables them")
    parser.add_argument("--seed", type=int, default=7103)
    args = parser.parse_args()
    if min(args.updates, args.envs, args.rollout, args.epochs, args.minibatch, args.validate_every) < 1:
        parser.error("training sizes and intervals must be positive")
    if args.curriculum_updates < 0:
        parser.error("--curriculum-updates must be non-negative")
    wrist = args.mode in WRIST_MODES
    args.run = args.run or (DEFAULT_WRIST_RUN if wrist else DEFAULT_RUN)
    with ExitStack() as renderers:
        train(args, wrist, renderers)


def train(args, wrist, renderers):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    validation_rng = np.random.default_rng(args.seed + 71)
    sampler = sample_wrist_start if wrist else sample_start
    scenarios = [sampler(validation_rng) for _ in range(20)]
    scene = build_scene()
    robots = [WristLift(scene, renderers) if wrist else Lift(scene) for _ in range(args.envs + 1)]
    envs, validation = robots[:-1], robots[-1]
    for env in envs:
        reset_training(env, generator, float(args.mode == "ppo" and args.curriculum_updates > 0), sampler)
    obs = np.stack([env.observation(args.mode) for env in envs])
    returns = np.zeros(args.envs)
    policy = ActorCritic(args.mode, obs.shape[-1])
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    output = args.run / args.mode
    output.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {"run": str(args.run.resolve()), "validation_starts": len(scenarios),
                           "validation_seed": args.seed + 71, "torch": str(torch.__version__),
                           "observation_size": obs.shape[-1]}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best = (-1, float("-inf"))
    started = time.monotonic()
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for iteration in range(args.updates + 1):
            metrics = {}
            if iteration:
                curriculum = 0.0
                if args.mode == "ppo" and args.curriculum_updates:
                    curriculum = max(0.0, 1 - (iteration - 1) / args.curriculum_updates)
                rollout, completed = get_batch(policy, envs, obs, args.mode, generator, args.rollout, returns,
                                               curriculum, sampler)
                clip_fraction = update(policy, optimizer, rollout, args.epochs, args.minibatch)
                metrics = {"episodes": len(completed), "clip_fraction": clip_fraction, "curriculum": curriculum}
                if completed:
                    metrics |= {"rollout_return": float(np.mean([row[0] for row in completed])),
                                "rollout_success": float(np.mean([row[1] for row in completed]))}
            if iteration % args.validate_every == 0 or iteration == args.updates:
                hits, average_return = validate(policy, validation, scenarios, args.mode)
                metrics |= {"validation_success": hits, "validation_return": average_return}
                saved = {"mode": args.mode, "state": policy.state_dict(), "update": iteration, "config": config}
                if (hits, average_return) > best:
                    best = (hits, average_return)
                    torch.save(saved, output / "best.pt")
                if iteration == args.updates:
                    torch.save(saved, output / "last.pt")
            row = {"update": iteration, "steps": iteration * args.envs * args.rollout,
                   "elapsed_s": round(time.monotonic() - started, 2), **metrics}
            log.write(json.dumps(row) + "\n")
            if "validation_success" in metrics:
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
