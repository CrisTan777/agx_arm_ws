"""固定方块起点，重置策略并改变分岔处的采样种子。"""

import argparse
import hashlib
import json
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.algorithms.mlp.policy import MLPPolicy
from sim.mujoco.datasets.collect_detours import DEFAULT_RUN
from sim.mujoco.tasks.pick_place.detour import ROUTES, START_BOX, DetourPickPlace
from sim.mujoco.tasks.pick_place.environment import IMAGE_SIZE, frames_for
from sim.mujoco.tasks.pick_place.rollout import rollout
from sim.mujoco.tasks.pick_place.vision import block_features

from .data import ACTION_DIM, CHUNK, DECISIONS, DURATIONS, OBSERVATION_DIM, START_FRAME, TRANSFER_START, observations
from .policy import BehaviorTransformer


class DetourAgent:
    """路口执行完整动作块。其余决策时刻只执行到下次观测。"""

    def __init__(self, weights, device):
        self.device = device
        self.centers = weights["centers"]
        self.stats = weights["stats"]
        self.bet = BehaviorTransformer(len(self.centers)).to(device).eval()
        self.bet.load_state_dict(weights["bet"])
        self.mlp = MLPPolicy(OBSERVATION_DIM, CHUNK, ACTION_DIM).to(device).eval()
        self.mlp.load_state_dict(weights["mlp"])
        self.generator = torch.Generator(device="cpu")
        self.method = "bet_sample"
        self.seed = 0

    def reset(self):
        self.history = []
        self.commands = deque()
        self.initial_features = None
        self.branch = None
        self.generator.manual_seed(self.seed)

    @torch.inference_mode()
    def __call__(self, frame, env, renderer):
        if frame < START_FRAME:
            return env.ready
        if not self.commands:
            if self.initial_features is None:
                image = frames_for(env, renderer, "wrist_rgb")
                self.initial_features = torch.as_tensor(block_features(image), device=self.device)
            state = torch.as_tensor(env.state(), device=self.device)
            current = observations(state, self.initial_features, torch.tensor(frame, device=self.device), self.stats)
            duration = DURATIONS[len(self.history)]
            self.history.append(current)
            if self.method == "mlp":
                chunk = self.mlp(current[None])[0]
            else:
                scores, offsets = self.bet(torch.stack(self.history)[None])
                probabilities = scores[0, -1].softmax(-1).cpu()
                if frame == TRANSFER_START and self.method == "bet_sample":
                    label = torch.multinomial(probabilities, 1, generator=self.generator).item()
                else:
                    label = probabilities.argmax().item()
                chunk = self.centers[label] + offsets[0, -1, label]
                if frame == TRANSFER_START:
                    self.branch = {"class": label, "probabilities": probabilities.tolist()}
            time = slice(frame, frame + duration)
            commands = self.stats["action_mean"][time] + chunk[:duration] * self.stats["action_std"][time]
            self.commands.extend(commands.cpu().numpy())
        return self.commands.popleft()


def trial(env, renderer, agent, method, start, seed, video=None):
    agent.method, agent.seed = method, seed
    result = rollout(env, renderer, agent, method, start, video)
    return {**result, "branch": agent.branch}


def record_examples(output, rows, env, renderer, agent):
    successful_routes = {}
    for row in rows:
        if row["method"] == "bet_sample" and row["success"]:
            successful_routes.setdefault(row["start_index"], set()).add(row["route"])
    common = next((index for index, routes in successful_routes.items() if routes == set(ROUTES)), None)
    if common is None:
        return {}
    candidates = [row for row in rows if row["start_index"] == common]
    examples = {f"bet_{route}": next(row for row in candidates if row["method"] == "bet_sample"
                                    and row["success"] and row["route"] == route) for route in ROUTES}
    examples["mlp"] = next(row for row in candidates if row["method"] == "mlp")
    for name, row in examples.items():
        video = output / f"{name}.mp4"
        replay = trial(env, renderer, agent, row["method"], row["start_xy_m"], row["seed"], video)
        if replay["success"] != row["success"] or replay["route"] != row["route"]:
            raise RuntimeError(f"Replay outcome changed for {name}")
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--starts", type=int, default=20)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=6301)
    parser.add_argument("--noise-seed", type=int, default=6401)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if min(args.starts, args.samples) < 1:
        parser.error("starts and samples must be positive")

    torch.set_num_threads(1)
    device = torch.device(args.device)
    weights = torch.load(args.run / "weights.pt", map_location=device, weights_only=True)
    manifest = (args.run / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != weights["manifest_sha256"]:
        raise ValueError("Weights and demonstration manifest do not match")
    output = args.output or args.run / "benchmark"
    output.mkdir(parents=True, exist_ok=False)
    agent = DetourAgent(weights, device)
    env = DetourPickPlace()
    rng = np.random.default_rng(args.seed)
    starts = rng.uniform(*START_BOX, size=(args.starts, 2))
    rows, summary = [], {}
    with mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]) as renderer:
        for method, repeat in (("mlp", 1), ("bet_greedy", 1), ("bet_sample", args.samples)):
            current, covered = [], 0
            for start_index, start in enumerate(starts):
                routes = set()
                for sample in range(repeat):
                    seed = args.noise_seed + start_index * args.samples + sample
                    result = trial(env, renderer, agent, method, start, seed)
                    if result["success"]:
                        routes.add(result["route"])
                    current.append({"method": method, "start_index": start_index, "sample": sample,
                                    "start_xy_m": start.tolist(), "seed": seed, **result})
                covered += routes == set(ROUTES)
            summary[method] = {"trials": len(current), "starts": len(starts), "both_routes_at_start": covered,
                               "success": sum(row["success"] for row in current),
                               "lifted": sum(row["lifted"] for row in current),
                               "placed": sum(row["placed"] for row in current),
                               "post_contact": sum(row["post_contact"] for row in current),
                               **{route: sum(row["success"] and row["route"] == route for row in current)
                                  for route in ROUTES}}
            rows.extend(current)
            print(method, summary[method], flush=True)
        examples = {} if args.no_video else record_examples(output, rows, env, renderer, agent)
    report = {"seed": args.seed, "noise_seed": args.noise_seed, "device": str(device), "decisions": DECISIONS,
              "summary": summary, "trials": rows, "examples": examples}
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
