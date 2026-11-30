"""按验证抓放结果选权重，然后在配对起点上评测 MLP、Diffusion 和残差 ACT。"""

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

from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import HORIZON, IMAGE_SIZE, PickPlace, frames_for
from sim.mujoco.tasks.pick_place.rollout import rollout
from sim.mujoco.tasks.pick_place.sampling import BENCHMARK_BOXES, BENCHMARK_SEED
from sim.mujoco.tasks.pick_place.vision import block_features, visual_observation

from .chunks import ACTION_DIM, CHUNK, DDIM_STEPS, POLICIES, REPLAN, START_FRAME, make_policy
from .diffusion.schedule import CosineSchedule, sample_actions
from .train_chunks import DEFAULT_DATASET, DEFAULT_OUTPUT


class ClosedLoopChunk:
    """同一闭环执行器支持直接回归和迭代去噪两种动作块。"""

    def __init__(self, checkpoint, device, manifest_hash, sampling_steps):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if (saved["manifest_sha256"] != manifest_hash or saved["chunk"] != CHUNK
                or saved["start_frame"] != START_FRAME):
            raise ValueError(f"Dataset or action interface mismatch: {checkpoint}")
        self.method = saved["method"]
        self.step = saved["step"]
        self.policy = make_policy(self.method).to(device)
        self.policy.load_state_dict(saved["model"])
        self.policy.eval()
        self.stats = saved["stats"]
        self.device = device
        self.seed = 0
        self.generator = torch.Generator(device=device)
        self.ddim = CosineSchedule(device).ddim(sampling_steps) if self.method == "diffusion" else None
        self.offsets = torch.arange(REPLAN, device=device)
        self.reset()

    def reset(self):
        """清空执行队列、首帧特征和噪声状态，保证配对试次可重放。"""
        self.queue = deque()
        self.initial = None
        self.generator.manual_seed(self.seed)

    @torch.inference_mode()
    def __call__(self, frame, env, renderer):
        if frame < START_FRAME:
            return env.ready
        if not self.queue:
            current = block_features(frames_for(env, renderer, "wrist_rgb"))
            if self.initial is None:
                self.initial = current
            features = visual_observation(self.initial, current, frame)
            state = torch.as_tensor(env.state(), device=self.device)
            state = (state - self.stats["state_mean"]) / self.stats["state_std"]
            observation = torch.cat((state, torch.as_tensor(features, device=self.device)))[None]
            if self.ddim:
                noise = torch.randn((1, CHUNK, ACTION_DIM), device=self.device, generator=self.generator)
                chunk = sample_actions(self.policy, observation, noise, self.ddim)
            else:
                chunk = self.policy(observation)
            frames = (frame + self.offsets).clamp_max(HORIZON - 1)
            commands = chunk[0, :REPLAN] * self.stats["action_std"][frames] + self.stats["action_mean"][frames]
            self.queue.extend(commands.cpu().numpy())
        return self.queue.popleft()


def counts(trials):
    return {"trials": len(trials), "lifted": sum(row["lifted"] for row in trials),
            "success": sum(row["success"] for row in trials),
            "warning_trials": sum(any(row["warnings"]) for row in trials)}


def run_trial(env, renderer, method, agent, xy, seed, video=None):
    if isinstance(agent, ClosedLoopChunk):
        agent.seed = seed
    return rollout(env, renderer, agent, method, xy, video)


def select(args, env, renderer, device, manifest_hash, manifest):
    starts = [row["start_xy_m"] for row in manifest["episodes"] if row["split"] == "validation"]
    if not starts:
        raise ValueError("No validation starts in the dataset manifest")
    for method in args.methods:
        folder = args.output / method
        offline = {row["step"]: row["validation_l1"] for row in map(json.loads,
                   (folder / "train.jsonl").read_text().splitlines())}
        candidates = []
        for checkpoint in sorted(folder.glob("step_*.pt")):
            agent = ClosedLoopChunk(checkpoint, device, manifest_hash, args.ddim_steps)
            trials = [run_trial(env, renderer, method, agent, xy, args.noise_seed + index)
                      for index, xy in enumerate(starts)]
            row = {"checkpoint": checkpoint.name, "step": agent.step,
                   "validation_l1": offline[agent.step], **counts(trials)}
            candidates.append(row)
            print(method, row, flush=True)
        if not candidates:
            raise ValueError(f"No checkpoints in {folder}")
        selected = max(candidates, key=lambda row: (row["success"], row["lifted"], -row["warning_trials"],
                                                    -row["validation_l1"]))
        selection = {"selected": selected, "candidates": candidates, "validation_start_xy_m": starts,
                     "manifest_sha256": manifest_hash, "replan": REPLAN, "device": str(device),
                     "ddim_steps": args.ddim_steps if method == "diffusion" else None,
                     "noise_seed": args.noise_seed if method == "diffusion" else None}
        (folder / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")


def compare(args, env, renderer, device, manifest_hash):
    methods = {}
    checkpoints = {}
    for method in args.methods:
        folder = args.output / method
        selection = json.loads((folder / "selection.json").read_text())
        selected = selection["selected"]
        sampling_steps = selection["ddim_steps"] or DDIM_STEPS
        methods[method] = ClosedLoopChunk(folder / selected["checkpoint"], device, manifest_hash, sampling_steps)
        checkpoints[method] = {**selected, "replan": REPLAN, "ddim_steps": selection["ddim_steps"]}
    if args.with_act:
        from .act.evaluate import ClosedLoop

        selected = json.loads((args.dataset / "selection_residual.json").read_text())["selected"]
        if selected["replan"] != REPLAN:
            raise ValueError("ACT selection uses a different action execution length")
        methods["residual_act"] = ClosedLoop(args.dataset / selected["checkpoint"], device, REPLAN)
        checkpoints["residual_act"] = selected

    rng = np.random.default_rng(args.seed)
    starts = {name: rng.uniform(*box, size=(args.count, 2)) for name, box in BENCHMARK_BOXES.items()}
    output = args.results or (args.output / "benchmark")
    output.mkdir(parents=True, exist_ok=False)
    summary, trials = {}, []
    for group_index, (group, positions) in enumerate(starts.items()):
        summary[group] = {}
        for method, agent in methods.items():
            current = []
            for index, xy in enumerate(positions):
                noise_seed = args.noise_seed + group_index * args.count + index
                result = run_trial(env, renderer, method, agent, xy, noise_seed)
                current.append({"split": group, "trial": index, "method": method,
                                "noise_seed": noise_seed if method == "diffusion" else None,
                                "start_xy_m": xy.tolist(), **result})
            trials.extend(current)
            summary[group][method] = counts(current)
            print(group, method, summary[group][method], flush=True)

    examples = {}
    if not args.no_video:
        example_ids = [("held_out_x", 0, "held_out")]
        for method in args.methods:
            failure = next((row for row in trials if row["method"] == method and row["split"] == "extrapolation"
                            and not row["success"]), None)
            if failure is not None:
                example = (failure["split"], failure["trial"], "failure_" + method)
                if all(previous[:2] != example[:2] for previous in example_ids):
                    example_ids.append(example)
        for group, index, label in example_ids:
            for row in (row for row in trials if row["split"] == group and row["trial"] == index):
                method = row["method"]
                filename = f"{label}_{method}.mp4"
                result = run_trial(env, renderer, method, methods[method], row["start_xy_m"], row["noise_seed"] or 0,
                                   output / filename)
                examples[filename] = {**row, **result}
    report = {"seed": args.seed, "noise_seed_base": args.noise_seed, "manifest_sha256": manifest_hash,
              "device": str(device), "boxes_m": BENCHMARK_BOXES, "checkpoints": checkpoints,
              "summary": summary, "trials": trials, "videos": examples}
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "compare"))
    parser.add_argument("--methods", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Training output directory")
    parser.add_argument("--results", type=Path, help="New directory for compare output")
    parser.add_argument("--count", type=int, default=40, help="Test starts per region")
    parser.add_argument("--seed", type=int, default=BENCHMARK_SEED)
    parser.add_argument("--noise-seed", type=int, default=60311)
    parser.add_argument("--ddim-steps", type=int, default=DDIM_STEPS, help="Sampling steps for validation selection")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--with-act", action="store_true", help="Add the previously selected residual ACT in compare")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1 or not 2 <= args.ddim_steps <= CosineSchedule.training_steps:
        parser.error("--count must be positive and --ddim-steps must be between 2 and 100")
    torch.set_num_threads(1 if args.device == "cpu" else min(4, os.cpu_count() or 1))
    device = torch.device(args.device)
    manifest_bytes = (args.dataset / "manifest.json").read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    env = PickPlace(build_scene())
    with mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]) as renderer:
        if args.mode == "select":
            select(args, env, renderer, device, manifest_hash, json.loads(manifest_bytes))
        else:
            compare(args, env, renderer, device, manifest_hash)


if __name__ == "__main__":
    main()
