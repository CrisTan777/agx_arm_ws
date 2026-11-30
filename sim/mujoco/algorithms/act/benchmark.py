import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import IMAGE_SIZE, PickPlace, expert_plan
from sim.mujoco.tasks.pick_place.rollout import rollout
from sim.mujoco.tasks.pick_place.sampling import BENCHMARK_BOXES, BENCHMARK_SEED

from .evaluate import ClosedLoop


DEFAULT_RUN = RUN / "conditioned"
REPLAN_OPTIONS = (5, 10, 15)
FINAL_SEED = BENCHMARK_SEED


def counts(trials):
    return {"trials": len(trials), "lifted": sum(result["lifted"] for result in trials),
            "success": sum(result["success"] for result in trials),
            "warning_trials": sum(any(result["warnings"]) for result in trials)}


def selection_file(run, variant):
    return run / ("selection.json" if variant == "keypoints" else f"selection_{variant}.json")


def choose(run, env, renderer, device, variant):
    manifest = json.loads((run / "manifest.json").read_text())
    starts = [row["start_xy_m"] for row in manifest["episodes"] if row["split"] == "validation"]
    offline = {row["step"]: row["validation_l1"] for row in map(json.loads,
               (run / f"train_{variant}.jsonl").read_text().splitlines())}
    candidates = []
    for checkpoint in sorted(run.glob(f"act_{variant}_step_*.pt")):
        agent = ClosedLoop(checkpoint, device, REPLAN_OPTIONS[0])
        for replan in REPLAN_OPTIONS:
            agent.replan = replan
            trials = [rollout(env, renderer, agent, "act", xy) for xy in starts]
            result = {"checkpoint": checkpoint.name, "step": agent.step, "replan": replan,
                      "validation_l1": offline[agent.step], **counts(trials)}
            candidates.append(result)
            print(json.dumps(result), flush=True)
    if not candidates:
        raise ValueError(f"No candidate checkpoints in {run}")
    selected = max(candidates, key=lambda row: (row["success"], row["lifted"], -row["warning_trials"],
                                                -row["validation_l1"], -row["replan"]))
    output = {"selected": selected, "candidates": candidates, "validation_start_xy_m": starts}
    selection_file(run, variant).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Selected", json.dumps(selected), flush=True)


def compare(run, output, env, renderer, device, count, seed, videos, variant):
    selected = json.loads(selection_file(run, "keypoints").read_text())["selected"]
    previous = ClosedLoop(RUN / "act_motion_best.pt", device, 15)
    improved = ClosedLoop(run / selected["checkpoint"], device, selected["replan"])
    env.reset((0.44, 0))
    replay, _ = expert_plan(env)
    methods = {"expert": ("expert", None), "replay": ("replay", replay),
               "rgb_act": ("act", previous), "keypoint_act": ("act", improved)}
    checkpoints = {"rgb_act": {"step": previous.step, "replan": 15}, "keypoint_act": selected}
    target = "keypoint_act"
    if variant == "residual":
        target = "residual_act"
        selected = json.loads(selection_file(run, variant).read_text())["selected"]
        improved = ClosedLoop(run / selected["checkpoint"], device, selected["replan"])
        methods[target] = ("act", improved)
        checkpoints[target] = selected
    boxes = BENCHMARK_BOXES
    rng = np.random.default_rng(seed)
    starts = {name: rng.uniform(*box, size=(count, 2)) for name, box in boxes.items()}
    output.mkdir(parents=True, exist_ok=False)
    trials = []
    summary = {}
    for split, positions in starts.items():
        summary[split] = {}
        for label, (mode, policy) in methods.items():
            current = []
            for index, xy in enumerate(positions):
                result = rollout(env, renderer, policy, mode, xy)
                current.append({"split": split, "method": label, "trial": index,
                                "start_xy_m": xy.tolist(), **result})
            trials.extend(current)
            summary[split][label] = counts(current)
            print(split, label, summary[split][label], flush=True)
    examples = {}
    if videos:
        held_out = [row for row in trials if row["split"] == "held_out_x"]
        baseline = {row["trial"]: row["success"] for row in held_out if row["method"] == "rgb_act"}
        improved_rows = [row for row in held_out if row["method"] == target]
        matched = next((row for row in improved_rows if row["success"] and not baseline[row["trial"]]),
                       improved_rows[0])
        for label in ("rgb_act", target):
            mode, policy = methods[label]
            filename = f"{label}.mp4"
            result = rollout(env, renderer, policy, mode, matched["start_xy_m"], output / filename)
            examples[label] = {"file": filename, "split": "held_out_x", "trial": matched["trial"],
                               "start_xy_m": matched["start_xy_m"], **result}
        failures = [row for row in trials if row["method"] == target and not row["success"]]
        failure = next((row for row in failures if row["split"] == "extrapolation"), failures[0] if failures else None)
        if failure:
            filename = f"{target}_failure.mp4"
            result = rollout(env, renderer, improved, "act", failure["start_xy_m"], output / filename)
            examples[f"{target}_failure"] = {"file": filename, "split": failure["split"],
                                                "trial": failure["trial"],
                                                "start_xy_m": failure["start_xy_m"], **result}
    result = {"seed": seed, "boxes_m": boxes, "checkpoints": checkpoints,
              "summary": summary, "videos": examples, "trials": trials}
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Select and compare PiPER X ACT policies with closed-loop rollouts.")
    parser.add_argument("mode", choices=("select", "compare"))
    parser.add_argument("--variant", choices=("keypoints", "residual"), default="keypoints")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=40, help="Test starts per spatial group")
    parser.add_argument("--seed", type=int, default=FINAL_SEED)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.mode == "compare" and args.variant == "residual" and args.output is None:
        parser.error("residual comparison requires --output")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = PickPlace(build_scene())
    with mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]) as renderer:
        if args.mode == "select":
            choose(args.run_dir, env, renderer, device, args.variant)
        else:
            compare(args.run_dir, args.output or args.run_dir / "benchmark", env, renderer,
                    device, args.count, args.seed, not args.no_video, args.variant)


if __name__ == "__main__":
    main()
