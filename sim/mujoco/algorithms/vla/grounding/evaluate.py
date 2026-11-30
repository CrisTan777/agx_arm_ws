"""同一开局轮换属性词和目标区，比较选物与抓放。"""

import argparse
from dataclasses import asdict
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.tasks.pick_place.attribute_grasp import COMMANDS, DESCRIPTORS, SPLIT_SEEDS, AttributeGrasp, intended_objects, make_scenes
from sim.mujoco.tasks.pick_place.object_grasp import IMAGE_SIDE

from ..grasp.evaluate import rollout
from ..grasp.perception import sense
from .perception import DEFAULT_RUN, associate, detect
from .ranker import AttributeRanker
from .visuals import plot_results, save_replay


@torch.inference_mode()
def select(model, features):
    """仅使用候选视觉特征和两个词索引给出三个方法的选择。"""
    values = torch.as_tensor(features, dtype=torch.float32).expand(len(DESCRIPTORS), -1, -1)
    scores = model(values, torch.arange(len(DESCRIPTORS))).numpy()
    learned = scores.argmax(axis=1)
    return {"rule": features[:, :2].argmax(axis=0), "learned": learned,
            "constant_text": np.repeat(learned[0], len(DESCRIPTORS))}, scores


def evaluate(scenes, model):
    rows, observations = [], []
    for specs, group in groupby(enumerate(scenes), key=lambda item: item[1].objects):
        env = AttributeGrasp(specs)
        with mujoco.Renderer(env.model, height=IMAGE_SIDE, width=IMAGE_SIDE) as renderer:
            for index, scene in group:
                env.start(scene)
                observation = sense(env, renderer)
                intended = intended_objects(scene)
                issue = None
                try:
                    candidates = detect(observation)
                except ValueError as error:
                    candidates = None
                    issue = str(error)
                if candidates is not None:
                    choices, scores = select(model, candidates.features)
                    try:
                        identities = associate(candidates, env.data.xpos[env.object_ids, :2])
                    except ValueError as error:
                        identities = None
                        issue = str(error)
                else:
                    choices = {method: (None, None) for method in ("rule", "learned", "constant_text")}
                    scores, identities = None, None
                observations.append({"layout": index, "issue": issue,
                                     "features_m": None if candidates is None else candidates.features.tolist(),
                                     "candidate_objects": None if identities is None else identities.tolist(),
                                     "learned_scores": None if scores is None else scores.tolist()})
                for description, target in enumerate(intended):
                    for zone in range(2):
                        for method, prediction in choices.items():
                            choice = prediction[description]
                            pose = None if choice is None else candidates.poses[choice]
                            selected = bool(choice is not None and identities is not None and identities[choice] == target)
                            outcome = rollout(env, scene, pose, target, zone)
                            command = 2 * description + zone
                            rows.append({"layout": index, "method": method, "description": description,
                                         "zone": zone, "command": COMMANDS[command], "target_object": int(target),
                                         "candidate": None if choice is None else int(choice), "selected": selected,
                                         "pose": None if pose is None else pose.tolist(), **outcome,
                                         "success": selected and outcome["success"]})
                if (index + 1) % 8 == 0 or index + 1 == len(scenes):
                    print(f"{index + 1}/{len(scenes)} layouts", flush=True)
    return rows, observations


def summarize(rows):
    summaries = {}
    for method, group in groupby(sorted(rows, key=lambda row: row["method"]), key=lambda row: row["method"]):
        records = list(group)
        pairs = {}
        for row in records:
            pairs.setdefault((row["layout"], row["zone"]), []).append(row)
        summaries[method] = {"trials": len(records), "pairs": len(pairs),
                             **{key: sum(row[key] for row in records) for key in ("selected", "picked", "success")},
                             "both_selected": sum(all(row["selected"] for row in pair) for pair in pairs.values()),
                             "both_success": sum(all(row["success"] for row in pair) for pair in pairs.values())}
    return summaries


def replay_pair(rows):
    pairs = {}
    for row in rows:
        if row["method"] == "learned":
            pairs.setdefault((row["layout"], row["zone"]), []).append(row)
    return max(pairs.values(), key=lambda pair: sum(row["success"] for row in pair))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--layouts", type=int, default=48)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    try:
        scenes = make_scenes(args.split, args.layouts)
    except ValueError as error:
        parser.error(str(error))
    destination = args.output or args.run / ("benchmark" if args.split == "test" else "benchmark-validation")
    if destination.exists():
        parser.error(f"输出已存在 {destination}")
    checkpoint_path = args.run / "fit/ranker.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = AttributeRanker()
    model.load_state_dict(checkpoint["state"])
    model.eval()
    rows, observations = evaluate(scenes, model)
    summaries = summarize(rows)
    for method, stats in summaries.items():
        print(f"{method}: selected {stats['selected']}/{stats['trials']}, success {stats['success']}/{stats['trials']}, "
              f"both successful {stats['both_success']}/{stats['pairs']}", flush=True)
    example = None if args.no_video else replay_pair(rows)
    report = {"split": args.split, "seed": SPLIT_SEEDS[args.split], "scenes": [asdict(scene) for scene in scenes],
              "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(), "epoch": checkpoint["epoch"],
              "summary": summaries, "observations": observations, "rows": rows,
              "replay": None if example is None else {"layout": example[0]["layout"], "zone": example[0]["zone"]}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as stage:
        output = Path(stage)
        (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_results(output / "benchmark.png", summaries, args.split)
        if example is not None:
            save_replay(output, scenes[example[0]["layout"]], example)
        output.rename(destination)


if __name__ == "__main__":
    main()
