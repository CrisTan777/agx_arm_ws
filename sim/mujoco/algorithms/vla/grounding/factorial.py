"""用长和高独立变化的 MuJoCo 场景测量相对属性排序。"""

import argparse
from dataclasses import asdict
import hashlib
from io import BytesIO
from itertools import chain, product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.paths import ROOT
from sim.mujoco.tasks.pick_place.attribute_factorial import ASSIGNMENTS, FAMILY_COUNTS, FAMILY_SEEDS, make_families
from sim.mujoco.tasks.pick_place.attribute_grasp import COMMANDS, DESCRIPTORS, AttributeGrasp, intended_objects
from sim.mujoco.tasks.pick_place.instruction import DESTINATIONS
from sim.mujoco.tasks.pick_place.object_grasp import IMAGE_SIDE

from ..grasp.evaluate import rollout
from ..grasp.perception import sense
from .evaluate import select
from .factorial_report import METHODS, counterfactuals, plot_results, save_replays, summarize
from .perception import DEFAULT_RUN, FEATURES, associate, detect
from .ranker import AttributeRanker
from .train import collect, fit


DEFAULT_OUTPUT = ROOT / "runs/piper-x-attribute-factorial"
DEFAULT_FROZEN = DEFAULT_RUN / "fit/ranker.pt"


def load_ranker(checkpoint):
    model = AttributeRanker()
    model.load_state_dict(checkpoint["state"])
    return model.eval()


def evaluate(families, frozen, retrained):
    """每个开局只感知一次。每一种候选和目标区组合只运行一次控制器。"""
    rows, observations, scenes = [], [], {}
    for index, family in enumerate(families, 1):
        for winners, scene in zip(ASSIGNMENTS, family.scenes(), strict=True):
            longer, taller = winners
            layout = f"{family.name}_{longer}{taller}"
            scenes[layout] = scene
            env = AttributeGrasp(scene.objects)
            env.start(scene)
            with mujoco.Renderer(env.model, height=IMAGE_SIDE, width=IMAGE_SIDE) as renderer:
                observation = sense(env, renderer)
            candidates, identities, issue = None, None, None
            try:
                candidates = detect(observation)
                identities = associate(candidates, env.data.xpos[env.object_ids, :2])
            except ValueError as error:
                issue = str(error)

            scores = None
            if candidates is None:
                choices = {method: (None,) * len(DESCRIPTORS) for method in METHODS}
            else:
                frozen_choices, frozen_scores = select(frozen, candidates.features)
                new_choices, new_scores = select(retrained, candidates.features)
                choices = {"frozen": frozen_choices["learned"], "retrained": new_choices["learned"],
                           "rule": new_choices["rule"], "constant_text": new_choices["constant_text"]}
                scores = {"frozen": frozen_scores.tolist(), "retrained": new_scores.tolist()}

            layout_type = "shared_winner" if longer == taller else "different_winners"
            observations.append({"layout": layout, "family": family.name, "layout_type": layout_type,
                                 "scene": asdict(scene), "issue": issue,
                                 "features_m": None if candidates is None else candidates.features.tolist(),
                                 "candidate_objects": None if identities is None else identities.tolist(), "scores": scores})
            executed = {}
            for description, target in enumerate(intended_objects(scene).tolist()):
                for zone, method in product(range(len(DESTINATIONS)), METHODS):
                    choice = choices[method][description]
                    pose = None if choice is None else candidates.poses[choice].tolist()
                    chosen_object = None if choice is None or identities is None else int(identities[choice])
                    selected = chosen_object == target
                    # 控制器只读取所选位姿和目的地。结束后可以用两个物体分别打分。
                    if (choice, zone) not in executed:
                        executed[choice, zone] = (rollout(env, scene, pose, 0, zone), env.outcome(1, zone))
                    outcome = executed[choice, zone][target]
                    rows.append({"layout": layout, "family": family.name, "layout_type": layout_type,
                                 "method": method, "description": description, "zone": zone,
                                 "command": COMMANDS[description * len(DESTINATIONS) + zone],
                                 "target_object": target, "selected_object": chosen_object,
                                 "candidate": None if choice is None else int(choice), "pose": pose,
                                 "selected": selected, **outcome, "success": selected and outcome["success"]})
        print(f"evaluated {index}/{len(families)} test families", flush=True)
    return rows, observations, scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--test-families", type=int, default=FAMILY_COUNTS["test"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=52939)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.test_families <= FAMILY_COUNTS["test"]:
        parser.error(f"训练轮数须为正数，测试家族数须为 1 至 {FAMILY_COUNTS['test']}")
    if args.output.exists() or not args.frozen.is_file():
        parser.error(f"需要不存在的输出目录和已存在的旧模型：{args.output} / {args.frozen}")

    frozen_data = args.frozen.read_bytes()
    frozen_checkpoint = torch.load(BytesIO(frozen_data), map_location="cpu", weights_only=True)
    frozen = load_ranker(frozen_checkpoint)
    splits = make_families()
    splits["test"] = splits["test"][:args.test_families]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as stage:
        output = Path(stage)
        datasets = {}
        for split in ("train", "validation"):
            scenes = list(chain.from_iterable(family.scenes() for family in splits[split]))
            datasets[split] = collect(scenes)
            np.savez_compressed(output / f"{split}.npz", **datasets[split])
            print(f"collected {len(scenes)} {split} layouts", flush=True)
        checkpoint, history = fit(datasets["train"], datasets["validation"], args.epochs, args.seed)
        torch.save(checkpoint, output / "ranker.pt")
        (output / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        retrained = load_ranker(checkpoint)
        rows, observations, scenes = evaluate(splits["test"], frozen, retrained)
        pairs = counterfactuals(splits["test"], rows)
        summary = summarize(rows, pairs)
        metadata = {"mujoco": mujoco.__version__, "torch": str(torch.__version__), "training_seed": args.seed,
                    "features": FEATURES, "descriptors": DESCRIPTORS,
                    "splits": {name: {"seed": FAMILY_SEEDS[name], "families": [asdict(family) for family in families]}
                               for name, families in splits.items()},
                    "frozen_sha256": hashlib.sha256(frozen_data).hexdigest(),
                    "models": {name: {"epoch": data["epoch"],
                                      **{field: tensor.tolist() for field, tensor in data["state"].items()}}
                               for name, data in (("frozen", frozen_checkpoint), ("retrained", checkpoint))}}
        replays = {} if args.no_video else save_replays(output, rows, pairs, scenes)
        report = {**metadata, "summary": summary, "observations": observations, "rows": rows,
                  "counterfactuals": pairs, "replays": replays}
        (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_results(output / "benchmark.png", summary)
        output.rename(args.output)

    for method, metrics in summary.items():
        overall = metrics["layouts"]["all"]
        print(f"{method}: selected {overall['selected']}/{overall['trials']}, "
              f"success {overall['success']}/{overall['trials']}, "
              f"both successful {overall['both_success']}/{overall['pairs']}", flush=True)


if __name__ == "__main__":
    main()
