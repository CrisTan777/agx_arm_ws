"""采集 RGB-D，使用独立实例验证集选取岭回归正则强度。"""

import argparse
from dataclasses import asdict
from itertools import groupby
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from sim.mujoco.tasks.pick_place.object_grasp import CATALOG, IMAGE_SIDE, SPLIT_SEEDS, ObjectGrasp, make_scenes, wrap_yaw

from .perception import DEFAULT_RUN, POSE_SCALE, estimate, refine, sense


def collect(scenes):
    colors, depths, poses, features, labels = [], [], [], [], []
    for specs, group in groupby(scenes, key=lambda scene: scene.objects):
        env = ObjectGrasp(specs)
        with mujoco.Renderer(env.model, height=IMAGE_SIDE, width=IMAGE_SIDE) as renderer:
            for scene in group:
                env.start(scene)
                observation = sense(env, renderer)
                colors.append(observation[0])
                depths.append(observation[1])
                estimates = [estimate(observation, color) for color in range(2)]
                poses.append([pose for pose, _ in estimates])
                features.append([feature for _, feature in estimates])
                labels.append([list(asdict(env.oracle(color)).values()) for color in range(2)])
    return {"rgb": np.stack(colors), "depth": np.stack(depths), "pose": np.asarray(poses),
            "features": np.asarray(features), "label": np.asarray(labels)}


def pose_error(poses, labels):
    """角度按平行夹爪的 180° 对称性计算误差。"""
    error = poses - labels
    error[..., 3] = wrap_yaw(error[..., 3])
    return error


def fit(train, validation):
    features = train["features"].reshape(-1, train["features"].shape[-1])
    targets = pose_error(train["label"], train["pose"]).reshape(-1, len(POSE_SCALE)) / POSE_SCALE
    mean, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    design = np.column_stack((np.ones(len(features)), (features - mean) / scale))
    covariance = design.T @ design / len(design)
    cross = design.T @ targets / len(design)
    penalty = np.eye(design.shape[-1])
    penalty[0, 0] = 0.
    candidates = []
    best_score = float("inf")
    for ridge in (None, .001, .01, .1, 1., 10.):
        weight = np.zeros_like(cross) if ridge is None else np.linalg.solve(covariance + ridge * penalty, cross)
        prediction = refine(validation["pose"], validation["features"], mean, scale, weight)
        error = np.abs(pose_error(prediction, validation["label"]))
        score = float((error / POSE_SCALE).mean())
        candidates.append({"penalty": ridge, "validation_mae": score,
                           "mae_mm_deg_mm": (error.mean(axis=(0, 1)) * (1000, 1000, 1000, 180 / np.pi, 1000)).tolist()})
        if score < best_score:
            best_score, best_weight, best_ridge = score, weight, ridge
    return {"mean": mean, "scale": scale, "weight": best_weight}, {"chosen_penalty": best_ridge, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--train-layouts", type=int, default=192)
    parser.add_argument("--validation-layouts", type=int, default=24)
    args = parser.parse_args()
    try:
        splits = {"train": make_scenes("train", args.train_layouts),
                  "validation": make_scenes("validation", args.validation_layouts)}
    except ValueError as error:
        parser.error(str(error))
    destination = args.run / "fit"
    if destination.exists():
        parser.error(f"输出已存在 {destination}")
    args.run.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.run, prefix=".fit-") as stage:
        output = Path(stage)
        data = {name: collect(scenes) for name, scenes in splits.items()}
        weights, metrics = fit(data["train"], data["validation"])
        np.savez(output / "calibration.npz", **weights)
        for name, arrays in data.items():
            np.savez_compressed(output / f"{name}.npz", **arrays)
            print(f"{name}: {len(splits[name])} layouts, {2 * len(splits[name])} pose labels", flush=True)
        manifest = {"mujoco": mujoco.__version__, "image_side": IMAGE_SIDE,
                    "catalog": {name: [asdict(spec) for spec in instances] for name, instances in CATALOG.items()},
                    "splits": {name: {"seed": SPLIT_SEEDS[name], "scenes": [asdict(scene) for scene in scenes]}
                               for name, scenes in splits.items()}, **metrics}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        output.rename(destination)
    print(f"chosen ridge penalty: {metrics['chosen_penalty']}", flush=True)


if __name__ == "__main__":
    main()
