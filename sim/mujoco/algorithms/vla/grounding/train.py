"""采集同色盒体的开局深度，训练相对描述排序器。"""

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
import torch
from torch.nn import functional as F

from sim.mujoco.tasks.pick_place.attribute_grasp import DESCRIPTORS, SPLIT_SEEDS, AttributeGrasp, intended_objects, make_scenes
from sim.mujoco.tasks.pick_place.object_grasp import IMAGE_SIDE

from ..grasp.perception import sense
from .perception import DEFAULT_RUN, FEATURES, associate, detect
from .ranker import AttributeRanker


def collect(scenes):
    samples = {key: [] for key in ("rgb", "depth", "masks", "features", "poses", "targets")}
    for specs, group in groupby(scenes, key=lambda scene: scene.objects):
        env = AttributeGrasp(specs)
        with mujoco.Renderer(env.model, height=IMAGE_SIDE, width=IMAGE_SIDE) as renderer:
            for scene in group:
                env.start(scene)
                observation = sense(env, renderer)
                candidates = detect(observation)
                object_ids = associate(candidates, env.data.xpos[env.object_ids, :2])
                targets = object_ids.argsort()[intended_objects(scene)]
                values = (*observation[:2], candidates.mask, candidates.features, candidates.poses, targets)
                for field, value in zip(samples, values, strict=True):
                    samples[field].append(value)
    return {key: np.stack(values) for key, values in samples.items()}


def tensors(dataset):
    features = torch.from_numpy(dataset["features"]).float().repeat_interleave(len(DESCRIPTORS), dim=0)
    descriptions = torch.arange(len(DESCRIPTORS)).repeat(len(dataset["features"]))
    targets = torch.from_numpy(dataset["targets"].reshape(-1)).long()
    return features, descriptions, targets


def fit(train, validation, epochs, seed):
    """每个布局提供两个描述标签，用独立实例的交叉熵选权重。"""
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(seed)
    model = AttributeRanker()
    flat = torch.from_numpy(train["features"].reshape(-1, len(FEATURES))).float()
    model.mean.copy_(flat.mean(dim=0))
    model.scale.copy_(flat.std(dim=0).clamp_min(1e-5))
    train_features, train_words, train_targets = tensors(train)
    val_features, val_words, val_targets = tensors(validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.05, weight_decay=.001)
    history = []
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = 0.
        for indices in torch.randperm(len(train_targets), generator=generator).split(64):
            logits = model(train_features[indices], train_words[indices])
            loss = F.cross_entropy(logits, train_targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(indices)
        with torch.no_grad():
            logits = model(val_features, val_words)
            score = float(F.cross_entropy(logits, val_targets))
            accuracy = float((logits.argmax(dim=1) == val_targets).float().mean())
        history.append({"epoch": epoch, "train_loss": train_loss / len(train_targets),
                        "validation_loss": score, "validation_accuracy": accuracy})
        if score < best_score:
            best_score = score
            best = {"state": {name: value.clone() for name, value in model.state_dict().items()}, "epoch": epoch}
    return best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--train-layouts", type=int, default=192)
    parser.add_argument("--validation-layouts", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=51039)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("训练轮数须为正数")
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
        datasets = {}
        for name, scenes in splits.items():
            datasets[name] = collect(scenes)
            np.savez_compressed(output / f"{name}.npz", **datasets[name])
            print(f"{name}: {len(scenes)} layouts, {len(scenes) * len(DESCRIPTORS)} labels", flush=True)
        checkpoint, history = fit(datasets["train"], datasets["validation"], args.epochs, args.seed)
        torch.save(checkpoint, output / "ranker.pt")
        (output / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        manifest = {"mujoco": mujoco.__version__, "torch": str(torch.__version__), "training_seed": args.seed,
                    "features": FEATURES, "descriptors": DESCRIPTORS,
                    "splits": {name: {"seed": SPLIT_SEEDS[name], "scenes": [asdict(scene) for scene in scenes]}
                               for name, scenes in splits.items()}}
        (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        output.rename(destination)
    print(history[checkpoint["epoch"] - 1], flush=True)


if __name__ == "__main__":
    main()
