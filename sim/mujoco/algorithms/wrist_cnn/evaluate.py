"""将 CNN 热图接回双目定位，对照同一 PPO 与重观测。"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from sim.mujoco.algorithms.ppo.evaluate_wrist import replay_frame
from sim.mujoco.algorithms.ppo.evaluate_wrist_robust import chart, episode, status_for, summarize
from sim.mujoco.algorithms.ppo.policy import ActorCritic
from sim.mujoco.algorithms.ppo.train import DEFAULT_WRIST_RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.wrist_lift import WRIST_OBS_SIZE, stereo_point
from sim.mujoco.tasks.pick_place.wrist_robust import (
    CONDITIONS, RobustStart, RobustWristLift, match_target, sample_robust_start,
)

from .collect import DEFAULT_RUN
from .model import KeypointCNN, decode, rgb_tensor
from .train import predict


STYLES = (("adaptive_reobserve", "Adaptive + reobserve", "#177e88"),
          ("cnn_reobserve", "CNN + reobserve", "#6946aa"))


def pixels_for(uv, confidence, area, threshold):
    return np.column_stack((uv, np.where(confidence >= threshold, area, 0)))


class CNNWristLift(RobustWristLift):
    def __init__(self, scene, resources, detector, threshold):
        super().__init__(scene, resources)
        self.detector = detector
        self.threshold = threshold

    def start(self, scenario, method):
        if method not in ("cnn_reobserve", "adaptive_reobserve"):
            raise ValueError(f"Unexpected method: {method}")
        self.use_cnn = method == "cnn_reobserve"
        self.heatmaps = None
        super().start(scenario, "adaptive_reobserve")

    @torch.inference_mode()
    def locate(self, images):
        if not self.use_cnn:
            return super().locate(images)
        prediction = self.detector(rgb_tensor(np.stack(images), "cpu"))
        uv, confidence, area = (value.numpy() for value in decode(prediction))
        self.heatmaps = prediction[0].numpy()
        self.confidence = confidence
        pixels = pixels_for(uv, confidence, area, self.threshold)
        point = stereo_point(pixels, self.intrinsics, self.baseline)
        return pixels, None if point is None else self.to_base(point)


def overlay_frame(env, overview, method):
    panels = None
    if env.heatmaps is not None:
        panels = []
        for rgb, heatmap, confidence in zip(env.images, env.heatmaps, env.confidence, strict=True):
            if confidence < env.threshold:
                panels.append(rgb)
                continue
            normalized = np.exp(np.minimum(heatmap - heatmap.max(), 0))
            mask = Image.fromarray(np.uint8(normalized * 190)).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR)
            image = Image.fromarray(rgb)
            panels.append(np.asarray(Image.composite(Image.new("RGB", image.size, "#ff38d5"), image, mask)))
    result = replay_frame(env, overview, method, elapsed_steps=env.elapsed_steps, status=status_for(env), panel_images=panels)
    if panels is None:
        return result
    image = Image.fromarray(result)
    draw = ImageDraw.Draw(image)
    draw.text((16, 435), f"CNN visibility scores  L {env.confidence[0]:.2f}  R {env.confidence[1]:.2f}"
              f"   Threshold {env.threshold:.2f}", fill="#ffacef")
    return np.asarray(image)


def offline_stereo(detector, threshold, dataset):
    """在独立试次的静态图像上比较三维估计，颜色基线和 CNN 均不依赖历史。"""
    with np.load(dataset, allow_pickle=False) as data:
        rgb, visible, truth = (data[key] for key in ("rgb", "visible", "world_xyz"))
        origins, rotations = (data[key] for key in ("camera_xyz", "camera_rotation"))
        intrinsics, baseline = data["intrinsics"], float(data["baseline_m"])
    count = len(rgb)
    uv, confidence, area = predict(detector, rgb.reshape(-1, *rgb.shape[2:]), "cpu", 48)
    cnn_pixels = pixels_for(uv, confidence, area, threshold).reshape(count, 2, 3)
    stereo_visible = visible.all(axis=1)
    errors = {"adaptive": [], "cnn": []}
    false = dict.fromkeys(errors, 0)
    for index in range(count):
        def to_base(point):
            return origins[index] + rotations[index] @ point

        _, adaptive = match_target(rgb[index], intrinsics, baseline, to_base)
        local = stereo_point(cnn_pixels[index], intrinsics, baseline)
        for method, estimate in (("adaptive", adaptive), ("cnn", None if local is None else to_base(local))):
            if estimate is not None:
                if stereo_visible[index]:
                    delta = (estimate - truth[index]) * 1000
                    errors[method].append((np.linalg.norm(delta), np.linalg.norm(delta[:2])))
                else:
                    false[method] += 1
    methods = {}
    for method, values in errors.items():
        row = {"located": len(values), "false_pairs": false[method]}
        for axis, dimension in enumerate(("3d", "xy")):
            distances = np.asarray(values)[:, axis] if values else []
            row[f"median_{dimension}_mm"] = float(np.median(distances)) if values else None
            row[f"p90_{dimension}_mm"] = float(np.quantile(distances, 0.9)) if values else None
        methods[method] = row
    return {"pairs": count, "both_visible": int(stereo_visible.sum()), "methods": methods}


def replays(env, paired, policy, output):
    choices = [group for condition in ("combined", "clutter", "shadow", "dim", "blackout", "nominal")
               for group in paired[condition]]
    success = next((group for group in choices if group["cnn_reobserve"]["success"]
                    and not group["adaptive_reobserve"]["success"]), None)
    if success is None:
        success = next((group for group in choices if group["cnn_reobserve"]["success"]), choices[0])
    examples = {f"paired_{method}": row for method, row in success.items()}
    failure = next((group["cnn_reobserve"] for group in choices if not group["cnn_reobserve"]["success"]), None)
    if failure is not None and failure is not success["cnn_reobserve"]:
        examples["cnn_failure"] = failure
    for name, row in examples.items():
        case = RobustStart(**row["start"])
        result = episode(env, case, row["method"], policy, output / f"{name}.mp4", frame_renderer=overlay_frame)
        if result != {key: row[key] for key in result}:
            raise RuntimeError(f"Replay differed from the evaluation: {name}")
    return examples


def benchmark(env, policy, count, seed, output, no_video):
    generator = np.random.default_rng(seed)
    summary, trials, paired = {}, [], {}
    for condition in CONDITIONS:
        scenarios = [sample_robust_start(generator, condition) for _ in range(count)]
        groups = [{} for _ in scenarios]
        paired[condition] = groups
        summary[condition] = {}
        for method, _, _ in STYLES:
            rows = []
            for index, scenario in enumerate(scenarios):
                result = episode(env, scenario, method, policy)
                row = {"condition": condition, "index": index, "method": method, "start": asdict(scenario), **result}
                groups[index][method] = row
                rows.append(row)
            summary[condition][method] = summarize(rows)
            trials.extend(rows)
            print(condition, method, summary[condition][method], flush=True)
    videos = {} if no_video else replays(env, paired, policy, output)
    return {"seed": seed, "summary": summary, "trials": trials, "videos": videos}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--policy", type=Path, default=DEFAULT_WRIST_RUN / "visual-residual/best.pt")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=26040)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(1)
    model_path = args.run / "model/best.pt"
    trained = torch.load(model_path, weights_only=True, map_location="cpu")
    seeds = {entry["seed"] for entry in trained["config"]["manifest"]["splits"].values()}
    saved = torch.load(args.policy, weights_only=True, map_location="cpu")
    if saved["mode"] != "visual-residual" or saved["config"]["observation_size"] != WRIST_OBS_SIZE:
        parser.error("expected the original visual-residual PPO checkpoint")
    seeds.update((saved["config"]["seed"], saved["config"]["validation_seed"]))
    if args.seed in seeds:
        parser.error("use a separate seed from dataset collection and policy training")
    policy = ActorCritic("visual-residual", WRIST_OBS_SIZE).eval()
    policy.load_state_dict(saved["state"])
    detector = KeypointCNN().eval()
    detector.load_state_dict(trained["state"])
    output = args.output or args.run / "benchmark"
    output.mkdir(parents=True, exist_ok=False)
    stereo = offline_stereo(detector, trained["threshold"], args.run / "dataset/test.npz")
    print("offline", json.dumps(stereo), flush=True)
    with ExitStack() as resources:
        env = CNNWristLift(build_scene(wrist_distractor=True), resources, detector, trained["threshold"])
        results = benchmark(env, policy, args.count, args.seed, output, args.no_video)
    results["offline_stereo"] = stereo
    results["checkpoints"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for name, path in (("cnn", model_path), ("ppo", args.policy))}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    chart(results, output / "benchmark.png", styles=STYLES)


if __name__ == "__main__":
    main()
