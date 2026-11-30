"""用同一份视觉残差 PPO 权重评测颜色检测与重观测。"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import FPS
from sim.mujoco.tasks.pick_place.wrist_lift import CAMERA_STRIDE, WRIST_OBS_SIZE
from sim.mujoco.tasks.pick_place.wrist_robust import (
    CONDITIONS, FALSE_TARGET_DISTANCE_M, METHODS, SEARCH_STEPS, RobustStart, RobustWristLift, sample_robust_start,
)

from .evaluate_wrist import VIDEO_SIZE, replay_frame
from .policy import ActorCritic
from .train import DEFAULT_WRIST_RUN


DEFAULT_OUTPUT = DEFAULT_WRIST_RUN.parent / "piper-x-ppo-wrist-robust"


def status_for(env):
    if env.aborted:
        return "NO TARGET / ABORT"
    if env.searching and not env.finished:
        return "REOBSERVE / JAW OPEN"
    if not env.finished:
        return "GRASP AND LIFT"
    return None


def render_frame(env, overview, method):
    return replay_frame(env, overview, method, elapsed_steps=env.elapsed_steps, status=status_for(env))


@torch.inference_mode()
def episode(env, scenario, method, policy, video=None, *, frame_renderer=render_frame):
    env.start(scenario, method)
    trace = []
    with ExitStack() as stack:
        if video:
            import imageio_ffmpeg

            overview = stack.enter_context(mujoco.Renderer(env.model, height=336, width=544))
            writer = imageio_ffmpeg.write_frames(str(video), VIDEO_SIZE, fps=FPS, codec="libx264", macro_block_size=1,
                                                 output_params=["-movflags", "+faststart"])
            stack.callback(writer.close)
            writer.send(None)
        while not env.finished:
            action = (np.zeros(4, dtype=np.float32) if env.searching else
                      policy.command(torch.from_numpy(env.observation("visual-residual"))).numpy())
            if video:
                writer.send(frame_renderer(env, overview, method))
                point = np.full(3, np.nan) if env.point is None else env.point.copy()
                trace.append((env.searching, env.frame, env.pixels.copy(), point, action, env.state()[-1],
                              env.visual_goal.copy(), env.data.site_xpos[env.tcp].copy()))
            env.act(action, "visual-residual")
        if video:
            writer.send(frame_renderer(env, overview, method))
    if video:
        search, frames, pixels, points, actions, widths, goals, tcp = zip(*trace, strict=True)
        np.savez_compressed(video.with_suffix(".npz"), time_s=np.arange(len(trace)) / FPS, searching=search,
                            policy_frame=frames, pixel_uv_area=pixels, stereo_xyz_m=points, residual_action=actions,
                            gripper_width_m=widths, visual_goal_xy_m=goals, tcp_xyz_m=tcp)
    error = float(np.linalg.norm(env.visual_goal - scenario.xy_m)) if env.has_target else None
    return {**env.outcome(), "target_xy_error_m": error,
            "false_target": error is not None and error > FALSE_TARGET_DISTANCE_M}


def summarize(rows):
    keys = ("success", "acquired", "false_target", "aborted", "dropped")
    true_targets = sum(row["acquired"] and not row["false_target"] for row in rows)
    errors = [row["target_xy_error_m"] for row in rows if row["target_xy_error_m"] is not None]
    return {"trials": len(rows), "true_targets": true_targets,
            **{key: sum(row[key] for row in rows) for key in keys},
            "warning_trials": sum(any(row["warnings"]) for row in rows),
            "median_error_mm": float(np.median(errors) * 1000) if errors else None,
            "mean_search_s": float(np.mean([row["search_steps"] for row in rows]) / FPS)}


def pick_replays(groups):
    for condition in ("combined", "blackout"):
        for group in groups[condition]:
            recovered = group["adaptive_reobserve"]
            if recovered["success"] and recovered["search_move_steps"] and not group["adaptive"]["success"]:
                return {f"paired_{method}": group[method] for method in ("adaptive", "adaptive_reobserve")}
    for condition in ("combined", "blackout", "nominal"):
        for group in groups[condition]:
            if group["adaptive_reobserve"]["success"]:
                return {f"paired_{method}": group[method] for method in ("adaptive", "adaptive_reobserve")}
    return {}


def render_replays(env, policy, groups, output):
    examples = pick_replays(groups)
    aborted = next((group["adaptive_reobserve"] for condition in ("combined", "blackout", "clutter")
                    for group in groups[condition] if group["adaptive_reobserve"]["aborted"]), None)
    if aborted is not None:
        examples["search_timeout"] = aborted
    for name, row in examples.items():
        result = episode(env, RobustStart(**row["start"]), row["method"], policy, output / f"{name}.mp4")
        if result != {key: row[key] for key in result}:
            raise RuntimeError(f"Replay differed from the evaluation: {name}")
    return examples


def evaluate(args, env, policy, checkpoint):
    generator = np.random.default_rng(args.seed)
    summary, trials, groups = {}, [], {}
    for condition in CONDITIONS:
        starts = [sample_robust_start(generator, condition) for _ in range(args.count)]
        groups[condition] = [{} for _ in starts]
        summary[condition] = {}
        for method in METHODS:
            rows = []
            for index, scenario in enumerate(starts):
                row = {"condition": condition, "method": method, "index": index, "start": asdict(scenario),
                       **episode(env, scenario, method, policy)}
                groups[condition][index][method] = row
                rows.append(row)
            summary[condition][method] = summarize(rows)
            trials.extend(rows)
            print(condition, method, summary[condition][method], flush=True)
    examples = {} if args.no_video else render_replays(env, policy, groups, args.output)
    return {"seed": args.seed, "camera_stride": CAMERA_STRIDE, "search_limit_steps": SEARCH_STEPS,
            "false_target_distance_m": FALSE_TARGET_DISTANCE_M, "checkpoint": checkpoint,
            "summary": summary, "trials": trials, "videos": examples}


def chart(results, output, *, styles=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if styles is None:
        labels = ("Fixed 100", "Fixed 60", "Adaptive stereo", "Adaptive + reobserve")
        colors = ("#697789", "#ae7848", "#177e88", "#433880")
        styles = tuple(zip(METHODS, labels, colors, strict=True))
    condition_labels = ("Nominal", "Dim", "Local shadow", "Orange distractor", "Initial blackout", "Combined")
    centers = np.arange(len(CONDITIONS))
    figure, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, layout="constrained")
    figure.suptitle("PiPER X wrist vision on paired trials", fontsize=17, fontweight="semibold")
    for axis, metric, title in zip(axes, ("success", "true_targets"), ("Lift success", "Correct target acquired"), strict=True):
        for index, (method, label, color) in enumerate(styles):
            rows = [results["summary"][condition][method] for condition in CONDITIONS]
            offset = (index - (len(styles) - 1) / 2) * 0.19
            bars = axis.bar(centers + offset, [row[metric] / row["trials"] for row in rows],
                            width=0.17, label=label, color=color)
            axis.bar_label(bars, labels=[str(row[metric]) for row in rows], padding=3, fontsize=8)
        axis.set(ylabel=title, ylim=(0, 1.13))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(styles), fontsize=9, frameon=False)
    axes[-1].set_xticks(centers, condition_labels)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WRIST_RUN / "visual-residual/best.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=18661)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    checkpoint_bytes = args.checkpoint.read_bytes()
    saved = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    config = saved["config"]
    if saved["mode"] != "visual-residual" or config["observation_size"] != WRIST_OBS_SIZE:
        parser.error("expected a visual-residual checkpoint with the original wrist observation")
    if args.seed in (7336, config["seed"], config["validation_seed"]):
        parser.error("pick a seed distinct from the original benchmark, training and validation")
    torch.set_num_threads(1)
    policy = ActorCritic("visual-residual", WRIST_OBS_SIZE).eval()
    policy.load_state_dict(saved["state"])
    checkpoint = {"path": str(args.checkpoint.resolve()), "update": saved["update"],
                  "sha256": hashlib.sha256(checkpoint_bytes).hexdigest()}
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as renderers:
        env = RobustWristLift(build_scene(wrist_distractor=True), renderers)
        results = evaluate(args, env, policy, checkpoint)
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    chart(results, args.output / "benchmark.png")


if __name__ == "__main__":
    main()
