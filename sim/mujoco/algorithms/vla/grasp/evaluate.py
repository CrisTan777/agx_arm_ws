"""在相同开局上比较固定转角、RGB-D 位姿与仿真真值。"""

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

from sim.mujoco.tasks.pick_place.environment import frames_for
from sim.mujoco.tasks.pick_place.instruction import FPS
from sim.mujoco.tasks.pick_place.object_grasp import (
    CAMERA, COMMANDS, GOALS, IMAGE_SIDE, SPLIT_SEEDS, ObjectGrasp, encode_instruction, grasp_plan, make_scenes,
)

from .perception import DEFAULT_RUN, as_pose, estimate, refine, sense
from .train import pose_error


MODES = {"fixed_yaw": "RGB-D, fixed yaw", "rgbd": "RGB-D, adaptive yaw", "oracle": "Simulator pose"}
METRICS = ("selected", "picked", "placed", "success")
CAPTIONS = ("Red to left", "Red to right", "Blue to left", "Blue to right")


def rollout(env, scene, values, color, side, capture=None):
    env.start(scene)
    if capture is not None:
        capture(env)
    if values is not None:
        for command in grasp_plan(as_pose(values), side):
            env.act(command)
            if capture is not None:
                capture(env)
    return env.outcome(color, side)


def evaluate_split(scenes, calibration):
    rows = []
    for specs, group in groupby(enumerate(scenes), key=lambda item: item[1].objects):
        env = ObjectGrasp(specs)
        with mujoco.Renderer(env.model, height=IMAGE_SIDE, width=IMAGE_SIDE) as renderer:
            for index, scene in group:
                env.start(scene)
                observation = sense(env, renderer)
                labels = np.array([list(asdict(env.oracle(color)).values()) for color in range(2)])
                for color in range(2):
                    try:
                        pose, features = estimate(observation, color)
                        rgbd = refine(pose, features, **calibration)
                    except ValueError:
                        rgbd = None
                    fixed = None if rgbd is None else rgbd.copy()
                    if fixed is not None:
                        fixed[3] = 0.
                    estimates = dict(zip(MODES, (fixed, rgbd, labels[color]), strict=True))
                    for side in range(2):
                        command = 2 * color + side
                        for mode, values in estimates.items():
                            if values is None:
                                selected, error = False, None
                            else:
                                distance = np.linalg.norm(labels[:, :2] - values[:2], axis=1)
                                selected = bool(np.argmin(distance) == color and distance[color] < .025)
                                error = np.abs(pose_error(values, labels[color])) * (1000, 1000, 1000, 180 / np.pi, 1000)
                            rows.append({"layout": index, "command": command, "instruction": COMMANDS[command],
                                         "instance": specs[color].name, "kind": specs[color].kind, "mode": mode,
                                         "selected": selected, "pose": None if values is None else values.tolist(),
                                         "error_mm_deg_mm": None if error is None else error.tolist(),
                                         **rollout(env, scene, values, color, side)})
                if (index + 1) % 8 == 0 or index + 1 == len(scenes):
                    print(f"{index + 1}/{len(scenes)} layouts evaluated", flush=True)
    return rows


def counts(rows):
    return {"trials": len(rows), **{name: sum(row[name] for row in rows) for name in METRICS}}


def summarize(rows):
    summary = {}
    for mode in MODES:
        runs = [row for row in rows if row["mode"] == mode]
        errors = [row["error_mm_deg_mm"] for row in runs if row["error_mm_deg_mm"] is not None]
        by_layout = {}
        for row in runs:
            by_layout.setdefault(row["layout"], []).append(row["success"])
        summary[mode] = {**counts(runs), "four_correct": sum(all(trials) for trials in by_layout.values()),
                         "layouts": len(by_layout), "mean_error_mm_deg_mm": np.mean(errors, axis=0).tolist() if errors else None,
                         "by_instance": {name: counts([row for row in runs if row["instance"] == name])
                                         for name in sorted({row["instance"] for row in runs})}}
    return summary


def plot_results(path, summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, panels = plt.subplots(1, len(summaries), figsize=(5.3 * len(summaries), 4.4), squeeze=False,
                                  layout="constrained", sharey=True)
    figure.suptitle("PiPER X | RGB-D grasp pose benchmark", fontweight="bold")
    colors = ("#ad603d", "#18726b", "#395783")
    for axis, (split, summary) in zip(panels[0], summaries.items(), strict=True):
        axis.set_title(f"{split.title()} instances | {summary['rgbd']['trials']} trials per mode")
        for index, (mode, label) in enumerate(MODES.items()):
            stats = summary[mode]
            rates = [stats[metric] / stats["trials"] for metric in METRICS]
            bars = axis.bar(np.arange(len(METRICS)) + (index - 1) * .26, rates, .23,
                            label=label, color=colors[index])
            axis.bar_label(bars, labels=[str(stats[metric]) for metric in METRICS], padding=3, fontsize=8)
        axis.set_xticks(range(len(METRICS)), ("Select target", "Lift target", "Place in zone", "Full success"))
        axis.set_ylim(0, 1.12)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def choose_replay(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault((row["layout"], row["command"]), {})[row["mode"]] = row

    def score(pair):
        result = pair["rgbd"]
        yaw = 0 if result["pose"] is None else abs(result["pose"][3])
        return result["success"], pair["oracle"]["success"], not pair["fixed_yaw"]["success"], yaw

    return max(pairs.values(), key=score)


def save_replay(output, scene, pair):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    width, height = 352, 400
    env = ObjectGrasp(scene.objects)
    command = pair["rgbd"]["command"]
    color, side = encode_instruction(COMMANDS[command])
    font = ImageFont.load_default(size=16)
    clips = []
    with mujoco.Renderer(env.model, width=width, height=width) as renderer:
        env.start(scene)
        opening = Image.fromarray(frames_for(env, renderer, CAMERA))
        for mode, label in MODES.items():
            frames = []
            row = pair[mode]
            yaw = "no pose" if row["pose"] is None else f"yaw {np.rad2deg(row['pose'][3]):+.0f} deg"

            def capture(current):
                image = Image.new("RGB", (width, height), "#182733")
                view = opening if current.frame == 0 else Image.fromarray(frames_for(current, renderer, CAMERA))
                image.paste(view, (0, 48))
                draw = ImageDraw.Draw(image)
                draw.text((9, 4), f"{label}  |  {yaw}", font=font, fill="white")
                draw.text((9, 25), f"{CAPTIONS[command]}  |  {row['instance']}  |  {current.frame / FPS:.1f}s",
                          font=font, fill="#afe0e3")
                frames.append(image)

            outcome = rollout(env, scene, row["pose"], color, side, capture)
            if outcome["success"] != row["success"]:
                raise RuntimeError(f"Replay diverged in {mode}")
            label = "SUCCESS" if outcome["success"] else "FAILED"
            fill = "#8edbb5" if outcome["success"] else "#ffb095"
            ImageDraw.Draw(frames[-1]).text((width - 9, 25), label, font=font, fill=fill, anchor="ra")
            clips.append(frames)

    def mosaic(frame):
        image = Image.new("RGB", (width * len(clips), height))
        for index, frames in enumerate(clips):
            image.paste(frames[min(frame, len(frames) - 1)], (width * index, 0))
        return image

    last = max(map(len, clips)) - 1
    mosaic(0).save(output / "replay_start.png")
    ending = mosaic(last)
    ending.save(output / "replay_end.png")
    writer = imageio_ffmpeg.write_frames(str(output / "paired_replay.mp4"), ending.size, fps=FPS, codec="libx264",
                                        output_params=["-movflags", "+faststart"])
    try:
        writer.send(None)
        for frame in range(last + 1):
            writer.send(np.asarray(mosaic(frame)))
        for _ in range(FPS):
            writer.send(np.asarray(ending))
    finally:
        writer.close()


def save_failure_trace(path, scenes, rows):
    """重放首个 RGB-D 失败与同场真值对照，记录末态判定所需的轨迹。"""
    failure = next((row for row in rows if row["mode"] == "rgbd" and not row["success"]), None)
    if failure is None:
        return
    layout = failure["layout"]
    oracle = next(row for row in rows if row["mode"] == "oracle" and row["layout"] == layout
                  and row["command"] == failure["command"])
    scene = scenes[layout]
    env = ObjectGrasp(scene.objects)
    color, side = encode_instruction(failure["instruction"])
    body_id = env.object_ids[color]
    output = {"layout": layout, "instruction": failure["instruction"], "instance": failure["instance"], "modes": {}}
    for row in (failure, oracle):
        frames = []

        def capture(current):
            position = current.data.xpos[body_id]
            frames.append({"frame": current.frame, "xyz_m": position.tolist(),
                           "goal_distance_m": float(np.linalg.norm(position[:2] - GOALS[side])),
                           "object_up_z": float(current.data.xmat[body_id, 8]),
                           "speed_norm": float(np.linalg.norm(current.data.cvel[body_id])),
                           "goal_streak": int(current.goal_streak[color, side])})

        outcome = rollout(env, scene, row["pose"], color, side, capture)
        if outcome["success"] != row["success"]:
            raise RuntimeError(f"Failure trace diverged in {row['mode']}")
        output["modes"][row["mode"]] = {"pose": row["pose"], "success": outcome["success"], "frames": frames}
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("all", "seen", "unseen", "validation"), default="all")
    parser.add_argument("--seen-layouts", type=int, default=24)
    parser.add_argument("--unseen-layouts", type=int, default=24)
    parser.add_argument("--validation-layouts", type=int, default=8)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    split_counts = {"seen": args.seen_layouts, "unseen": args.unseen_layouts, "validation": args.validation_layouts}
    chosen = ("seen", "unseen") if args.split == "all" else (args.split,)
    try:
        splits = {name: make_scenes(name, split_counts[name]) for name in chosen}
    except ValueError as error:
        parser.error(str(error))
    destination = args.output or args.run / ("benchmark" if args.split == "all" else f"benchmark-{args.split}")
    if destination.exists():
        parser.error(f"输出已存在 {destination}")
    weight_path = args.run / "fit/calibration.npz"
    with np.load(weight_path, allow_pickle=False) as archive:
        calibration = dict(archive)
    rows, summaries = {}, {}
    for name, scenes in splits.items():
        print(f"Evaluating {name} split", flush=True)
        rows[name] = evaluate_split(scenes, calibration)
        summaries[name] = summarize(rows[name])
        for mode, stats in summaries[name].items():
            print(f"{name} {mode}: {stats['success']}/{stats['trials']} full success", flush=True)
    replay_split = next(reversed(splits))
    example = choose_replay(rows[replay_split]) if not args.no_video else None
    report = {"mujoco": mujoco.__version__, "calibration_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
              "splits": {name: {"seed": SPLIT_SEEDS[name], "scenes": [asdict(scene) for scene in scenes]}
                         for name, scenes in splits.items()}, "summary": summaries, "rows": rows,
              "replay": None if example is None else {"split": replay_split, "layout": example["rgbd"]["layout"],
                                                      "instruction": example["rgbd"]["instruction"]}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as stage:
        output = Path(stage)
        (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_results(output / "benchmark.png", summaries)
        save_failure_trace(output / "failure_trace.json", splits[replay_split], rows[replay_split])
        if example is not None:
            save_replay(output, splits[replay_split][example["rgbd"]["layout"]], example)
        output.rename(destination)


if __name__ == "__main__":
    main()
