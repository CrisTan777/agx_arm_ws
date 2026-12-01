"""在留下的开局及独立随机场景中验证单步和多步抓放。"""

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from sim.mujoco.tasks.pick_place.environment import frames_for
from sim.mujoco.tasks.pick_place.instruction import CAMERA, COLORS, COMMANDS, DESTINATIONS, FPS, GOALS, IMAGE_SIDE, InstructionPickPlace, Layout

from ..collect import DEFAULT_RUN
from .data import DEFAULT_OUTPUT, load_manifest
from .verified import SmolGraspProposal, execute_step, parse_task, proposal_from_camera


SHAPES = ("把{color}色方块放到{side}区", "请将{color}色积木移到{side}边区域",
          "夹起{color}块放入{side}侧放置区", "请把{color}色积木放在{side}区")
KINDS = {"reference": "Original held-out", "single": "Random single", "two_objects": "Two objects",
         "move_twice": "One object twice", "custom": "Custom instruction"}


@dataclass(frozen=True)
class Trial:
    kind: str
    index: int
    layout: Layout
    instruction: str
    friction: float = 1.


def random_layout(generator):
    """对两个方块独立采样，保留夹爪接近及目标区所需的间距。"""
    for _ in range(1000):
        poses = generator.uniform((.409, -.095), (.475, .095), size=(2, 2))
        clearance = np.abs(poses[:, None] - GOALS[None]).max(axis=-1)
        if np.max(np.abs(poses[0] - poses[1])) >= .066 and clearance.min() >= .050:
            return Layout(*map(tuple, poses))
    raise RuntimeError("没有采到有足够间距的布局")


def cases(source, layout_count, seed, include_reference, custom):
    generator = np.random.default_rng(seed)
    if custom is not None:
        parse_task(custom)
        yield Trial("custom", 0, random_layout(generator), custom)
        return
    if include_reference:
        manifest, _ = load_manifest(source)
        for index, values in enumerate(manifest["splits"]["test"]["layouts"]):
            for sentence in COMMANDS:
                yield Trial("reference", index, Layout(**values), sentence)

    def phrase(color, side):
        pattern = SHAPES[generator.integers(len(SHAPES))]
        return pattern.format(color=COLORS[color], side=DESTINATIONS[side])

    for index in range(layout_count):
        layout = random_layout(generator)
        friction = float(generator.uniform(.8, 1.2))
        for color, side in product(range(len(COLORS)), range(len(DESTINATIONS))):
            yield Trial("single", index, layout, phrase(color, side), friction)
            yield Trial("two_objects", index, layout,
                        f"先{phrase(color, side)}，然后{phrase(1 - color, 1 - side)}", friction)
            yield Trial("move_twice", index, layout,
                        f"先{phrase(color, side)}，接着{phrase(color, 1 - side)}", friction)


def run_trial(env, renderer, model_renderer, trial, model, nominal_friction, seed, capture=None):
    steps = parse_task(trial.instruction)
    env.model.geom_friction[:, 0] = nominal_friction
    ids = list(env.object_geoms) + sorted(env.jaw_geoms)
    env.model.geom_friction[ids, 0] *= trial.friction
    env.start(trial.layout)
    initial_xy = env.positions[:, :2].copy()
    if model is not None:
        model.generator.manual_seed(seed)
    propose = proposal_from_camera(model, model_renderer)
    if capture is not None:
        capture(env)

    outcomes = []
    destinations = {}
    for color, side in steps:
        env.grasped.fill(False)
        env.goal_streak.fill(0)
        attempts = execute_step(env, renderer, color, side, propose, capture)
        outcome = env.outcome(color, side)
        verified = attempts[-1]["result"] == "placed"
        outcomes.append({"color": color, "side": side, "attempts": attempts, **outcome, "verified": verified})
        destinations[color] = side
        if not (outcome["success"] and verified):
            break

    stable = all(env.goal_streak[color, side] >= 3 for color, side in destinations.items())
    untouched = all(np.linalg.norm(env.positions[color, :2] - initial_xy[color]) <= .008
                    for color in range(len(COLORS)) if color not in destinations)
    success = len(outcomes) == len(steps) and stable and untouched and all(
        result["success"] and result["verified"] for result in outcomes)
    return {**asdict(trial), "seed": seed, "steps": outcomes, "stable_final_goals": stable, "untouched": untouched,
            "final_positions_m": env.positions.tolist(), "frames": env.frame, "success": bool(success)}


def summarize(trials):
    summary = {}
    for kind in KINDS:
        selected = [trial for trial in trials if trial["kind"] == kind]
        if selected:
            outcomes = [step for trial in selected for step in trial["steps"]]
            attempts = [attempt for step in outcomes for attempt in step["attempts"]]
            summary[kind] = {"success": sum(trial["success"] for trial in selected), "trials": len(selected),
                             "primitives": len(outcomes),
                             "retries": sum(attempt["retry"] for attempt in attempts),
                             "proposals": sum(attempt.get("proposal_z_and_gripper_m") is not None for attempt in attempts),
                             "accepted_proposals": sum(attempt.get("used_proposal", False) for attempt in attempts)}
    return summary


def plot_results(path, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    rates = [row["success"] / row["trials"] for row in summary.values()]
    bars = axis.barh([KINDS[kind] for kind in summary], rates, color="#28696a")
    axis.bar_label(bars, [f"{row['success']}/{row['trials']}" for row in summary.values()], padding=5)
    axis.set(title="PiPER X | Verified pick-and-place tasks", xlim=(0, 1.15), xlabel="Complete task success")
    axis.set_xticks(np.arange(0., 1.01, .25))
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="x", alpha=.2)
    axis.set_axisbelow(True)
    axis.invert_yaxis()
    axis.spines[["right", "top"]].set_visible(False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_replay(path, env, trial, expected, renderer, model_renderer, model, friction, seed):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    names = ("red", "blue")
    sides = ("left", "right")
    caption = "  /  ".join(f"{names[color]} to {sides[side]}" for color, side in parse_task(trial.instruction))
    font = ImageFont.load_default(size=18)
    width = 512
    writer = imageio_ffmpeg.write_frames(str(path), (width, width + 40), fps=FPS, codec="libx264",
                                        macro_block_size=1, output_params=["-movflags", "+faststart"])
    with mujoco.Renderer(env.model, width=width, height=width) as video_renderer:
        def capture(current):
            canvas = Image.new("RGB", (width, width + 40), "#16242b")
            canvas.paste(Image.fromarray(frames_for(current, video_renderer, CAMERA)), (0, 40))
            ImageDraw.Draw(canvas).text((12, 8), f"{caption}  |  {current.frame / FPS:.1f} s", font=font, fill="white")
            writer.send(np.asarray(canvas))

        try:
            writer.send(None)
            actual = run_trial(env, renderer, model_renderer, trial, model, friction, seed, capture)
            if actual != expected:
                raise RuntimeError("录像重跑和评测结果不一致")
        finally:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN / "dataset")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "benchmark-verified")
    parser.add_argument("--layouts", type=int, default=64)
    parser.add_argument("--seed", type=int, default=981243)
    parser.add_argument("--task", help="在一个随机开局执行指定的中文任务")
    parser.add_argument("--no-reference", action="store_true", help="仅执行独立随机任务")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--require-perfect", action="store_true", help="发现失败就以非零状态结束，并保留评测记录")
    args = parser.parse_args()
    if args.output.exists() or args.layouts < 0 or args.seed < 0:
        parser.error("需要新的输出目录以及非负的布局数和随机种子")
    try:
        schedule = list(cases(args.source, args.layouts, args.seed, not args.no_reference, args.task))
    except ValueError as error:
        parser.error(str(error))
    if not schedule:
        parser.error("没有待执行任务")

    model = SmolGraspProposal(args.checkpoint, args.device, args.seed) if args.checkpoint else None
    env = InstructionPickPlace()
    friction = env.model.geom_friction[:, 0].copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with (mujoco.Renderer(env.model, width=160, height=160) as renderer,
          mujoco.Renderer(env.model, width=IMAGE_SIDE, height=IMAGE_SIDE) as model_renderer,
          TemporaryDirectory(dir=args.output.parent) as stage):
        output = Path(stage) / "report"
        output.mkdir()
        for index, trial in enumerate(schedule):
            row = run_trial(env, renderer, model_renderer, trial, model, friction, args.seed + index)
            rows.append(row)
            if not row["success"] or (index + 1) % 48 == 0:
                print(f"{index + 1}/{len(schedule)} | {trial.kind} | success={sum(item['success'] for item in rows)}"
                      f" | last={row['success']} | {trial.instruction}", flush=True)
        summary = summarize(rows)
        replay = next((index for index, row in enumerate(rows) if not row["success"]), None)
        if replay is None:
            replay = next((index for index, row in enumerate(rows) if row["kind"] in ("two_objects", "custom")), 0)
        if not args.no_video:
            save_replay(output / "replay.mp4", env, schedule[replay], rows[replay], renderer, model_renderer,
                        model, friction, args.seed + replay)
        report = {"mujoco": mujoco.__version__, "seed": args.seed, "summary": summary, "rows": rows,
                  "model_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
                  "replay_index": None if args.no_video else replay}
        (output / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        plot_results(output / "benchmark.png", summary)
        output.rename(args.output)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.require_perfect and not all(row["success"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
