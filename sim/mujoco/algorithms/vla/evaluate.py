"""在同一测试场景上轮换四条指令，统计取物和落点并生成回放。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.tasks.pick_place.environment import frames_for
from sim.mujoco.tasks.pick_place.instruction import (
    CAMERA, COMMANDS, FPS, HORIZON, IMAGE_SIDE, InstructionPickPlace, Layout, encode_instruction,
)

from .collect import DEFAULT_RUN
from .model import ARCHITECTURE, CHUNK, LanguageACT


MODES = {"language": "Image + language + state", "no_language": "Image + state"}
CAPTIONS = ("Red to left", "Red to right", "Blue to left", "Blue to right")


def load_models(run, manifest_data, modes, device):
    chosen, provenance = {}, {}
    digest = hashlib.sha256(manifest_data).hexdigest()
    for mode in modes:
        path = run / mode / "best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = saved["config"]
        use_language = mode == "language"
        if config.get("architecture") != ARCHITECTURE:
            raise ValueError(f"Expected a {ARCHITECTURE} checkpoint: {path}")
        if config["manifest_sha256"] != digest or config["use_language"] != use_language or config["chunk"] != CHUNK:
            raise ValueError(f"Checkpoint does not match the task and manifest: {path}")
        model = LanguageACT(use_language=use_language)
        model.load_state_dict(saved["state"])
        chosen[mode] = model.to(device).eval()
        provenance[mode] = {"config": config, "update": saved["update"], "validation_l1": saved["validation_l1"],
                            "grasp_xy_mean_mm": saved["grasp_xy_mean_mm"], "place_xy_mean_mm": saved["place_xy_mean_mm"],
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if len(chosen) == 2:
        settings = [{key: value for key, value in item["config"].items() if key != "use_language"}
                    for item in provenance.values()]
        if settings[0] != settings[1]:
            raise ValueError("For a paired ablation, use matching training settings")
    return chosen, provenance


@torch.inference_mode()
def rollout(env, model, image, layout, instruction, replan, device, capture=None):
    """控制器只接收同一张开局图、文字索引及实时机器人状态。"""
    color, side = encode_instruction(instruction)
    text = torch.tensor([[color, side]], device=device)
    vision = model.encode_image(torch.as_tensor(image[None], device=device))
    anchors = model.grounding(vision[1], model.encode_language(text))[0]
    anchor_meters = anchors * model.action_scale[:2] + model.action_center[:2]
    env.start(layout)
    if capture:
        capture(env)
    first_chunk = None
    for start in range(0, HORIZON, replan):
        state = torch.as_tensor(env.observation()[None], device=device)
        actions = model.plan(vision, state, text)[0].cpu().numpy()
        if first_chunk is None:
            first_chunk = actions.tolist()
        for action in actions[:min(replan, HORIZON - start)]:
            env.act(action)
            if capture:
                capture(env)
    return {"instruction": instruction, "color": color, "zone": side, "first_chunk": first_chunk,
            "predicted_grasp_xy_m": anchor_meters[0].tolist(), "predicted_place_xy_m": anchor_meters[1].tolist(),
            **env.outcome(color, side)}


def summarize(rows):
    metrics = ("picked_target", "picked_other", "placed_target", "placed_other_zone", "success")
    outcomes = {}
    for index, label in enumerate(COMMANDS):
        selected = [row for row in rows if row["command"] == index]
        if selected:
            outcomes[label] = {"trials": len(selected), **{name: sum(row[name] for row in selected) for name in metrics}}
    by_layout = {}
    for row in rows:
        by_layout.setdefault(row["layout"], {})[row["command"]] = row
    complete = [group for group in by_layout.values() if len(group) == len(COMMANDS)]
    return {"trials": len(rows), **{name: sum(row[name] for row in rows) for name in metrics},
            "by_instruction": outcomes, "four_command_layouts": len(complete),
            "all_four_correct": sum(all(row["success"] for row in group.values()) for group in complete),
            "first_chunk_invariant": sum(all(group[index]["first_chunk"] == group[0]["first_chunk"]
                                             for index in range(1, len(COMMANDS))) for group in complete)}


def plot_results(path, summary, run, split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (outcome, learning, grounding) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    figure.suptitle("PiPER X | Language-conditioned pick and place", fontweight="bold", fontsize=16)
    markers = ("picked_target", "placed_target", "success", "all_four_correct")
    colors = {"language": "#18726b", "no_language": "#ad603d"}
    for index, (mode, stats) in enumerate(summary.items()):
        rates = [stats[key] / stats["trials"] for key in markers[:-1]]
        rates.append(stats["all_four_correct"] / stats["four_command_layouts"] if stats["four_command_layouts"] else 0.)
        positions = np.arange(len(markers)) + (index - 0.5) * .32
        bars = outcome.bar(positions, rates, width=.30, color=colors[mode], label=MODES[mode])
        outcome.bar_label(bars, labels=[f"{rate:.0%}" for rate in rates], padding=3, fontsize=8)
        log = [json.loads(line) for line in (run / mode / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        learning.plot([row["update"] for row in log], [row["validation_l1"] for row in log], "o-",
                      color=colors[mode], markersize=3, label=MODES[mode])
        grounding.plot([row["update"] for row in log], [row["grasp_xy_mean_mm"] for row in log], "o-",
                       color=colors[mode], markersize=3, label=MODES[mode])
    outcome.set_xticks(range(4), ("Pick target", "Place in zone", "Full success", "All 4\nper layout"))
    outcome.set(title=f"Paired rollout ({split} split)", ylim=(0, 1.12), ylabel="Success rate")
    outcome.yaxis.set_major_formatter(PercentFormatter(1.))
    learning.set(title="Validation action error", xlabel="Training updates", ylabel="Normalized action MAE")
    grounding.set(title="Validation grasp XY error", xlabel="Training updates", ylabel="Mean distance (mm)")
    for axis in (outcome, learning, grounding):
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    learning.legend(frameon=False, loc="best", fontsize=8)
    figure.savefig(path, dpi=155)
    plt.close(figure)


def save_replay(output, env, model, image, layout, replan, device):
    """并排展示完全相同的开局和四条指令下的物理回放。"""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    width, height = 384, 416
    font = ImageFont.load_default(size=18)
    panels = []
    with mujoco.Renderer(env.model, height=width, width=width) as renderer:
        for index, text in enumerate(COMMANDS):
            frames = []

            def capture(current):
                panel = Image.new("RGB", (width, height), "#192734")
                panel.paste(Image.fromarray(frames_for(current, renderer, CAMERA)), (0, 32))
                ImageDraw.Draw(panel).text((10, 6), f"{CAPTIONS[index]}  |  {current.frame / FPS:.1f} s",
                                           fill="white", font=font)
                frames.append(panel)

            result = rollout(env, model, image, layout, text, replan, device, capture)
            label = "SUCCESS" if result["success"] else "MISSED"
            fill = "#99e7bb" if result["success"] else "#ffb095"
            ImageDraw.Draw(frames[-1]).text((250, 6), label, fill=fill, font=font)
            panels.append(frames)

    def mosaic(frame):
        canvas = Image.new("RGB", (width * 2, height * 2))
        for index, frames in enumerate(panels):
            canvas.paste(frames[frame], ((index % 2) * width, (index // 2) * height))
        return canvas

    mosaic(-1).save(output / "instruction_swap.png")
    writer = imageio_ffmpeg.write_frames(str(output / "instruction_swap.mp4"), (width * 2, height * 2),
                                        fps=FPS, codec="libx264", output_params=["-movflags", "+faststart"])
    try:
        writer.send(None)
        for frame in range(HORIZON + 1):
            writer.send(np.asarray(mosaic(frame)))
        ending = np.asarray(mosaic(-1))
        for _ in range(FPS):
            writer.send(ending)
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replan", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--count", type=int, help="only use the first N held-out layouts")
    parser.add_argument("--instruction", help="run one supported Chinese instruction")
    parser.add_argument("--layout-index", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.replan <= CHUNK or args.count is not None and args.count < 1:
        parser.error("replan must fit the action chunk and count must be positive")
    if args.instruction is not None:
        try:
            color, side = encode_instruction(args.instruction)
        except ValueError as error:
            parser.error(str(error))

    torch.set_num_threads(1)
    device = torch.device(args.device)
    data_root = args.run / "dataset"
    manifest_data = (data_root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    if manifest["commands"] != list(COMMANDS) or manifest["horizon"] != HORIZON:
        raise ValueError("Dataset command mapping or horizon does not match the task")
    split = manifest["splits"][args.split]
    all_layouts = [Layout(**item) for item in split["layouts"]]
    with np.load(data_root / f"{args.split}.npz", allow_pickle=False) as dataset:
        images = dataset["images"]
    if images.shape != (len(all_layouts), IMAGE_SIDE, IMAGE_SIDE, 3):
        raise ValueError("Dataset test images do not match the held-out layouts")
    if args.instruction is not None:
        if not 0 <= args.layout_index < len(all_layouts):
            parser.error("layout index outside the selected split")
        indices, instructions, modes = [args.layout_index], [2 * color + side], ("language",)
    else:
        indices, instructions, modes = list(range(len(all_layouts)))[:args.count], range(len(COMMANDS)), tuple(MODES)
    models, provenance = load_models(args.run, manifest_data, modes, device)
    output_name = "single" if args.instruction is not None else "benchmark"
    if args.split != "test":
        output_name = f"{output_name}-{args.split}"
    destination = args.output or args.run / output_name
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    env = InstructionPickPlace()
    rows, summary = {}, {}
    for mode, model in models.items():
        rows[mode] = [{"layout": index, "command": command,
                       **rollout(env, model, images[index], all_layouts[index], COMMANDS[command], args.replan, device)}
                      for index in indices for command in instructions]
        summary[mode] = summarize(rows[mode])
        metrics = summary[mode]
        print(f"{mode}: success {metrics['success']}/{metrics['trials']}  target pick {metrics['picked_target']}/"
              f"{metrics['trials']}  full layouts {metrics['all_four_correct']}/{metrics['four_command_layouts']}", flush=True)
    example = max(indices, key=lambda index: sum(row["success"] for row in rows["language"] if row["layout"] == index))
    save_video = not args.no_video and args.instruction is None
    result = {"split": args.split, "seed": split["seed"], "replan": args.replan, "models": provenance,
              "summary": summary, "rows": rows, "replay_layout": example if save_video else None}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as stage:
        output = Path(stage)
        (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.instruction is None:
            plot_results(output / "benchmark.png", summary, args.run, args.split)
        if save_video:
            save_replay(output, env, models["language"], images[example], all_layouts[example], args.replan, device)
        output.rename(destination)


if __name__ == "__main__":
    main()
