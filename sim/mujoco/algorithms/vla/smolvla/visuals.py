"""呈现进区成功率和同一开局四条指令的仿真回放。"""

import numpy as np

from ..evaluate import CAPTIONS
from sim.mujoco.tasks.pick_place.environment import frames_for
from sim.mujoco.tasks.pick_place.instruction import CAMERA, FPS, HORIZON


def plot_results(path, summary, split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (overall, commands) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    figure.suptitle(f"PiPER X | Four-command RGB pick and place ({split})", fontweight="bold")
    group_step = .8 / len(summary)
    colors = {"ACT": "#3c5e88", "SmolVLA": "#a8652e", "SmolVLA + XY": "#187567"}
    for index, (model, result) in enumerate(summary.items()):
        offset = (index - (len(summary) - 1) / 2) * group_step
        metrics = [(result[key], result["trials"]) for key in ("picked_target", "success")]
        metrics.append((result["all_four_correct"], result["four_command_layouts"]))
        individual = [(trial["success"], trial["trials"]) for trial in result["by_instruction"].values()]
        for axis, values in ((overall, metrics), (commands, individual)):
            bars = axis.bar(np.arange(len(values)) + offset, [count / total for count, total in values],
                            width=.8 * group_step, label=model, color=colors[model])
            axis.bar_label(bars, labels=[f"{count}/{total}" for count, total in values], padding=3, fontsize=8)
    overall.set(title="Picking and placing", ylabel="Success rate")
    overall.set_xticks(range(3), ("Picked target", "Full task", "All four per layout"))
    commands.set(title="Full task by instruction")
    commands.set_xticks(range(len(CAPTIONS)), CAPTIONS)
    for axis in (overall, commands):
        axis.set_ylim(0, 1.20)
        axis.set_yticks(np.arange(0, 1.01, .25))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="upper center", ncols=len(summary), fontsize=8)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_replay(output, env, examples):
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    width, height = 304, 336
    font = ImageFont.load_default(size=15)
    panels = []
    with mujoco.Renderer(env.model, height=width, width=width) as renderer:
        for model, run, expected in examples:
            for command, text in enumerate(CAPTIONS):
                frames = []

                def capture(current):
                    panel = Image.new("RGB", (width, height), "#192734")
                    panel.paste(Image.fromarray(frames_for(current, renderer, CAMERA)), (0, 32))
                    ImageDraw.Draw(panel).text((7, 7), f"{model} | {text} | {current.frame / FPS:.1f}s", font=font, fill="white")
                    frames.append(panel)

                result = run(command, capture)
                if result["success"] != expected[command]["success"] or len(frames) != HORIZON + 1:
                    raise RuntimeError(f"Replay diverged for {model}, {text}")
                success = result["success"]
                ImageDraw.Draw(frames[-1]).text((width - 7, 7), "PASS" if success else "MISS", font=font,
                                               fill="#a6e5c6" if success else "#ffb095", anchor="ra")
                panels.append(frames)

    size = (width * len(CAPTIONS), height * len(examples))

    def mosaic(frame):
        canvas = Image.new("RGB", size)
        for index, panel in enumerate(panels):
            row, column = divmod(index, len(CAPTIONS))
            canvas.paste(panel[frame], (column * width, row * height))
        return canvas

    mosaic(0).save(output / "replay_start.png")
    ending = mosaic(-1)
    ending.save(output / "replay_end.png")
    writer = imageio_ffmpeg.write_frames(str(output / "paired_replay.mp4"), size, fps=FPS, codec="libx264",
                                        output_params=["-movflags", "+faststart"])
    try:
        writer.send(None)
        for index in range(HORIZON + 1):
            writer.send(np.asarray(mosaic(index)))
        for _ in range(FPS):
            writer.send(np.asarray(ending))
    finally:
        writer.close()
