"""画配对评测图，并用同一开局并排展示两条指令。"""

import mujoco
import numpy as np

from sim.mujoco.tasks.pick_place.attribute_grasp import AttributeGrasp
from sim.mujoco.tasks.pick_place.environment import frames_for
from sim.mujoco.tasks.pick_place.instruction import FPS
from sim.mujoco.tasks.pick_place.object_grasp import CAMERA

from ..grasp.evaluate import rollout


def plot_results(path, summaries, split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axis = plt.subplots(figsize=(8.7, 4.4), layout="constrained")
    figure.suptitle(f"PiPER X | Same-color grounding ({split} split)", fontweight="bold")
    methods = (("rule", "Geometry rule", "#ad603d"), ("learned", "Learned ranker", "#18726b"),
               ("constant_text", "Fixed descriptor", "#395783"))
    metrics = (("selected", "trials"), ("success", "trials"), ("both_selected", "pairs"), ("both_success", "pairs"))
    for index, (key, label, color) in enumerate(methods):
        stats = summaries[key]
        rates = [stats[value] / stats[total] for value, total in metrics]
        bars = axis.bar(np.arange(len(metrics)) + (index - 1) * .26, rates, .23, label=label, color=color)
        axis.bar_label(bars, labels=[f"{stats[value]}/{stats[total]}" for value, total in metrics], padding=3, fontsize=8)
    axis.set_xticks(range(len(metrics)), ("Select target", "Grasp and place", "Both targets selected", "Both tasks succeed"))
    axis.set_ylim(0, 1.12)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_replay(output, scene, example):
    save_comparison(output, [(scene, row) for row in example])


def save_comparison(output, examples, caption=None):
    """按给定次序并排重跑，可为每列添加实验说明。"""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    width, header = 384, 48 if caption is None else 80
    font = ImageFont.load_default(size=18)
    caption_font = ImageFont.load_default(size=15) if caption is not None else None
    clips = []
    for scene, row in examples:
        env = AttributeGrasp(scene.objects)
        with mujoco.Renderer(env.model, width=width, height=width) as renderer:
            frames = []
            description = ("Longer box", "Taller box")[row["description"]]
            destination = ("left zone", "right zone")[row["zone"]]
            candidate = ("left box", "right box")[row["candidate"]] if row["candidate"] is not None else "no candidate"

            def capture(current):
                view = Image.fromarray(frames_for(current, renderer, CAMERA))
                image = Image.new("RGB", (width, width + header), "#192734")
                image.paste(view, (0, header))
                draw = ImageDraw.Draw(image)
                draw.text((9, 3), f"{description} to {destination}", font=font, fill="white")
                draw.text((9, 25), f"Selected {candidate}  |  {current.frame / FPS:.1f}s", font=font, fill="#afe0e3")
                if caption is not None:
                    draw.text((9, 49), caption(scene, row), font=caption_font, fill="#e2d4ae")
                frames.append(image)

            outcome = rollout(env, scene, row["pose"], row["target_object"], row["zone"], capture)
            success = row["selected"] and outcome["success"]
            if success != row["success"]:
                raise RuntimeError("Paired replay did not reproduce the recorded outcome")
            ImageDraw.Draw(frames[-1]).text((width - 9, 25), "SUCCESS" if success else "FAILED", font=font,
                                          fill="#99e7bb" if success else "#ffb095", anchor="ra")
            clips.append(frames)

    def mosaic(index):
        image = Image.new("RGB", (width * len(clips), width + header))
        for panel, frames in enumerate(clips):
            image.paste(frames[min(index, len(frames) - 1)], (panel * width, 0))
        return image

    last = max(map(len, clips)) - 1
    mosaic(0).save(output / "replay_start.png")
    ending = mosaic(last)
    ending.save(output / "replay_end.png")
    writer = imageio_ffmpeg.write_frames(str(output / "paired_replay.mp4"), ending.size, fps=FPS, codec="libx264",
                                        output_params=["-movflags", "+faststart"])
    try:
        writer.send(None)
        for index in range(last + 1):
            writer.send(np.asarray(mosaic(index)))
        for _ in range(FPS):
            writer.send(np.asarray(ending))
    finally:
        writer.close()
