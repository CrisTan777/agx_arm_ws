"""把配对抓放结果画成按区域分组的计数图。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


METHODS = {"mlp": ("MLP", "#016d77", ""), "diffusion": ("Diffusion Policy", "#d77332", "//"),
           "residual_act": ("Residual ACT", "#526399", "..")}
REGIONS = {"original_region": "In training region", "held_out_x": "Held-out strip", "extrapolation": "Extrapolation"}


def chart(results, output):
    summary = results["summary"]
    groups = list(summary)
    methods = list(summary[groups[0]])
    centers = np.arange(len(groups))
    width = 0.77 / len(methods)
    figure, axes = plt.subplots(2, 1, figsize=(8.7, 6.4), sharex=True, layout="constrained")
    figure.suptitle("PiPER X pick-and-place on matched MuJoCo starts", fontsize=16, fontweight="semibold")
    for axis, (key, title) in zip(axes, (("lifted", "Lifted the cube"), ("success", "Placed stably in the tray")),
                                  strict=True):
        for index, method in enumerate(methods):
            label, color, hatch = METHODS[method]
            rows = [summary[group][method] for group in groups]
            fractions = [row[key] / row["trials"] for row in rows]
            bars = axis.bar(centers + (index - (len(methods) - 1) / 2) * width, fractions, width * 0.91,
                            label=label, color=color, hatch=hatch, edgecolor="#f8f8f8", linewidth=0.6)
            axis.bar_label(bars, [f"{row[key]}/{row['trials']}" for row in rows], padding=4, fontsize=9)
        axis.set_title(title, loc="left", fontsize=12)
        axis.set_ylim(0, 1.16)
        axis.set_yticks((0, 0.25, 0.5, 0.75, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dddddd", linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.10), ncols=len(methods), frameon=False, borderaxespad=0)
    axes[1].set_xticks(centers, [REGIONS[group] for group in groups])
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    chart(json.loads(args.results.read_text()), args.results.with_name("benchmark.png"))


if __name__ == "__main__":
    main()
