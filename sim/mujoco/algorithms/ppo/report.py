"""从训练日志和配对评测记录生成静态图。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .train import DEFAULT_RUN


METHODS = {"ik": ("IK baseline", "#68717d", "s"), "ppo": ("PPO", "#b45327", "o"),
           "residual": ("Residual PPO", "#08757e", "D"),
           "visual-ik": ("Stereo + IK", "#68717d", "s"),
           "visual-residual": ("Stereo + residual PPO", "#08757e", "D"),
           "oracle-residual": ("State + residual PPO", "#b45327", "o")}
CONDITIONS = {"nominal": "Nominal", "in_range": "Training range", "stress": "Stress test",
              "low_friction": "Low friction", "dim": "Dim images", "occlusion": "Occlusion",
              "combined": "Combined"}


def training_chart(run, output, modes=("ppo", "residual")):
    figure, axes = plt.subplots(2, 1, figsize=(8.5, 6.8), sharex=True, layout="constrained")
    figure.suptitle("PiPER X lift learning curves", fontsize=16, fontweight="semibold")
    for mode in modes:
        folder = run / mode
        config = json.loads((folder / "config.json").read_text())
        rows = [row for row in map(json.loads, (folder / "train.jsonl").read_text().splitlines())
                if "validation_success" in row]
        label, color, marker = METHODS[mode]
        steps = np.array([row["steps"] for row in rows]) / 1000
        validation_rate = np.array([row["validation_success"] for row in rows]) / config["validation_starts"]
        axes[0].plot(steps, validation_rate, label=label, color=color, marker=marker, markersize=5)
        axes[1].plot(steps, [row["validation_return"] for row in rows], label=label, color=color,
                     marker=marker, markersize=5)
    axes[0].set(ylabel="Held for 0.5 s", ylim=(-0.04, 1.08))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].set(xlabel="Training actions (thousands)", ylabel="Mean validation return")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.25)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def benchmark_chart(results, output):
    groups = list(results["summary"])
    methods = tuple(results["summary"][groups[0]])
    centers = np.arange(len(groups))
    figure, axis = plt.subplots(figsize=(max(8.5, len(groups) * 1.8), 4.8), layout="constrained")
    axis.set_title("Lift and hold on matched starts", fontsize=16, fontweight="semibold", loc="left")
    for index, mode in enumerate(methods):
        label, color, _ = METHODS[mode]
        rows = [results["summary"][group][mode] for group in groups]
        bars = axis.bar(centers + 0.24 * (index - 1), [row["success"] / row["trials"] for row in rows],
                        width=0.21, label=label, color=color, edgecolor="#f8f8f8", hatch=("", "//", "..")[index])
        axis.bar_label(bars, [f"{row['success']}/{row['trials']}" for row in rows], padding=4, fontsize=8)
    axis.set(xticks=centers, xticklabels=[CONDITIONS[group] for group in groups], ylim=(0, 1.14), ylabel="Success rate")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper right", bbox_to_anchor=(1, 1.18), ncols=len(methods), frameon=False)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    results = args.results or (args.run / "benchmark/results.json")
    summary = json.loads(results.read_text())
    training_chart(args.run, results.with_name("training.png"), tuple(summary["checkpoints"]))
    benchmark_chart(summary, results.with_name("benchmark.png"))


if __name__ == "__main__":
    main()
