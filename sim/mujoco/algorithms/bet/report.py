"""将同一起点的方块轨迹投影到桌面平面。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from sim.mujoco.robots.piper_x import TRAY_CENTER, TRAY_HALF_SIZE
from sim.mujoco.tasks.pick_place.detour import POST_RADIUS, POST_XY

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    examples = json.loads(args.results.read_text())["examples"]
    if not examples:
        parser.error("results contain no matched replays")
    folder = args.results.parent
    figure, axis = plt.subplots(figsize=(8.0, 6.4), layout="constrained")
    axis.set_title("Same start, two demonstrated ways around the post", fontsize=14, loc="left")
    tray_corner = np.subtract(TRAY_CENTER, TRAY_HALF_SIZE) * 100
    axis.add_patch(Rectangle(tray_corner, *(np.asarray(TRAY_HALF_SIZE) * 200), edgecolor="#83958d", linewidth=1.3,
                             facecolor="#e9f1ed", zorder=1))
    axis.add_patch(Circle(np.asarray(POST_XY) * 100, POST_RADIUS * 100, facecolor="#c3c9e4",
                          edgecolor="#3e4c80", zorder=3))
    axis.annotate("Post", np.asarray(POST_XY) * 100, xytext=(4, 17), textcoords="offset points", color="#29345c")
    axis.text(35.5, 21.5, "Tray", color="#485a51")
    for name, label, color, style in (("mlp", "MLP (post contact)", "#626873", "--"),
                                      ("bet_inner", "BeT · inner route", "#087881", "-"),
                                      ("bet_outer", "BeT · outer route", "#ad4a23", "-.")):
        if name == "mlp" and not examples[name]["post_contact"]:
            label = "MLP"
        with np.load(folder / f"{name}.npz") as trace:
            xy = trace["block_xyz"][:, :2] * 100
        axis.plot(*xy.T, linestyle=style, color=color, linewidth=2.4, label=label, zorder=4)
        axis.scatter(*xy[-1], color=color, marker="s", s=17, zorder=5)
    start = np.asarray(examples["bet_inner"]["start_xy_m"]) * 100
    axis.scatter(*start, color="#222831", s=33, zorder=5)
    axis.annotate("Shared start", start, xytext=(9, 2), textcoords="offset points")
    axis.set(xlabel="World X (cm)", ylabel="World Y (cm)", aspect="equal", xlim=(29, 56.5), ylim=(-4.5, 25))
    axis.grid(alpha=0.25, zorder=0)
    axis.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncols=3, frameon=False)
    figure.savefig(folder / "routes.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
