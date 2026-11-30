# 将离线评估结果、训练日志和已有回放拼成可读的 HTML 实验报告。
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.tasks.pick_place.environment import FPS


COLORS = {"expert": "#19877d", "replay": "#9b662d", "act": "#344caa"}
LABELS = {"expert": "Scripted expert", "replay": "Fixed replay", "act": "ACT"}
BENCH_LABELS = {"expert": "Expert", "replay": "Fixed replay", "rgb_act": "RGB ACT",
                "keypoint_act": "Keypoint ACT", "residual_act": "Residual ACT"}
BENCH_COLORS = {"expert": "#73818e", "replay": "#bbc4cb", "rgb_act": "#b27439",
                "keypoint_act": "#536eb4", "residual_act": "#087f72"}
GROUP_LABELS = {"original_region": "Original region", "held_out_x": "Held-out strip",
                "extrapolation": "Extrapolation"}


def loss_chart(folders, output):
    # 两条曲线都是归一化动作 L1，验证曲线用推理路径计算。总训练损失另含 KL。
    fig, axes = plt.subplots(1, len(folders), figsize=(5.5 * len(folders), 3.2), squeeze=False, sharey=True)
    for axis, (file, label) in zip(axes[0], folders, strict=True):
        rows = [json.loads(line) for line in (RUN / file).read_text().splitlines()]
        steps = [row["step"] for row in rows]
        axis.plot(steps, [row["train_l1"] for row in rows], label="Train", color="#344caa")
        axis.plot(steps, [row["validation_l1"] for row in rows], label="Validation", color="#19877d")
        axis.set(title=label, xlabel="Optimizer step", ylim=(0, None))
        axis.legend(frameon=False)
    axes[0, 0].set_ylabel("Normalized action L1")
    fig.savefig(output / "loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def outcome_chart(result, output):
    # 每个空间组按方法并列展示抓起率与入盒率，柱上保留次数和试次总数。
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4), sharey=True, layout="constrained")
    methods = list(LABELS)
    for axis, (split, values) in zip(axes, result["summary"].items(), strict=True):
        locations = np.arange(len(methods))
        for offset, key, name, alpha in ((-0.17, "lifted", "Lift", 0.40), (0.17, "success", "Place", 1.0)):
            fractions = [values[method][key] / values[method]["trials"] for method in methods]
            marks = axis.bar(locations + offset, fractions, width=0.32, color=[COLORS[method] for method in methods],
                             alpha=alpha, label=name)
            axis.bar_label(marks, [f"{values[method][key]}/{values[method]['trials']}" for method in methods], fontsize=8)
        axis.set(xticks=locations, xticklabels=[LABELS[method] for method in methods], ylim=(0, 1.16),
                 title="New starts in training region" if split == "in_distribution" else "Held-out X strip")
        axis.legend(frameon=False)
    axes[0].set_ylabel("Fraction of trials")
    fig.savefig(output / "outcomes.png", dpi=150)
    plt.close(fig)


def trace_chart(output):
    # 同一起点的三段回放可对齐比较。实线为反馈，虚线为位置环目标。
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.2), sharex=True, layout="constrained")
    for method, color in COLORS.items():
        with np.load(output / f"{method}.npz") as trace:
            time = trace["time"]
            axes[0].plot(time, trace["state"][:, 1], color=color, label=LABELS[method])
            axes[0].plot(time, trace["action"][:, 1], color=color, linestyle="--", alpha=0.55)
            axes[1].plot(time, trace["state"][:, -1] * 1000, color=color)
            axes[1].plot(time, trace["action"][:, -1] * 1000, color=color, linestyle="--", alpha=0.55)
            axes[2].plot(time, trace["block_xyz"][:, 2] * 100, color=color)
    axes[0].legend(ncol=3, loc="lower right", frameon=False)
    axes[0].set(title="Matched start | measured (solid), command target (dashed)", ylabel="J2 angle (rad)")
    axes[1].set_ylabel("Jaw width (mm)")
    axes[2].set(xlabel="Simulation time (s)", ylabel="Block height (cm)")
    fig.savefig(output / "trace.png", dpi=150)
    plt.close(fig)


def benchmark_chart(output):
    result = json.loads((output / "results.json").read_text())
    groups = list(result["summary"])
    methods = list(result["summary"][groups[0]])
    target = methods[-1]
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    panels = fig.add_gridspec(2, 2, height_ratios=(1, 1.15))
    rates = fig.add_subplot(panels[0, :])
    locations = np.arange(len(groups))
    width = 0.76 / len(methods)
    for index, method in enumerate(methods):
        rows = [result["summary"][group][method] for group in groups]
        positions = locations + (index - (len(methods) - 1) / 2) * width
        bars = rates.bar(positions, [row["success"] / row["trials"] for row in rows], width=width * 0.91,
                        color=BENCH_COLORS[method], label=BENCH_LABELS[method])
        rates.bar_label(bars, [f"{row['success']}/{row['trials']}" for row in rows], padding=2, fontsize=8)
    rates.set(xticks=locations, xticklabels=[GROUP_LABELS[group] for group in groups],
              ylim=(0, 1.16), ylabel="Placement success", title="PiPER X matched-start benchmark")
    rates.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    rates.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncols=len(methods), frameon=False)
    for index, method in enumerate(("rgb_act", target)):
        spatial = fig.add_subplot(panels[1, index])
        for group, color in (("original_region", "#e9edf4"), ("held_out_x", "#e7f0fd"),
                             ("extrapolation", "#fff0e1")):
            lower, upper = result["boxes_m"][group]
            spatial.axvspan(lower[0] * 100, upper[0] * 100, color=color, zorder=0)
        rows = [row for row in result["trials"] if row["method"] == method]
        for lifted, placed, marker, color, label in ((True, True, "o", "#087f72", "Placed"),
                (True, False, "^", "#b56c29", "Lift only"), (False, False, "x", "#9b3b4d", "No lift")):
            starts = [row["start_xy_m"] for row in rows if row["lifted"] == lifted and row["success"] == placed]
            points = np.asarray(starts).reshape(-1, 2) * 100
            spatial.scatter(*points.T, s=19, marker=marker, color=color, alpha=0.82, label=label)
        spatial.set(xlabel="Block start X (cm)", ylabel="Block start Y (cm)",
                    title=BENCH_LABELS[method], xlim=(39.8, 53.4), ylim=(-5.5, 5.5))
        if index == 1:
            spatial.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3, frameon=False)
    fig.savefig(output / "benchmark.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Make a review page for the PiPER X experiment.")
    parser.add_argument("--output", default="evaluation")
    parser.add_argument("--benchmark", type=Path, help="Plot a matched-start benchmark directory")
    args = parser.parse_args()
    if args.benchmark is not None:
        benchmark_chart(args.benchmark)
        return
    output = RUN / args.output
    result = json.loads((output / "results.json").read_text())
    manifest = json.loads((RUN / "manifest.json").read_text())
    outcomes = result["summary"]
    folders = [("train.jsonl", "Original ACT")]
    if (RUN / "train_motion.jsonl").exists():
        folders.append(("train_motion.jsonl", "ACT after fixed reset settling"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.17, "font.size": 10})
    loss_chart(folders, output)
    outcome_chart(result, output)
    trace_chart(output)
    rows = []
    for method, label in LABELS.items():
        counts = [outcomes[split][method] for split in outcomes]
        cells = "".join(f"<td>{value['lifted']}/{value['trials']}</td><td>{value['success']}/{value['trials']}</td>"
                        for value in counts)
        rows.append(f"<tr><th scope='row'>{label}</th>{cells}</tr>")
    recordings = []
    for label, video in result["videos"].items():
        variants = {"act_failure": "ACT 失败样例", "act_success": "ACT 成功样例"}
        kind = variants.get(label, LABELS.get(label, label))
        status = "入盒成功" if video["success"] else ("抓起后未入盒" if video["lifted"] else "未稳定抓起")
        x, y = video["start_xy_m"]
        recordings.append(f"<figure><figcaption>{kind} · {status} · ({x:.3f}, {y:+.3f}) m</figcaption>"
                          f"<video controls playsinline preload='metadata' src='{video['file']}'></video></figure>")
    valid_count = len(manifest["episodes"])
    frame_count = sum(episode["frames"] for episode in manifest["episodes"])
    compare = (' · <a href="../evaluation/index.html">首版 ACT</a>' if args.output != "evaluation" else "")
    html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiPER X · MuJoCo 抓放实验</title>
<style>
body {{ color:#182034; background:#f8fafb; font:16px/1.6 system-ui,sans-serif; margin:0; }}
main {{ width:min(1060px,calc(100% - 36px)); margin:36px auto 64px; }}
h1 {{ font-size:clamp(1.65rem,4vw,2.65rem); line-height:1.2; margin:0; }}
h2 {{ margin:34px 0 8px; font-size:1.24rem; }} p {{ margin:8px 0 12px; }}
.muted {{ color:#42546a; }} table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; vertical-align:top; padding:8px; border-bottom:1px solid #d6e0e7; }}
figure {{ margin:0; }} video,img {{ width:100%; height:auto; display:block; }} video {{ background:#13181e; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr)); gap:14px; }}
a {{ color:#344caa; }} code {{ overflow-wrap:anywhere; }}
</style>
<main>
<h1>PiPER X 桌面抓放实验</h1>
<p class="muted">MuJoCo · {valid_count} 条成功示范 · {frame_count:,} 帧 · {FPS} Hz</p>
<p><a href="results.json">逐试次结果</a> · <a href="../manifest.json">数据切分</a> · <a href="../../../sim/mujoco/STUDY.md">代码导读</a>{compare}</p>
<h2>闭环评估</h2>
<p>ACT 检查点为第 {result['step']:,} 步。每执行 {result.get('replan_steps', 5)} 帧重新读取腕部画面和关节状态。
三个方法从相同位置开始。留出区域的方块 X 坐标超出训练采样区间。</p>
<table><thead><tr><th>方法</th><th>区内抓起</th><th>区内入盒</th><th>留出抓起</th><th>留出入盒</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<img src="outcomes.png" alt="三种方法的抓起率和入盒率对比">
<h2>回放</h2><div class="grid">{''.join(recordings)}</div>
<h2>观测与动作对齐</h2>
<p>对照同一起始位置的 J2、夹爪宽度和方块高度。实线表示仿真反馈，虚线表示控制目标。</p>
<img src="trace.png" alt="回放中的关节角、夹爪目标和方块高度时间序列">
<h2>训练曲线</h2>
<p>两版 ACT 的采样窗口不同。验证误差反映离线动作拟合，抓放完成率来自上方闭环实验。</p>
<img src="loss.png" alt="训练与验证集的归一化动作误差">
</main></html>
"""
    (output / "index.html").write_text(html, encoding="utf-8")
    print(output / "index.html")


if __name__ == "__main__":
    main()
