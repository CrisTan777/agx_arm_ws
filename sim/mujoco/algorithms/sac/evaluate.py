"""评估最终策略，生成配对计数、训练曲线和同一起点的左右放置回放。"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import FPS
from sim.mujoco.tasks.pick_place.placement import GOAL_RADIUS, XY_STEP, Placement, PlacementStart

from .policy import Actor
from .train import DEFAULT_RUN, MODES, VALIDATION_SEED, episode, paired_starts


LABELS = {"dense": "SAC / dense", "sparse": "SAC / sparse", "her": "SAC + HER / sparse", "ik": "Scripted IK"}
COLORS = {"dense": "#20688c", "sparse": "#a4531a", "her": "#137b61", "ik": "#74678a"}
REGIONS = {"train": "In-range targets", "held_out": "Held-out targets"}


def scripted_command(obs):
    """用最后两维恢复目标误差，作为任务可达性的脚本对照。"""
    error = obs[-2:] * 0.12
    release = 1.0 if error.norm() < 0.006 else -1.0
    return torch.cat(((error / XY_STEP).clamp(-1, 1), obs.new_tensor([release])))


def read_experiment(run, seeds):
    policies, histories, configs = {}, {}, {}
    for seed in seeds:
        configs[seed] = {}
        for mode in MODES:
            folder = run / f"seed-{seed}" / mode
            checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
            config = checkpoint["config"]
            if (config["mode"], config["seed"], checkpoint["step"]) != (mode, seed, config["steps"]):
                raise ValueError(f"Unexpected checkpoint in {folder}")
            policy = Actor(config["observation_size"]).eval()
            policy.load_state_dict(checkpoint["actor"])
            policies[seed, mode] = policy.command
            with (folder / "train.jsonl").open(encoding="utf-8") as log:
                histories[seed, mode] = [json.loads(line) for line in log]
            configs[seed][mode] = config
    comparable = {json.dumps({key: value for key, value in config.items()
                              if key not in {"mode", "her_probability", "seed"}}, sort_keys=True)
                  for group in configs.values() for config in group.values()}
    if len(comparable) != 1:
        raise ValueError("Checkpoints must share the same training settings and budget")
    return policies, histories, configs


def paired_trials(env, starts, policies):
    trials, summary = [], {}
    for region, scenarios in starts.items():
        summary[region] = {}
        for (seed, mode), policy in policies.items():
            rows = [{"region": region, "mode": mode, "seed": seed, "trial": index, **asdict(scenario),
                     **episode(env, policy, scenario)} for index, scenario in enumerate(scenarios)]
            group = summary[region].setdefault(mode, {})
            group[seed] = {"trials": len(rows), "success": sum(row["success"] for row in rows),
                           "settled": sum(row["settled"] for row in rows), "dropped": sum(row["dropped"] for row in rows),
                           "warning_trials": sum(any(row["warnings"]) for row in rows),
                           "distance_cm": float(np.mean([row["distance_m"] for row in rows]) * 100)}
            print(region, mode, seed, group[seed], flush=True)
            trials.extend(rows)
    return summary, trials


def figures(output, seeds, histories, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    figure, (learning, test) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained",
                                           gridspec_kw={"width_ratios": (1.5, 1)})
    figure.suptitle("PiPER X | Goal-conditioned tabletop placement", fontsize=16, fontweight="bold")
    for mode in MODES:
        rows = [histories[seed, mode] for seed in seeds]
        steps = [item["step"] for item in rows[0]]
        rates = np.asarray([[item["validation_successes"] / item["validation_count"] for item in group]
                            for group in rows])
        learning.fill_between(steps, rates.min(axis=0), rates.max(axis=0), alpha=0.14, color=COLORS[mode])
        learning.plot(steps, rates.mean(axis=0), color=COLORS[mode], marker=".", label=LABELS[mode])
    learning.axhline(0.8, color="#697387", linewidth=1, linestyle=":")
    learning.set(title="Validation during learning", xlabel="Training decisions in MuJoCo", ylabel="Placement success")
    learning.legend(loc="lower right", frameon=False, fontsize=9)
    for index, mode in enumerate((*MODES, "ik")):
        for region_index, region in enumerate(REGIONS):
            rows = summary[region][mode].values()
            rates = [item["success"] / item["trials"] for item in rows]
            position = index + (region_index - 0.5) * 0.34
            test.bar(position, np.mean(rates), color=COLORS[mode], width=0.30, alpha=(1, 0.5)[region_index],
                     hatch=(None, "//")[region_index])
            test.scatter([position] * len(rates), rates, color="#183145", s=13, zorder=3)
    test.set(title="Final checkpoints on paired trials", ylabel="Placement success")
    test.set_xticks(range(4), ("Dense", "Sparse", "HER", "IK"))
    legend = [Patch(facecolor="#66768a", label=REGIONS["train"]),
              Patch(facecolor="#bcc5d0", edgecolor="#66768a", hatch="//", label=REGIONS["held_out"])]
    test.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=2, frameon=False, fontsize=9)
    for axis in (learning, test):
        axis.set_ylim(0, 1.08)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", color="#dfe5eb")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    figure.savefig(output / "learning_and_test.png", dpi=160)
    plt.close(figure)


def goal_switch(env, policy, mode, output, *, video, label=None):
    scenarios = [PlacementStart((0.44, 0.0), (0.44, direction * 0.066)) for direction in (-1, 1)]
    if not video:
        return [{**asdict(start), **episode(env, policy, start)} for start in scenarios]

    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    label = label or LABELS[mode]
    panels, results = [], []
    title_font = ImageFont.load_default(size=20)
    info_font = ImageFont.load_default(size=15)
    with mujoco.Renderer(env.model, height=320, width=480) as renderer:
        for scenario in scenarios:
            frames, trace = [], []

            def capture(current, action):
                renderer.update_scene(current.data, camera="overview")
                picture = Image.new("RGB", (480, 384), "#121d28")
                picture.paste(Image.fromarray(renderer.render()), (0, 38))
                draw = ImageDraw.Draw(picture)
                goal_cm = current.goal_xy * 100
                draw.text((12, 8), f"{label}   |   y = {goal_cm[1]:+.1f} cm", fill="white", font=title_font)
                phase = "Lower and release" if current.release_started else "Carry"
                if current.finished:
                    phase = "SUCCESS" if current.success else "MISSED"
                distance = np.linalg.norm(current.block[:2] - current.goal_xy) * 100
                draw.text((12, 363), f"{current.frame / FPS:.2f}s   |   {phase}   |   error {distance:.1f} cm",
                          fill="#b8e8dc", font=info_font)
                frames.append(np.asarray(picture))
                trace.append((current.block.copy(), current.data.site_xpos[current.tcp].copy(),
                              action.copy(), current.release_started, current.settle_frames))

            results.append({**asdict(scenario), **episode(env, policy, scenario, capture)})
            panels.append(frames)
            block, tcp, actions, released, settle = zip(*trace, strict=True)
            side = "negative_y" if scenario.goal_xy[1] < 0 else "positive_y"
            np.savez_compressed(output / f"{mode}_{side}.npz", block_xyz=block, tcp_xyz=tcp, actions=actions,
                                release_started=released, settle_frames=settle, goal_xy=scenario.goal_xy,
                                time=np.arange(len(trace)) / FPS)

    writer = imageio_ffmpeg.write_frames(str(output / f"goal_switch_{mode}.mp4"), (960, 384), fps=FPS,
                                        codec="libx264", output_params=["-movflags", "+faststart"])
    try:
        writer.send(None)
        for index in range(max(map(len, panels)) + FPS):
            writer.send(np.concatenate([panel[min(index, len(panel) - 1)] for panel in panels], axis=1))
    finally:
        writer.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(7621, 7622))
    parser.add_argument("--test-seed", type=int, default=8161)
    parser.add_argument("--count", type=int, default=48, help="Number of paired scenarios per region")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if (args.count < 2 or args.count % 2 or args.test_seed < 0 or args.test_seed in (*args.seeds, VALIDATION_SEED)
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("use an even count, distinct training seeds, and an independent test seed")

    torch.set_num_threads(1)
    policies, histories, configs = read_experiment(args.run, args.seeds)
    policies["scripted", "ik"] = scripted_command
    output = args.output or args.run / "benchmark"
    output.mkdir(parents=True, exist_ok=False)
    env = Placement(build_scene(table_goal=True))
    starts = {region: paired_starts(args.test_seed, args.count, region) for region in REGIONS}
    summary, trials = paired_trials(env, starts, policies)
    threshold_steps = {seed: {mode: next((row["step"] for row in histories[seed, mode]
                                         if row["validation_successes"] / row["validation_count"] >= 0.8), None)
                              for mode in MODES} for seed in args.seeds}
    demo_seed = args.seeds[0]
    demos = {mode: goal_switch(env, policies[demo_seed, mode], mode, output, video=not args.no_video) for mode in MODES}
    results = {"test_seed": args.test_seed, "count_per_region": args.count, "goal_radius_m": GOAL_RADIUS,
               "configs": configs, "first_validation_at_80_percent_steps": threshold_steps,
               "summary": summary, "trials": trials, "demo_seed": demo_seed, "goal_switch": demos}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    figures(output, args.seeds, histories, summary)


if __name__ == "__main__":
    main()
