"""固定已有权重，用新目标比较原版、Actor 与放置约束的消融实验。"""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from sim.mujoco.algorithms.sac.evaluate import goal_switch
from sim.mujoco.algorithms.sac.train import episode, paired_starts
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, GOAL_RADIUS, RELEASE_PHASE_INDEX, Placement

from .diagnostics import DEFAULT_RUN, StatePredictor
from .evaluate import DEFAULT_SEEDS, REGIONS, load_run
from .model import action_for_phase
from .placement_planner import RELEASE_RADIUS, VALUE_WEIGHT, PlacementPlanner


LABELS = {"actor": "Actor", "original": "Original MPPI", "gate": "Release rule",
          "distance": "Rule + distance", "combined": "Rule + distance + value"}
COLORS = dict(zip(LABELS, ("#777d87", "#ad5831", "#6c689f", "#167660", "#235596"), strict=True))


def actor_action(model, obs):
    """直接执行 squashed Gaussian 的确定性动作，跳过 MPPI。"""
    noise = obs.new_zeros(ACTION_SIZE)
    action, _ = model.policy(model.encode(obs), noise)
    return action_for_phase(action, obs[RELEASE_PHASE_INDEX] >= 0.5)[0]


def make_policies(planner, predictor):
    settings = dict(horizon=planner.horizon, samples=planner.samples, iterations=planner.iterations, seed=planner.seed)
    return {"actor": partial(actor_action, planner.model), "original": planner,
            "gate": PlacementPlanner(planner.model, **settings),
            "distance": PlacementPlanner(planner.model, predictor=predictor, value_weight=0, **settings),
            "combined": PlacementPlanner(planner.model, predictor=predictor, **settings)}


def trial(env, policy, start):
    """在原有回合评估上记录逐帧落点、放置触发和规划耗时。"""
    trace = []

    def capture(current, action):
        trace.append({"step": current.frame, "block_xy": current.block[:2].tolist(),
                      "release_started": current.release_started, "action": action.tolist()})

    timings = getattr(policy, "latency_ms", [])
    timings.clear()
    result = episode(env, policy, start, capture)
    released = next((frame for frame in trace if frame["release_started"]), None)
    release_distance = float(np.linalg.norm(np.subtract(released["block_xy"], start.goal_xy))) if released else None
    return {**asdict(start), **result, "release_step": released["step"] if released else None,
            "release_distance_m": release_distance,
            "trace": trace, "planning_ms": timings.copy()}


def summarize(rows):
    timings = [value for row in rows for value in row["planning_ms"]]
    return {"count": len(rows), "success": sum(row["success"] for row in rows),
            "settled": sum(row["settled"] for row in rows), "warnings": sum(any(row["warnings"]) for row in rows),
            "no_release": sum(row["release_step"] is None for row in rows),
            "outside_on_release": sum(row["release_distance_m"] is not None and row["release_distance_m"] > GOAL_RADIUS
                                      for row in rows),
            "median_error_mm": float(np.median([row["distance_m"] for row in rows]) * 1000),
            "planning_calls": len(timings), "planning_p95_ms": float(np.percentile(timings, 95)) if timings else None,
            "over_50_ms": sum(value > 50 for value in timings)}


def compare(env, policies, test_seed, count):
    groups, rows = {}, []
    for region in REGIONS:
        starts = paired_starts(test_seed, count, region)
        groups[region] = {}
        for mode in LABELS:
            per_seed = {}
            for seed, modes in policies.items():
                paired = [{"region": region, "mode": mode, "seed": seed, "trial": index, **trial(env, modes[mode], start)}
                          for index, start in enumerate(starts)]
                per_seed[seed] = summarize(paired)
                rows.extend(paired)
            total = summarize([row for row in rows if row["region"] == region and row["mode"] == mode])
            groups[region][mode] = {"total": total, "per_seed": per_seed}
            print(f"{region:8} {mode:8} {total['success']:3}/{total['count']}  "
                  f"median error={total['median_error_mm']:.1f} mm", flush=True)
    return groups, rows


def example_pair(rows, seed):
    pairs = {(row["trial"], row["mode"]): row for row in rows if row["seed"] == seed and row["region"] == "held_out"}
    for (index, mode), original in pairs.items():
        if mode != "original" or original["goal_xy"][1] <= 0:
            continue
        combined = pairs[index, "combined"]
        if not original["success"] and combined["success"]:
            return original, combined
    return None


def plot_comparison(path, groups, example):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.3), layout="constrained")
    bars, trajectory = axes
    for index, (mode, label) in enumerate(LABELS.items()):
        positions = np.arange(len(REGIONS)) + (index - 2) * 0.15
        groups_in_order = [groups[region][mode] for region in REGIONS]
        rates = [group["total"]["success"] / group["total"]["count"] for group in groups_in_order]
        bars.bar(positions, rates, width=0.135, color=COLORS[mode], label=label)
        for position, group in zip(positions, groups_in_order, strict=True):
            metrics = group["per_seed"].values()
            jitter = np.linspace(-0.024, 0.024, len(metrics)) if len(metrics) > 1 else [0]
            bars.scatter(position + jitter, [row["success"] / row["count"] for row in metrics],
                         s=15, color="#222a35", zorder=3)
    bars.set(title="Success on paired targets", ylim=(0, 1.1), ylabel="Placement success")
    bars.set_xticks(range(len(REGIONS)), list(REGIONS.values()))
    bars.yaxis.set_major_formatter(PercentFormatter(1))
    bars.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, ncols=2, fontsize=8)

    if example:
        goal = np.asarray(example[0]["goal_xy"]) * 100
        trajectory.add_patch(Circle(goal, GOAL_RADIUS * 100, color="#9ac9a9", alpha=0.3))
        trajectory.scatter(*goal, marker="+", color="#266244", zorder=4)
        for row in example:
            block = np.asarray([frame["block_xy"] for frame in row["trace"]]) * 100
            color = COLORS[row["mode"]]
            label = LABELS[row["mode"]] + f" ({row['distance_m'] * 100:.1f} cm final error)"
            trajectory.plot(*block.T, color=color, marker=".", markersize=3, label=label)
            if row["release_step"] is not None:
                trajectory.scatter(*block[row["release_step"]], marker="D", color=color, zorder=4)
            trajectory.scatter(*block[-1], marker="x", color=color, zorder=5)
        trajectory.set(title=f"Seed {example[0]['seed']} · same held-out target", xlabel="Block X (cm)", ylabel="Block Y (cm)")
        trajectory.set_aspect("equal", adjustable="datalim")
        trajectory.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, fontsize=8,
                          title="Diamond: release trigger   ×: endpoint", title_fontsize=8)
    else:
        trajectory.set_axis_off()
    for axis in axes:
        axis.grid(alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--test-seed", type=int, default=9281)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or args.count < 2 or args.count % 2 or args.test_seed < 0:
        parser.error("use distinct nonnegative seeds and a positive even trial count")

    torch.set_num_threads(1)
    planners, configs, _ = load_run(args.run, args.seeds, args.test_seed)
    diagnostics = args.run / "diagnostics"
    source = json.loads((diagnostics / "prediction.json").read_text(encoding="utf-8"))
    config = configs[args.seeds[0]]
    if source["sha256"] != config["sha256"]:
        raise ValueError("The coordinate and latent models must use the same source dataset")
    predictor = StatePredictor(config["observation_size"]).eval()
    predictor.load_state_dict(torch.load(diagnostics / "dynamics.pt", weights_only=True, map_location="cpu"))
    policies = {seed: make_policies(planner, predictor) for seed, planner in planners.items()}
    destination = args.output or args.run / "optimization"
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    env = Placement(build_scene(table_goal=True))
    groups, rows = compare(env, policies, args.test_seed, args.count)
    demo_seed = 9312 if 9312 in policies else args.seeds[0]
    example = example_pair(rows, demo_seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as staging:
        output = Path(staging)
        plot_comparison(output / "optimization.png", groups, example)
        demos = goal_switch(env, policies[demo_seed]["combined"], "tdmpc2_optimized", output,
                            video=not args.no_video, label="TD-MPC2 + distance")
        result = {"test_seed": args.test_seed, "configs": configs, "release_radius_m": RELEASE_RADIUS,
                  "value_weight": VALUE_WEIGHT, "summary": groups, "trials": rows,
                  "trajectory_example": [example[0][key] for key in ("seed", "region", "trial")] if example else None,
                  "demo_seed": demo_seed, "goal_switch": demos}
        (output / "results.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
        output.rename(destination)


if __name__ == "__main__":
    main()
