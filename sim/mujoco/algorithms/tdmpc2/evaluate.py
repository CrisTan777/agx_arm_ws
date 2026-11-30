"""在配对目标上评估规划器，保存成功率、每步耗时和左右目标回放。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from sim.mujoco.algorithms.sac.evaluate import goal_switch
from sim.mujoco.algorithms.rlpd.train import DEFAULT_RUN as RLPD_RUN, DEFAULT_SEEDS
from sim.mujoco.algorithms.sac.train import episode, paired_starts
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import Placement

from .diagnostics import DEFAULT_RUN
from .model import WorldModel
from .planner import Planner


REGIONS = {"train": "In-range targets", "held_out": "Held-out targets"}


def load_run(run, seeds, test_seed):
    planners, configs, histories = {}, {}, {}
    for seed in seeds:
        folder = run / f"seed-{seed}"
        saved = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
        config = saved["config"]
        if (config["seed"] != seed or config["steps"] != saved["step"]
                or test_seed in (config["dataset_seed"], config["validation_seed"], seed)):
            raise ValueError(f"Invalid checkpoint or split for {folder}")
        model = WorldModel(config["observation_size"]).eval()
        model.load_state_dict(saved["model"])
        planners[seed] = Planner(model, horizon=config["horizon"], samples=config["samples"],
                                 iterations=config["iterations"], seed=test_seed)
        configs[seed] = config
        histories[seed] = [json.loads(line) for line in (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    settings = {json.dumps({key: value for key, value in config.items() if key != "seed"}, sort_keys=True)
                for config in configs.values()}
    if len(settings) != 1:
        raise ValueError("Use checkpoints with the same dataset and training settings")
    return planners, configs, histories


def evaluate_region(env, starts, region, planners):
    rows, summary = [], {}
    for seed, planner in planners.items():
        current = []
        for index, start in enumerate(starts):
            planner.latency_ms.clear()
            result = episode(env, planner, start)
            current.append({"region": region, "seed": seed, "trial": index, **asdict(start), **result,
                            "planning_ms": planner.latency_ms.copy()})
        attempts = [value for row in current for value in row["planning_ms"]]
        summary[seed] = {"trials": len(current), "success": sum(row["success"] for row in current),
                         "settled": sum(row["settled"] for row in current),
                         "warnings": sum(any(row["warnings"]) for row in current),
                         "planning_calls": len(attempts), "median_ms": float(np.median(attempts)),
                         "p95_ms": float(np.percentile(attempts, 95)), "over_50_ms": sum(value > 50 for value in attempts)}
        rows.extend(current)
        metrics = summary[seed]
        print(f"{region} seed={seed} success={metrics['success']}/{len(starts)} "
              f"planning_median_ms={metrics['median_ms']:.2f}", flush=True)
    return summary, rows


def read_reference(path, test_seed, seeds, configs, rows):
    reference = json.loads(path.read_text(encoding="utf-8"))
    matched = {(item["region"], item["seed"], item["trial"]): (tuple(item["initial_xy"]), tuple(item["goal_xy"]))
               for item in reference["trials"] if item["mode"] == "rlpd"}
    for item in rows:
        key = item["region"], item["seed"], item["trial"]
        if matched.get(key) != (item["initial_xy"], item["goal_xy"]):
            raise ValueError(f"RLPD trial mismatch at {key}")
    for seed in seeds:
        prior = reference["configs"][str(seed)]["rlpd"]
        if prior["steps"] != configs[seed]["steps"] or prior["prior"]["sha256"] != configs[seed]["sha256"]:
            raise ValueError(f"RLPD data or budget mismatch at seed {seed}")
    if reference["test_seed"] != test_seed:
        raise ValueError("RLPD test seed mismatch")
    return {region: {seed: reference["summary"][region]["rlpd"][str(seed)] for seed in seeds} for region in REGIONS}


def plot_results(path, histories, summary, reference):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (learning, test) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    figure.suptitle("PiPER X | Latent model predictive control", fontsize=16, fontweight="bold")
    steps = [row["step"] for row in next(iter(histories.values()))]
    rates = np.asarray([[row["validation_successes"] / row["validation_count"] for row in rows]
                        for rows in histories.values()])
    learning.fill_between(steps, rates.min(axis=0), rates.max(axis=0), color="#187164", alpha=.18)
    learning.plot(steps, rates.mean(axis=0), "o-", color="#187164", markersize=4)
    learning.set(title="TD-MPC2 validation", xlabel="New MuJoCo decisions", ylabel="Placement success")
    series = [("TD-MPC2", summary, "#187164")]
    if reference:
        series.append(("RLPD", reference, "#975629"))
    for index, (label, group, color) in enumerate(series):
        positions = np.arange(len(REGIONS)) + (index - (len(series) - 1) / 2) * .34
        individual = [[row["success"] / row["trials"] for row in group[region].values()] for region in REGIONS]
        test.bar(positions, [np.mean(rates) for rates in individual], width=.31, label=label, color=color)
        for position, values in zip(positions, individual, strict=True):
            jitter = np.linspace(-.04, .04, len(values)) if len(values) > 1 else 0.
            test.scatter(position + jitter, values, color="#172c40", s=17, zorder=3)
    test.set(title="Final paired tests", ylabel="Placement success")
    test.set_xticks(range(len(REGIONS)), list(REGIONS.values()))
    test.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncols=2, frameon=False)
    for axis in (learning, test):
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_ylim(0, 1.10)
        axis.grid(axis="y", alpha=.24)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--test-seed", type=int, default=9261)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.count < 2 or args.count % 2 or args.test_seed < 0:
        parser.error("use distinct nonnegative seeds and a positive even trial count")
    torch.set_num_threads(1)
    planners, configs, histories = load_run(args.run, args.seeds, args.test_seed)
    default_reference = RLPD_RUN / "benchmark/results.json"
    reference_path = args.reference
    if (reference_path is None and args.count == 48 and args.test_seed == 9261
            and all(config["steps"] == 20000 for config in configs.values()) and default_reference.is_file()):
        reference_path = default_reference
    env = Placement(build_scene(table_goal=True))
    summary, rows = {}, []
    for region in REGIONS:
        summary[region], trials = evaluate_region(env, paired_starts(args.test_seed, args.count, region), region, planners)
        rows.extend(trials)
    reference = read_reference(reference_path, args.test_seed, args.seeds, configs, rows) if reference_path else None
    output = args.output or args.run / "benchmark"
    output.mkdir(parents=True, exist_ok=False)
    demo_seed = args.seeds[0]
    demos = goal_switch(env, planners[demo_seed], "tdmpc2", output, video=not args.no_video, label="TD-MPC2")
    latency = [value for row in rows for value in row["planning_ms"]]
    results = {"configs": configs, "test_seed": args.test_seed, "summary": summary, "trials": rows,
               "reference_rlpd": reference, "planning_summary": {"calls": len(latency), "median_ms": float(np.median(latency)),
                                                                  "p95_ms": float(np.percentile(latency, 95)),
                                                                  "over_50_ms": sum(value > 50 for value in latency)},
               "demo_seed": demo_seed, "goal_switch": demos}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(output / "planning_comparison.png", histories, summary, reference)


if __name__ == "__main__":
    main()
