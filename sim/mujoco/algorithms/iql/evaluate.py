"""配对评估离线策略并生成放置视频、统计图和逐回合数据。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from sim.mujoco.algorithms.sac.evaluate import goal_switch
from sim.mujoco.algorithms.sac.train import episode, paired_starts
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import Placement

from .collect import DEFAULT_RUN, STRATEGIES
from .policy import Actor
from .train import MODES, read_dataset


LABELS = {"bc": "Behavior cloning", "iql": "IQL"}
REGIONS = {"train": "In-range", "held_out": "Held-out", "recovery": "Forced detour"}
SOURCE_LABELS = ("Direct", "Recovery", "Early release", "Wrong goal")
COLORS = {"bc": "#a35321", "iql": "#137660"}
DETOUR_STEPS = 5


def load_policies(args, digest):
    policies, configs = {}, {}
    for seed in args.seeds:
        for mode in MODES:
            checkpoint = torch.load(args.run / f"seed-{seed}" / mode / "final.pt", map_location="cpu", weights_only=True)
            config = checkpoint["config"]
            if (config["mode"], config["seed"], config["sha256"]) != (mode, seed, digest):
                raise ValueError(f"Wrong checkpoint or dataset for seed {seed}, {mode}")
            actor = Actor(config["observation_size"]).eval()
            actor.load_state_dict(checkpoint["actor"])
            policies[seed, mode] = actor.command
            configs.setdefault(seed, {})[mode] = config
    settings = {json.dumps({key: value for key, value in config.items()
                            if key not in {"mode", "seed", "dataset", "run"}}, sort_keys=True)
                for group in configs.values() for config in group.values()}
    if len(settings) != 1:
        raise ValueError("All checkpoints must share training budget and data settings")
    return policies, configs


def forced_detour(policy, scenario):
    """测试时先往目标的反方向走五步，再交给已冻结的策略。"""
    detour = torch.tensor([0.0, -np.sign(scenario.goal_xy[1]), -1.0], dtype=torch.float32)
    remaining = DETOUR_STEPS

    def command(obs):
        nonlocal remaining
        if remaining:
            remaining -= 1
            return detour
        return policy(obs)

    return command


def paired_trials(env, policies, test_seed, count):
    starts = {region: paired_starts(test_seed, count, "held_out" if region == "held_out" else "train") for region in REGIONS}
    trials = []
    summary = {region: {mode: {} for mode in MODES} for region in REGIONS}
    for region, scenarios in starts.items():
        for (seed, mode), policy in policies.items():
            rows = []
            for index, scenario in enumerate(scenarios):
                command = forced_detour(policy, scenario) if region == "recovery" else policy
                rows.append({"region": region, "seed": seed, "mode": mode, "trial": index, **asdict(scenario),
                             **episode(env, command, scenario)})
            metrics = {"trials": count, "success": sum(row["success"] for row in rows),
                       "settled": sum(row["settled"] for row in rows),
                       "warnings": sum(any(row["warnings"]) for row in rows),
                       "mean_distance_cm": float(np.mean([row["distance_m"] for row in rows]) * 100)}
            summary[region][mode][seed] = metrics
            trials.extend(rows)
            print(f"{region} seed={seed} {mode}: {metrics['success']}/{count}", flush=True)
    return summary, trials


def plot_results(output, source_summary, test_summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (data, test) = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    figure.suptitle("PiPER X  |  Offline tabletop placement", fontsize=16, fontweight="bold")
    successes = np.array([source_summary[source]["success"] for source in STRATEGIES])
    totals = np.array([source_summary[source]["count"] for source in STRATEGIES])
    data.bar(SOURCE_LABELS, successes, color="#257c68", label="Successful")
    data.bar(SOURCE_LABELS, totals - successes, bottom=successes, color="#cbd4dc", label="Unsuccessful")
    data.set(title="Fixed training data", ylabel="Episodes")
    data.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2, frameon=False)
    for index, mode in enumerate(MODES):
        positions = np.arange(len(REGIONS)) + (index - 0.5) * 0.32
        rates = [[row["success"] / row["trials"] for row in test_summary[region][mode].values()] for region in REGIONS]
        means = np.asarray([np.mean(group) for group in rates])
        test.bar(positions, means, width=0.30, color=COLORS[mode], label=LABELS[mode])
        for position, group, mean in zip(positions, rates, means, strict=True):
            offsets = np.linspace(-0.035, 0.035, len(group)) if len(group) > 1 else (0.0,)
            test.scatter(position + np.asarray(offsets), group, color="#172c40", s=14, zorder=3)
            test.text(position, max(mean + 0.035, max(group) + 0.02), f"{mean:.0%}", ha="center", fontsize=9)
    test.set(title="Final paired tests", ylabel="Placement success", ylim=(0, 1.14))
    test.set_xticks(range(len(REGIONS)), list(REGIONS.values()))
    test.yaxis.set_major_formatter(PercentFormatter(1.0))
    test.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2, frameon=False)
    for axis in (data, test):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "offline_comparison.png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(9241, 9242))
    parser.add_argument("--test-seed", type=int, default=9261)
    parser.add_argument("--count", type=int, default=48, help="Paired trials per condition and model seed")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 2 or args.count % 2 or args.test_seed < 0 or args.test_seed in args.seeds:
        parser.error("use a positive even trial count and a separate nonnegative test seed")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct nonnegative training seeds")

    torch.set_num_threads(1)
    _, metadata, digest = read_dataset(args.dataset or args.run / "transitions.npz")
    if args.test_seed == metadata["seed"]:
        parser.error("test seed must differ from the dataset seed")
    policies, configs = load_policies(args, digest)
    output = args.output or args.run / "benchmark"
    output.mkdir(parents=True, exist_ok=False)
    env = Placement(build_scene(table_goal=True))
    source_summary = {}
    for strategy in STRATEGIES:
        rows = [row for row in metadata["episodes"] if row["strategy"] == strategy]
        source_summary[strategy] = {"count": len(rows), "success": sum(row["success"] for row in rows),
                                    "steps": sum(row["steps"] for row in rows),
                                    "warnings": sum(any(row["warnings"]) for row in rows)}
    test_summary, trials = paired_trials(env, policies, args.test_seed, args.count)
    demo_seed = args.seeds[0]
    demos = {mode: goal_switch(env, policies[demo_seed, mode], mode, output, video=not args.no_video, label=LABELS[mode])
             for mode in MODES}
    results = {"sha256": digest, "dataset_seed": metadata["seed"], "source_summary": source_summary, "configs": configs,
               "test_seed": args.test_seed, "trials_per_condition": args.count, "detour_steps": DETOUR_STEPS,
               "test_summary": test_summary, "trials": trials, "demo_seed": demo_seed, "goal_switch": demos}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(output, source_summary, test_summary)


if __name__ == "__main__":
    main()
