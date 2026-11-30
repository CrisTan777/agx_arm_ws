"""比较新交互效率与最终放置成功率，并生成曲线和回放。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from sim.mujoco.algorithms.sac.evaluate import goal_switch
from sim.mujoco.algorithms.sac.policy import Actor
from sim.mujoco.algorithms.sac.train import episode, paired_starts
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import Placement

from .train import DEFAULT_RUN, DEFAULT_SEEDS, MODES


LABELS = {"online": "Online only", "rlpd": "RLPD (50% prior)"}
COLORS = {"online": "#9a4f29", "rlpd": "#116b58"}
REGIONS = {"train": "In-range targets", "held_out": "Held-out targets"}
SUCCESS_THRESHOLD = 0.8


def load_run(path, seeds, test_seed):
    policies, histories, configs = {}, {}, {}
    for seed in seeds:
        configs[seed] = {}
        for mode in MODES:
            folder = path / f"seed-{seed}" / mode
            checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
            config = checkpoint["config"]
            if (config["seed"], config["mode"], checkpoint["step"]) != (seed, mode, config["steps"]):
                raise ValueError(f"Unexpected checkpoint in {folder}")
            provenance = config["prior"]
            if (bool(provenance) != (mode == "rlpd") or test_seed == config["validation_seed"]
                    or (provenance and test_seed == provenance["seed"])):
                raise ValueError(f"Invalid provenance or test seed for {folder}")
            actor = Actor(config["observation_size"]).eval()
            actor.load_state_dict(checkpoint["actor"])
            policies[seed, mode] = actor.command
            with (folder / "train.jsonl").open(encoding="utf-8") as stream:
                history = [json.loads(line) for line in stream]
            expected_steps = sorted({*range(0, config["steps"], config["evaluate_every"]), config["steps"]})
            if [row["step"] for row in history] != expected_steps:
                raise ValueError(f"Missing or misaligned training checkpoints in {folder}")
            for row in history:
                expected_updates = max(row["step"] - config["warmup"], 0)
                expected_rows = expected_updates * config["utd"] * config["batch"]
                if (row["sampled_rows"], row["prior_rows"], row["actor_updates"]) != (
                        expected_rows, expected_rows // 2 if provenance else 0, expected_updates):
                    raise ValueError(f"Unexpected sampling counts in {folder}")
            histories[seed, mode] = history
            configs[seed][mode] = config
    settings = {json.dumps({key: value for key, value in config.items()
                            if key not in {"mode", "seed", "prior", "prior_fraction"}}, sort_keys=True)
                for group in configs.values() for config in group.values()}
    datasets = {group["rlpd"]["prior"]["sha256"] for group in configs.values()}
    if len(settings) != 1 or len(datasets) != 1:
        raise ValueError("All runs must share training settings and one prior dataset")
    return policies, histories, configs


def test_policies(env, policies, test_seed, count):
    trials = []
    summary = {}
    for region in REGIONS:
        starts = paired_starts(test_seed, count, region)
        summary[region] = {mode: {} for mode in MODES}
        for (seed, mode), policy in policies.items():
            rows = [{"region": region, "mode": mode, "seed": seed, "trial": index, **asdict(start),
                     **episode(env, policy, start)} for index, start in enumerate(starts)]
            trials.extend(rows)
            metrics = {"trials": len(rows), "success": sum(row["success"] for row in rows),
                       "settled": sum(row["settled"] for row in rows), "warnings": sum(any(row["warnings"]) for row in rows),
                       "mean_distance_cm": float(np.mean([row["distance_m"] for row in rows]) * 100)}
            summary[region][mode][seed] = metrics
            print(f"{region} seed={seed} {mode}: {metrics['success']}/{count}", flush=True)
    return summary, trials


def plot_results(output, seeds, histories, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (learning, test) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained",
                                           gridspec_kw={"width_ratios": (1.45, 1)})
    figure.suptitle("PiPER X | Online learning with prior trajectories", fontsize=16, fontweight="bold")
    for index, mode in enumerate(MODES):
        runs = [histories[seed, mode] for seed in seeds]
        steps = [row["step"] for row in runs[0]]
        rates = np.asarray([[row["validation_successes"] / row["validation_count"] for row in run] for run in runs])
        learning.fill_between(steps, rates.min(axis=0), rates.max(axis=0), alpha=0.18, color=COLORS[mode])
        learning.plot(steps, rates.mean(axis=0), color=COLORS[mode], label=LABELS[mode], marker=".")

        positions = np.arange(len(REGIONS)) + (index - 0.5) * 0.34
        groups = [[row["success"] / row["trials"] for row in summary[region][mode].values()] for region in REGIONS]
        means = [np.mean(group) for group in groups]
        test.bar(positions, means, width=0.30, color=COLORS[mode], label=LABELS[mode])
        for position, group, mean in zip(positions, groups, means, strict=True):
            offsets = np.linspace(-0.045, 0.045, len(group)) if len(group) > 1 else np.zeros(1)
            test.scatter(position + offsets, group, color="#172c40", s=15, zorder=3)
            test.text(position, max(max(group), mean) + 0.032, f"{mean:.1%}", ha="center", fontsize=9)
    learning.axhline(SUCCESS_THRESHOLD, color="#647487", linewidth=1, linestyle=":")
    learning.set(title="Validation during training", xlabel="New MuJoCo decisions", ylabel="Placement success")
    learning.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)
    test.set(title="Final paired tests", ylabel="Placement success")
    test.set_xticks(range(len(REGIONS)), list(REGIONS.values()))
    for axis in (learning, test):
        axis.set_ylim(0, 1.12)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", color="#dfe5eb")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    figure.savefig(output / "sample_efficiency.png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--test-seed", type=int, default=9261)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 2 or args.count % 2 or args.test_seed < 0 or args.test_seed in args.seeds:
        parser.error("use an even trial count and an independent nonnegative test seed")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct nonnegative training seeds")

    torch.set_num_threads(1)
    policies, histories, configs = load_run(args.run, args.seeds, args.test_seed)
    output = args.output or args.run / "benchmark"
    output.mkdir(parents=True, exist_ok=False)
    env = Placement(build_scene(table_goal=True))
    summary, trials = test_policies(env, policies, args.test_seed, args.count)
    threshold_steps = {seed: {mode: next((row["step"] for row in histories[seed, mode]
                                          if row["validation_successes"] / row["validation_count"] >= SUCCESS_THRESHOLD), None)
                              for mode in MODES} for seed in args.seeds}
    demo_seed = args.seeds[0]
    demos = {mode: goal_switch(env, policies[demo_seed, mode], mode, output, video=not args.no_video, label=LABELS[mode])
             for mode in MODES}
    results = {"test_seed": args.test_seed, "count_per_condition": args.count, "configs": configs,
               "validation_threshold": SUCCESS_THRESHOLD, "first_validation_threshold_step": threshold_steps,
               "summary": summary, "trials": trials, "demo_seed": demo_seed, "goal_switch": demos}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(output, args.seeds, histories, summary)


if __name__ == "__main__":
    main()
