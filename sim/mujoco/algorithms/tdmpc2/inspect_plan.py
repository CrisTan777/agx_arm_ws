"""从原版 MPPI 的放置触发帧分支重放候选，核对评分与实测落点。"""

import argparse
from copy import copy
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim.mujoco.algorithms.sac.evaluate import scripted_command
from sim.mujoco.algorithms.sac.train import episode, paired_starts
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, GOAL_RADIUS, RELEASE_THRESHOLD, Placement

from .diagnostics import DEFAULT_RUN
from .evaluate import load_run
from .optimize import actor_action


def fork_placement(source):
    """共享当前模型参数，复制物理状态、IK 暂存区和 Python 控制状态。"""
    branch = copy(source)
    for key, value in vars(source).items():
        if isinstance(value, np.ndarray):
            setattr(branch, key, value.copy())
    branch.data = mujoco.MjData(source.model)
    branch.ik_data = mujoco.MjData(source.model)
    mujoco.mj_copyData(branch.data, source.model, source.data)
    mujoco.mj_copyData(branch.ik_data, source.model, source.ik_data)
    return branch


def rollout(source, sequence=None, *, proposal=None, horizon=0):
    """执行固定候选或生成五步反馈候选，随后统一交给脚本基线。"""
    branch = fork_placement(source)
    actions = []
    release_step = None
    while not branch.finished:
        offset = branch.frame - source.frame
        obs = torch.from_numpy(branch.observation())
        if branch.release_started:
            action = obs.new_zeros(ACTION_SIZE)
        elif sequence is not None and offset < len(sequence):
            action = sequence[offset]
        else:
            policy = proposal if proposal is not None and offset < horizon else scripted_command
            action = policy(obs)
        actions.append(action)
        began = not branch.release_started
        branch.act(action.numpy())
        if began and branch.release_started:
            release_step = branch.frame
    result = {"success": branch.success, "settled": branch.settled, "release_step": release_step,
              "error_m": float(np.linalg.norm(branch.block[:2] - branch.goal_xy))}
    if proposal is not None:
        result["sequence"] = torch.stack((actions + [torch.zeros(ACTION_SIZE)] * horizon)[:horizon])
    return result


def score_branches(env, planner, obs, proposals, chosen, actor):
    latent = planner.model.encode(obs)
    rows = []
    for iteration, (sequences, stored_scores) in enumerate(proposals):
        rewards, terminal = planner.score_terms(latent, sequences)
        torch.testing.assert_close(rewards + terminal, stored_scores)
        selected = (sequences == chosen).all(dim=-1).all(dim=-1)
        for index, sequence in enumerate(sequences):
            rows.append({"kind": "sample", "iteration": iteration, "candidate": index,
                         "selected": iteration == len(proposals) - 1 and bool(selected[index]),
                         "release_now": bool(sequence[0, -1] > RELEASE_THRESHOLD),
                         "reward_score": float(rewards[index]), "terminal_score": float(terminal[index]),
                         "sequence": sequence.tolist(), **rollout(env, sequence)})
    for label, policy in (("actor", actor), ("goal_feedback", scripted_command)):
        alternative = rollout(env, proposal=policy, horizon=planner.horizon)
        sequence = alternative.pop("sequence")
        reward, terminal = planner.score_terms(latent, sequence.unsqueeze(0))
        rows.append({"kind": label, "iteration": None, "candidate": None, "selected": False,
                     "release_now": bool(sequence[0, -1] > RELEASE_THRESHOLD), "reward_score": float(reward[0]),
                     "terminal_score": float(terminal[0]), "sequence": sequence.tolist(), **alternative})
    return rows


@torch.inference_mode()
def find_cases(env, planner, starts, count):
    """按测试编号选取 Actor 能完成、原版规划提前放置失败的正 Y 回合。"""
    actor = partial(actor_action, planner.model)
    examples = []
    for index, start in enumerate(starts):
        if start.goal_xy[1] <= 0 or not episode(env, actor, start)["success"]:
            continue
        env.start(start)
        while not env.finished and not env.release_started:
            proposals = []
            obs = torch.from_numpy(env.observation())
            action = planner(obs, inspect=lambda _, samples, scores: proposals.append((samples, scores)))
            if action[-1] > RELEASE_THRESHOLD and np.linalg.norm(env.block[:2] - env.goal_xy) > GOAL_RADIUS:
                fork = fork_placement(env)
                fork.act(action.numpy())
                rows = score_branches(env, planner, obs, proposals, planner.previous.clone(), actor)
                block_xy, decision_step = env.block[:2].tolist(), env.frame
                env.act(action.numpy())
                np.testing.assert_array_equal(env.data.qpos, fork.data.qpos)
                zero = np.zeros(ACTION_SIZE, dtype=np.float32)
                while not env.finished:
                    env.act(zero)
                if not env.success:
                    for row in rows:
                        if row["selected"]:
                            assert row["success"] == env.success
                            np.testing.assert_allclose(row["error_m"], np.linalg.norm(env.block[:2] - env.goal_xy))
                    examples.append({"trial": index, "decision_step": decision_step, "block_xy": block_xy,
                                     **asdict(start), "candidates": rows})
                break
            env.act(action.numpy())
        planner.latency_ms.clear()
        if len(examples) == count:
            break
    return examples


def plot_scores(path, case):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = case["candidates"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharex=True)
    figure.suptitle(f"PiPER X  ·  candidate replay on held-out trial {case['trial']}", fontsize=16, fontweight="bold")
    for axis, term, title in zip(axes, ("reward_score", "terminal_score"),
                                 ("Predicted reward over five steps", "Discounted terminal Q"), strict=True):
        for release, label, color in ((False, "Keep carrying", "#147063"), (True, "Start release", "#ad5632")):
            subset = [row for row in rows if row["kind"] == "sample" and row["release_now"] == release]
            axis.scatter([row["error_m"] * 100 for row in subset], [row[term] for row in subset],
                         s=21, alpha=0.43, label=label, color=color)
        selected = next(row for row in rows if row["selected"])
        axis.scatter(selected["error_m"] * 100, selected[term], marker="*", s=145, color="#1c2230", label="Selected")
        axis.axvline(GOAL_RADIUS * 100, color="#6c7685", linestyle=":", label="Goal radius")
        axis.set(title=title, xlabel="Final block error in MuJoCo (cm)", ylabel="Score contribution")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=9312)
    parser.add_argument("--test-seed", type=int, default=9261)
    parser.add_argument("--cases", type=int, default=4)
    args = parser.parse_args()
    if min(args.seed, args.test_seed) < 0 or args.cases < 1:
        parser.error("use nonnegative seeds and a positive case count")
    torch.set_num_threads(1)
    planners, _, _ = load_run(args.run, (args.seed,), args.test_seed)
    env = Placement(build_scene(table_goal=True))
    examples = find_cases(env, planners[args.seed], paired_starts(args.test_seed, 48, "held_out"), args.cases)
    if not examples:
        raise ValueError("No matching Actor success and early-release failure in these scenarios")
    output = args.output or args.run / "candidate-inspection"
    output.mkdir(parents=True, exist_ok=False)
    figure_case = next((case for case in examples if any(row["success"] and row["kind"] == "sample"
                                                         for row in case["candidates"])), examples[0])
    result = {"seed": args.seed, "test_seed": args.test_seed, "requested_cases": args.cases,
              "figure_trial": figure_case["trial"], "cases": examples}
    (output / "candidates.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    plot_scores(output / "candidate_scores.png", figure_case)
    for example in examples:
        samples = [row for row in example["candidates"] if row["kind"] == "sample"]
        selected = next(row for row in samples if row["selected"])
        print(f"trial={example['trial']} decision={example['decision_step']} "
              f"replay_success={sum(row['success'] for row in samples)}/{len(samples)} "
              f"selected_error={selected['error_m'] * 100:.1f} cm", flush=True)


if __name__ == "__main__":
    main()
