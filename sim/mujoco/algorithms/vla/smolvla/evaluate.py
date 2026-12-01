"""让 SmolVLA 在 ACT 的留出开局上执行四条指令，保存接触判定和配对录像。"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from sim.mujoco.tasks.pick_place.instruction import COMMANDS, COMMAND_HIGH, COMMAND_LOW, HORIZON, InstructionPickPlace, encode_instruction

from ..collect import DEFAULT_RUN
from ..evaluate import load_models, rollout as act_rollout, summarize
from .data import DEFAULT_OUTPUT, PROMPTS, load_manifest, load_split
from .grounded_xy import load_grounder, reference_xy
from .policy import BASE_REVISION, VLM_REVISION, autocast, load_policy, make_batch
from .visuals import plot_results, save_replay


@torch.no_grad()
def evaluate_layout(policy, prompts, stats, environments, image, layout, replan, seed, device, progress_only, xy=None):
    for env in environments:
        env.start(layout)
    policy.reset()
    generator = torch.Generator(device=device).manual_seed(seed)
    commands = torch.arange(len(COMMANDS), device=device)
    images = torch.as_tensor(image, device=device).expand(len(COMMANDS), -1, -1, -1)
    first_chunk = None
    executed = [[] for _ in COMMANDS]
    for start in range(0, HORIZON, replan):
        states = torch.as_tensor(np.stack([env.observation() for env in environments]), device=device)
        batch = make_batch(images, states, commands, prompts, stats, progress_only)
        # 同一个复位和规划时刻下共用一份噪声，四条指令的差异来自文字和后续状态。
        noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=generator, device=device)
        with autocast(device):
            normalized = policy.predict_action_chunk(batch, noise=noise.repeat(len(COMMANDS), 1, 1))
        actions = normalized.float() * stats["action_scale"] + stats["action_mean"]
        if xy is not None:
            steps = (start + torch.arange(policy.config.chunk_size, device=device)).clamp_max(HORIZON - 1)
            actions[..., :2] += xy[:, steps]
        actions = actions.cpu().numpy()
        if not np.isfinite(actions).all():
            raise RuntimeError("SmolVLA produced non-finite actions")
        if first_chunk is None:
            first_chunk = actions.tolist()
        for index, env in enumerate(environments):
            for action in actions[index, :min(replan, HORIZON - start)]:
                env.act(action)
                executed[index].append(action.tolist())
    rows = []
    for command, env in enumerate(environments):
        text = COMMANDS[command]
        color, side = encode_instruction(text)
        actions = np.asarray(executed[command])
        clipped = ((actions < COMMAND_LOW) | (actions > COMMAND_HIGH)).any(axis=1)
        rows.append({"command": command, "instruction": text, "prompt": PROMPTS[command], "color": color, "zone": side,
                     "first_chunk": first_chunk[command], "actions": executed[command], "clipped_steps": int(clipped.sum()),
                     **env.outcome(color, side)})
    return rows


def baseline(run, split, digest, indices):
    directory = "benchmark" if split == "test" else "benchmark-validation"
    result = json.loads((run / directory / "results.json").read_text())
    provenance = result["models"]["language"]
    checksum = hashlib.sha256((run / "language/best.pt").read_bytes()).hexdigest()
    if provenance["config"]["manifest_sha256"] != digest or provenance["sha256"] != checksum:
        raise ValueError("Saved ACT benchmark does not match the dataset and checkpoint")
    rows = [row for row in result["rows"]["language"] if row["layout"] in indices]
    expected = {(index, command) for index in indices for command in range(len(COMMANDS))}
    if len(rows) != len(expected) or {(row["layout"], row["command"]) for row in rows} != expected:
        raise ValueError("Saved ACT benchmark lacks one or more requested layout-command pairs")
    return rows, {**provenance, "replan": result["replan"]}


def smolvla_baseline(path, split, digest, indices, seed, replan):
    raw = path.read_bytes()
    result = json.loads(raw)
    settings = result["smolvla"]
    expected = (split, digest, seed, replan, BASE_REVISION, VLM_REVISION)
    actual = (result["split"], result["manifest_sha256"], result["seed"], settings["replan"],
              settings["base_revision"], settings["vlm_revision"])
    if actual != expected or settings.get("grounding_sha256"):
        raise ValueError(f"Expected a plain SmolVLA benchmark with the same split, seed and replan interval: {path}")
    rows = [row for row in result["rows"]["SmolVLA"] if row["layout"] in indices]
    pairs = {(index, command) for index in indices for command in range(len(COMMANDS))}
    if len(rows) != len(pairs) or {(row["layout"], row["command"]) for row in rows} != pairs:
        raise ValueError(f"Missing paired SmolVLA trials: {path}")
    return rows, {**settings, "report_sha256": hashlib.sha256(raw).hexdigest()}


def replay_actions(env, layout, rows, command, capture):
    row = rows[command]
    env.start(layout)
    capture(env)
    for action in row["actions"]:
        env.act(action)
        capture(env)
    return env.outcome(row["color"], row["zone"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act-run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OUTPUT / "fit/best.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "benchmark")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--count", type=int)
    parser.add_argument("--replan", type=int, default=4)
    parser.add_argument("--seed", type=int, default=83471)
    parser.add_argument("--compare", type=Path, help="加入同一批场景的原版 SmolVLA results.json")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.count is not None and args.count < 1:
        parser.error("需要新的输出路径和正数布局数")

    torch.set_num_threads(1)
    device = torch.device(args.device)
    source = args.act_run / "dataset"
    manifest, digest = load_manifest(source)
    layouts, data = load_split(source, manifest, args.split)
    indices = tuple(range(len(layouts)))[:args.count]
    act_rows, act_settings = baseline(args.act_run, args.split, digest, indices)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if (settings["manifest_sha256"], settings["base_revision"], settings["vlm_revision"]) != (digest, BASE_REVISION, VLM_REVISION):
        raise ValueError("SmolVLA checkpoint does not match the dataset or pinned model revisions")
    if not 1 <= args.replan <= settings["chunk"]:
        parser.error("重规划间隔须落在动作块内")

    grounding_sha256 = settings.get("grounding_sha256")
    if args.compare and grounding_sha256 is None:
        parser.error("--compare 需要以 XY 残差训练的主权重")
    rows = {"ACT": act_rows}
    comparison = None
    if args.compare:
        rows["SmolVLA"], comparison = smolvla_baseline(args.compare, args.split, digest, indices, args.seed, args.replan)
    xy = None
    if grounding_sha256:
        grounder, checksum = load_grounder(source, device)
        if checksum != grounding_sha256:
            raise ValueError("The XY reference checkpoint differs from the training reference")
        xy = reference_xy(grounder, torch.as_tensor(data["images"], device=device))

    policy, prompts = load_policy(device, settings["chunk"], settings["image_size"], settings["flow_steps"])
    trained_names = {name for name, value in policy.named_parameters() if value.requires_grad}
    if trained_names != set(checkpoint["weights"]):
        raise ValueError("Unexpected parameter names in the SmolVLA checkpoint")
    policy.load_state_dict(checkpoint["weights"], strict=False)
    stats = {name: value.to(device) for name, value in checkpoint["stats"].items()}
    environments = [InstructionPickPlace() for _ in COMMANDS]
    start = perf_counter()
    smol_rows = []
    label = "SmolVLA + XY" if xy is not None else "SmolVLA"
    for index in indices:
        records = evaluate_layout(policy, prompts, stats, environments, data["images"][index], layouts[index],
                                  args.replan, args.seed + index, device, settings.get("progress_only", False),
                                  None if xy is None else xy[index])
        smol_rows.extend({"layout": index, **row} for row in records)
        print(f"layout {index + 1}/{len(indices)}: {sum(row['success'] for row in records)}/4", flush=True)
    rows[label] = smol_rows
    summary = {model: summarize(trials) for model, trials in rows.items()}
    print({name: (result["success"], result["trials"], result["all_four_correct"]) for name, result in summary.items()}, flush=True)

    def replay_score(index):
        successes = sum(row["success"] for row in smol_rows if row["layout"] == index)
        prior_successes = sum(row["success"] for row in rows["SmolVLA"] if row["layout"] == index) if comparison else 0
        return successes, -prior_successes

    example = max(indices, key=replay_score)
    report = {"split": args.split, "summary": summary, "rows": rows, "seed": args.seed,
              "manifest_sha256": digest, "replay_layout": None if args.no_video else example,
              "act": act_settings, "smolvla": {**settings, "replan": args.replan, "checkpoint_update": checkpoint["metrics"]["step"]},
              "smolvla_rollout_seconds": perf_counter() - start}
    if comparison:
        report["smolvla_baseline"] = comparison
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        output = Path(stage) / "report"
        output.mkdir()
        (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_results(output / "benchmark.png", summary, args.split)
        if not args.no_video:
            act_models, _ = load_models(args.act_run, (source / "manifest.json").read_bytes(), ("language",), torch.device("cpu"))
            env = environments[0]
            layout = layouts[example]

            def run_act(command, capture):
                return act_rollout(env, act_models["language"], data["images"][example], layout, COMMANDS[command],
                                   act_settings["replan"], torch.device("cpu"), capture)

            replays = []
            for name, entries in rows.items():
                examples = {row["command"]: row for row in entries if row["layout"] == example}
                run = run_act if name == "ACT" else partial(replay_actions, env, layout, examples)
                replays.append((name, run, examples))
            save_replay(output, env, replays)
        output.rename(args.output)


if __name__ == "__main__":
    main()
