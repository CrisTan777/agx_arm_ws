"""让 IK、PPO 与残差 PPO 在相同的抓举试次上闭环执行。"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import FPS, IMAGE_SIZE
from sim.mujoco.tasks.pick_place.lift import CONDITIONS, HOLD_STEPS, MODES, Lift, LiftStart, sample_start
from sim.mujoco.tasks.pick_place.rollout import VIDEO_HEIGHT, VIDEO_WIDTH, video_frame

from .policy import ActorCritic
from .train import DEFAULT_RUN


@torch.inference_mode()
def episode(env, scenario, mode, policy, video=None):
    env.start(scenario)
    total_reward = 0.0
    trace = []
    with ExitStack() as stack:
        if video:
            import imageio_ffmpeg

            overview = stack.enter_context(mujoco.Renderer(env.model, height=326, width=512))
            wrist = stack.enter_context(mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]))
            writer = imageio_ffmpeg.write_frames(str(video), (VIDEO_WIDTH, VIDEO_HEIGHT), fps=FPS,
                                                codec="libx264", macro_block_size=1,
                                                output_params=["-movflags", "+faststart"])
            stack.callback(writer.close)
            writer.send(None)
        while not env.finished:
            if mode == "ik":
                action = np.zeros(4, dtype=np.float32)
            else:
                action = policy.command(torch.from_numpy(env.observation(mode))).numpy()
            reward, _ = env.act(action, mode)
            total_reward += reward
            if video:
                phase = f"HOLD {env.held_frames}/{HOLD_STEPS}" if env.held_frames else "GRASP AND LIFT"
                if env.finished:
                    if env.success:
                        phase = "SUCCESS"
                    elif env.dropped:
                        phase = "DROPPED"
                    elif env.data.warning.number.any():
                        phase = "SIM WARNING"
                    else:
                        phase = "TIME LIMIT"
                writer.send(video_frame(env, overview, wrist, mode, env.frame, phase))
                trace.append((env.block.copy(), env.data.site_xpos[env.tcp].copy(), env.request.copy(),
                              action, reward, env.held_frames))
    if video:
        block, tcp, request, action, reward, hold = zip(*trace, strict=True)
        np.savez_compressed(video.with_suffix(".npz"), block_xyz=block, tcp_xyz=tcp, cartesian_request=request,
                            policy_action=action, reward=reward, hold_frames=hold, time=np.arange(1, len(trace) + 1) / FPS)
    return {**env.outcome(), "episode_return": total_reward}


def replays(env, policies, trials, output):
    matched = {}
    for row in trials:
        if row["condition"] == "stress":
            matched.setdefault(row["index"], {})[row["mode"]] = row
    candidate = next((group for group in matched.values() if group["residual"]["success"]
                      and not group["ik"]["success"] and group["ppo"]["success"]), None)
    if candidate is None:
        candidate = next((group for group in matched.values() if group["residual"]["success"]
                          and not group["ik"]["success"]), next(iter(matched.values())))
    examples = {}
    for mode, row in candidate.items():
        path = output / f"stress_{mode}.mp4"
        result = episode(env, LiftStart(**row["start"]), mode, policies[mode], path)
        if result != {key: row[key] for key in result}:
            raise RuntimeError(f"Replay changed the outcome: {path}")
        examples[path.name] = row
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7327)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    torch.set_num_threads(1)
    env = Lift(build_scene())
    policies = {"ik": None}
    checkpoints = {}
    for mode in MODES:
        path = args.run / mode / "best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["mode"] != mode:
            raise ValueError(f"Unexpected controller in {path}")
        if saved["config"]["validation_seed"] == args.seed or saved["config"]["seed"] == args.seed:
            raise ValueError("Use a separate test seed")
        policy = ActorCritic(mode).eval()
        policy.load_state_dict(saved["state"])
        policies[mode] = policy
        config = saved["config"]
        checkpoints[mode] = {"update": saved["update"], "steps": saved["update"] * config["envs"] * config["rollout"],
                             "validation_seed": config["validation_seed"]}
    output = args.output or (args.run / "benchmark")
    output.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(args.seed)
    summary, trials = {}, []
    for condition in CONDITIONS:
        starts = [sample_start(rng, condition) for _ in range(args.count)]
        summary[condition] = {}
        for mode, policy in policies.items():
            current = [{"condition": condition, "mode": mode, "index": index, "start": asdict(start),
                        **episode(env, start, mode, policy)} for index, start in enumerate(starts)]
            row = {"trials": len(current)} | {key: sum(item[key] for item in current)
                                             for key in ("lifted", "success", "dropped")}
            row["warning_trials"] = sum(any(item["warnings"]) for item in current)
            summary[condition][mode] = row
            trials.extend(current)
            print(condition, mode, row, flush=True)
    examples = {} if args.no_video else replays(env, policies, trials, output)
    results = {"seed": args.seed, "checkpoints": checkpoints, "conditions": CONDITIONS, "summary": summary,
               "trials": trials, "videos": examples}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
