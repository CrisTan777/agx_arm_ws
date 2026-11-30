"""在相同方块位置、摩擦和成像条件下比较三种腕部抓举控制器。"""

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
from PIL import Image, ImageDraw

from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import FPS, frames_for
from sim.mujoco.tasks.pick_place.lift import HOLD_STEPS, OBS_SIZE
from sim.mujoco.tasks.pick_place.wrist_lift import (
    CAMERA_STRIDE, CONDITIONS, WRIST_MODES, WRIST_OBS_SIZE, WristLift, WristStart, sample_wrist_start,
)

from .policy import ActorCritic
from .train import DEFAULT_WRIST_RUN


VIDEO_SIZE = (832, 480)


def replay_frame(env, overview, mode, *, elapsed_steps=None, status=None, panel_images=None):
    canvas = Image.new("RGB", VIDEO_SIZE, "#101a24")
    canvas.paste(Image.fromarray(frames_for(env, overview, "overview")), (0, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), f"PIPER X / DABAI DC1 SIM     {mode.upper()}", fill="white")
    images = env.images if panel_images is None else panel_images
    for index, (image, (column, row, area)) in enumerate(zip(images, env.pixels, strict=True)):
        panel = Image.fromarray(image).resize((256, 192))
        panel_draw = ImageDraw.Draw(panel)
        if area >= 8:
            column, row = 2 * column + 0.5, 2 * row + 0.5
            panel_draw.ellipse((column - 7, row - 7, column + 7, row + 7), outline="#58e6dc", width=2)
        top = 40 + index * 220
        canvas.paste(panel, (560, top))
        draw.text((560, top + 196), ("LEFT", "RIGHT")[index] + " APERTURE / COLOR PROXY", fill="#b2c5d4")
    if status is None:
        status = "SUCCESS" if env.success else "DROPPED" if env.dropped else "STOPPED" if env.finished else "RUNNING"
    elapsed = env.frame if elapsed_steps is None else elapsed_steps
    draw.text((16, 390), f"{elapsed / FPS:04.2f} s   {status}   HOLD {env.held_frames}/{HOLD_STEPS}", fill="white")
    draw.text((16, 412), f"Stereo: {'valid' if env.point is not None else 'missing'}   "
              f"Target: {'tracked' if env.has_target else 'coarse pose'}", fill="#58e6dc")
    return np.asarray(canvas)


@torch.inference_mode()
def episode(env, scenario, mode, policy, video=None):
    env.start(scenario)
    trajectory = []
    episode_return = 0.0
    with ExitStack() as stack:
        if video:
            import imageio_ffmpeg

            overview = stack.enter_context(mujoco.Renderer(env.model, height=336, width=544))
            writer = imageio_ffmpeg.write_frames(str(video), VIDEO_SIZE, fps=FPS, codec="libx264",
                                                 macro_block_size=1, output_params=["-movflags", "+faststart"])
            stack.callback(writer.close)
            writer.send(None)
        while not env.finished:
            action = (np.zeros(4, dtype=np.float32) if policy is None else
                      policy.command(torch.from_numpy(env.observation(mode))).numpy())
            if video:
                writer.send(replay_frame(env, overview, mode))
                point = np.full(3, np.nan) if env.point is None else env.point.copy()
                trajectory.append((env.pixels.copy(), point, env.visual_goal.copy(), action, env.block.copy()))
            reward, _ = env.act(action, mode)
            episode_return += reward
        if video:
            writer.send(replay_frame(env, overview, mode))
    if video:
        pixels, points, goals, actions, truth = zip(*trajectory, strict=True)
        np.savez_compressed(video.with_suffix(".npz"), pixel_uv_area=pixels, stereo_xyz_m=points,
                            visual_goal_xy_m=goals, residual_action=actions, block_xyz_m=truth,
                            time_s=np.arange(len(actions)) / FPS)
    return {**env.outcome(), "episode_return": episode_return,
            "goal_xy_error_m": float(np.linalg.norm(env.visual_goal - scenario.xy_m))}


def replays(env, policies, groups, output):
    success = next((group for group in groups if group["visual-residual"]["success"]
                    and group["visual-residual"]["acquired"] and not group["visual-ik"]["success"]), None)
    if success is None:
        success = next((group for group in groups if group["visual-residual"]["success"]
                        and group["visual-residual"]["acquired"]), groups[0])
    failure = next((group for group in groups if not group["visual-residual"]["success"]), None)
    examples = {}
    for kind, group in (("paired", success), ("failure", failure)):
        if group is None or (kind == "failure" and group is success):
            continue
        for mode, trial in group.items():
            if kind == "failure" and mode != "visual-residual":
                continue
            path = output / f"{kind}_{mode}.mp4"
            recorded = episode(env, WristStart(**trial["start"]), mode, policies[mode], path)
            if recorded != {key: trial[key] for key in recorded}:
                raise RuntimeError(f"Replay changed the outcome: {path}")
            examples[path.name] = trial
    return examples


def evaluate(args, env):
    policies = {"visual-ik": None}
    checkpoints = {}
    for mode, size in zip(WRIST_MODES, (WRIST_OBS_SIZE, OBS_SIZE), strict=True):
        path = args.run / mode / "best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = saved["config"]
        if saved["mode"] != mode or config["observation_size"] != size:
            raise ValueError(f"Unexpected controller or observation size in {path}")
        if args.seed in (config["validation_seed"], config["seed"]):
            raise ValueError("Use a separate test seed")
        policy = ActorCritic(mode, size).eval()
        policy.load_state_dict(saved["state"])
        policies[mode] = policy
        checkpoints[mode] = {"update": saved["update"], "steps": saved["update"] * config["envs"] * config["rollout"],
                             "validation_seed": config["validation_seed"]}

    output = args.output or (args.run / "benchmark")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    summary, trials, groups = {}, [], {}
    for condition in CONDITIONS:
        starts = [sample_wrist_start(rng, condition) for _ in range(args.count)]
        groups[condition] = [{} for _ in starts]
        summary[condition] = {}
        for mode, policy in policies.items():
            rows = []
            for index, start in enumerate(starts):
                row = {"condition": condition, "mode": mode, "index": index, "start": asdict(start),
                       **episode(env, start, mode, policy)}
                rows.append(row)
                groups[condition][index][mode] = row
            stats = {"trials": len(rows), "warning_trials": sum(any(row["warnings"]) for row in rows)}
            stats.update({key: sum(row[key] for row in rows) for key in ("acquired", "lifted", "success", "dropped")})
            stats["median_goal_error_mm"] = float(np.median([row["goal_xy_error_m"] for row in rows]) * 1000)
            summary[condition][mode] = stats
            trials.extend(rows)
            print(condition, mode, stats, flush=True)
    order = ("combined", "low_friction", "occlusion", "dim", "in_range", "nominal")
    candidates = [group for condition in order for group in groups[condition]]
    examples = {} if args.no_video else replays(env, policies, candidates, output)
    results = {"seed": args.seed, "checkpoints": checkpoints, "camera_stride": CAMERA_STRIDE,
               "conditions": CONDITIONS, "summary": summary, "trials": trials, "videos": examples}
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_WRIST_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7336)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(1)
    with ExitStack() as stack:
        evaluate(args, WristLift(build_scene(), stack))


if __name__ == "__main__":
    main()
