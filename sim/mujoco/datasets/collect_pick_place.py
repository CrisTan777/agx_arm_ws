# 在训练采样区运行脚本专家，保存成功示范和按整条轨迹划分的清单。
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import ARM_NAMES, FPS, IMAGE_SIZE, PickPlace, execute, expert_plan
from sim.mujoco.tasks.pick_place.sampling import EXPANDED_BOXES, TEST_BOX, TRAIN_BOX


SEED = 20261123


def main():
    parser = argparse.ArgumentParser(description="Record validated PiPER X expert episodes at 20 Hz.")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--run-dir", type=Path, help="Output directory for a separate experiment")
    parser.add_argument("--expanded", action="store_true", help="Sample on both sides of the held-out X strip")
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2 to provide train and validation episodes")
    if args.expanded and args.run_dir is None:
        parser.error("--expanded requires --run-dir")
    run = args.run_dir or (RUN if args.count == 50 else RUN / f"pilot-{args.count}")
    if args.expanded and (run / "manifest.json").exists():
        parser.error("choose a new --run-dir for expanded collection")
    raw = run / "episodes"
    raw.mkdir(parents=True, exist_ok=True)
    seed = SEED + int(args.expanded)
    rng = np.random.default_rng(seed)
    env = PickPlace(build_scene())
    episodes = []
    attempts = []
    validation_count = max(1, args.count // 10)
    with mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]) as renderer:
        for attempt in range(args.count * 2):
            if args.expanded:
                bounds = EXPANDED_BOXES[int(rng.random() < 0.30)]
            else:
                bounds = TRAIN_BOX
            xy = rng.uniform(*bounds)
            env.reset(xy)
            try:
                path, phases = expert_plan(env)
            except ValueError as error:
                if not args.expanded:
                    raise
                attempts.append({"start_xy_m": xy.tolist(), "success": False, "error": str(error)})
                print(f"Attempt {attempt + 1} rejected: {error}", flush=True)
                continue
            arrays = execute(env, path, phases, renderer)
            result = {"start_xy_m": xy.tolist(), **env.result()}
            attempts.append(result)
            # 清单保留全部尝试记录。训练文件只接受成功且无仿真警告的轨迹。
            if not result["success"] or any(result["warnings"]):
                print(f"Attempt {attempt + 1} rejected: {result}", flush=True)
                continue
            index = len(episodes)
            filename = f"episode_{index:03d}.npz"
            temporary = raw / f"episode_{index:03d}.tmp.npz"
            np.savez_compressed(temporary, **arrays)
            temporary.replace(raw / filename)
            # 同一条连续轨迹的相邻帧高度相关，所以按 episode 而非逐帧做切分。
            episodes.append({"file": f"episodes/{filename}",
                             "split": "train" if index < args.count - validation_count else "validation",
                             "frames": len(path), **result})
            if len(episodes) in {1, 5, args.count} or len(episodes) % 10 == 0:
                print(f"Recorded {len(episodes)}/{args.count} valid episodes", flush=True)
            if len(episodes) == args.count:
                break
    manifest = {"seed": seed, "fps": FPS, "image_hw": IMAGE_SIZE, "state_action_order": ARM_NAMES,
                "train_box_m": TRAIN_BOX, "holdout_box_m": TEST_BOX, "attempts": attempts, "episodes": episodes}
    if args.expanded:
        manifest["training_boxes_m"] = EXPANDED_BOXES
    temporary = run / "manifest.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(run / "manifest.json")
    if len(episodes) != args.count:
        raise SystemExit(f"Only obtained {len(episodes)} of {args.count} successful episodes")


if __name__ == "__main__":
    main()
