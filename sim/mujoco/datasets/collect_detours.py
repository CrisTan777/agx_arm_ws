"""为每个方块起点各执行一次内侧和外侧专家示范。"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.tasks.pick_place.detour import ROUTES, START_BOX, DetourPickPlace, detour_expert
from sim.mujoco.tasks.pick_place.environment import IMAGE_SIZE, STAGES, frames_for


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-bet"


def demonstration(env, renderer, start, route):
    env.reset(start)
    actions, _ = detour_expert(env, route)
    states, blocks = [], []
    initial_rgb = None
    for frame, action in enumerate(actions):
        if frame == STAGES[0][1]:
            initial_rgb = frames_for(env, renderer, "wrist_rgb")
        states.append(env.state())
        blocks.append(env.data.body("block").xpos.copy())
        env.step(action)
    return {"state": np.array(states), "action": actions, "block_xyz": np.array(blocks),
            "initial_rgb": initial_rgb}, env.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--train-starts", type=int, default=64)
    parser.add_argument("--validation-starts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6107)
    args = parser.parse_args()
    if min(args.train_starts, args.validation_starts) < 1:
        parser.error("each split needs at least one start")
    if (args.run / "demonstrations.npz").exists() or (args.run / "manifest.json").exists():
        parser.error("output exists; choose a new --run")
    env = DetourPickPlace()
    generator = np.random.default_rng(args.seed)
    demonstrations, manifest = [], []
    with mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]) as renderer:
        for split, count in (("train", args.train_starts), ("validation", args.validation_starts)):
            for _ in range(count):
                start = generator.uniform(*START_BOX)
                for route in ROUTES:
                    data, result = demonstration(env, renderer, start, route)
                    if not result["success"] or result["route"] != route:
                        raise RuntimeError(f"Expert {route} failed at {start.tolist()}: {result}")
                    manifest.append({"index": len(demonstrations), "split": split,
                                     "start_xy_m": start.tolist(), **result})
                    demonstrations.append(data)
            print(f"{split}: {count} starts, {count * len(ROUTES)} trajectories", flush=True)
    args.run.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack([row[key] for row in demonstrations]) for key in demonstrations[0]}
    np.savez_compressed(args.run / "demonstrations.npz", **arrays)
    (args.run / "manifest.json").write_text(json.dumps({"seed": args.seed, "start_box_m": START_BOX,
                                                      "episodes": manifest}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
