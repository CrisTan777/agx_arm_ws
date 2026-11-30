"""每个布局拍一次图，并采集完整的四种指令示范。"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.tasks.pick_place.environment import frames_for
from sim.mujoco.tasks.pick_place.instruction import (
    CAMERA, COMMANDS, FPS, HORIZON, IMAGE_SIDE, InstructionPickPlace, encode_instruction, expert_plan, sample_layouts,
)


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-vla" / "grounded"
SPLIT_SEEDS = {"train": 35271, "validation": 35272, "test": 36317}


def collect_split(env, renderer, path, name, count, seed):
    images, states, actions, checks = [], [], [], []
    layouts = sample_layouts(seed, count)
    for index, layout in enumerate(layouts):
        env.start(layout)
        images.append(frames_for(env, renderer, CAMERA))
        layout_states, layout_actions = [], []
        for text in COMMANDS:
            color, side = encode_instruction(text)
            env.start(layout)
            trajectory = expert_plan(env.positions, color, side)
            observations = []
            for action in trajectory:
                observations.append(env.observation())
                env.act(action)
            outcome = env.outcome(color, side)
            if not outcome["success"]:
                raise RuntimeError(f"Expert failed on {name} layout {index}, command {text}: {outcome}")
            layout_states.append(observations)
            layout_actions.append(trajectory)
            checks.append({"layout": index, "instruction": text, **outcome})
        states.append(layout_states)
        actions.append(layout_actions)
        if (index + 1) % 32 == 0 or index + 1 == count:
            print(f"{name}: {index + 1}/{count} layouts, {len(checks)} successful demonstrations", flush=True)
    np.savez_compressed(path / f"{name}.npz", images=np.asarray(images, dtype=np.uint8),
                        states=np.asarray(states, dtype=np.float32), actions=np.asarray(actions, dtype=np.float32))
    (path / f"{name}_expert.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"seed": seed, "layouts": [asdict(layout) for layout in layouts], "demonstrations": len(checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--train-layouts", type=int, default=192)
    parser.add_argument("--validation-layouts", type=int, default=32)
    parser.add_argument("--test-layouts", type=int, default=48)
    args = parser.parse_args()
    counts = dict(zip(SPLIT_SEEDS, (args.train_layouts, args.validation_layouts, args.test_layouts), strict=True))
    if min(counts.values()) < 2 or any(count % 2 for count in counts.values()):
        parser.error("layout counts must be positive even numbers")
    destination = args.run / "dataset"
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    args.run.mkdir(parents=True, exist_ok=True)
    env = InstructionPickPlace()
    with TemporaryDirectory(dir=args.run, prefix=".dataset-") as stage:
        output = Path(stage)
        with mujoco.Renderer(env.model, height=IMAGE_SIDE, width=IMAGE_SIDE) as renderer:
            splits = {name: collect_split(env, renderer, output, name, count, SPLIT_SEEDS[name])
                      for name, count in counts.items()}
        manifest = {"version": 1, "mujoco": mujoco.__version__, "commands": COMMANDS, "fps": FPS,
                    "horizon": HORIZON, "image_size": IMAGE_SIDE, "splits": splits}
        (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        output.rename(destination)


if __name__ == "__main__":
    main()
