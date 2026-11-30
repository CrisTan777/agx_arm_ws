"""从已有四指令示范构造 SmolVLA 与 LeRobot 共用的数据契约。"""

import hashlib
import json

import numpy as np

from sim.mujoco.paths import ROOT
from sim.mujoco.tasks.pick_place.instruction import COMMANDS, FPS, HORIZON, IMAGE_SIDE, Layout


DEFAULT_OUTPUT = ROOT / "runs/piper-x-smolvla"
CAMERA_KEY = "observation.images.camera1"
PROMPTS = tuple(f"Pick up the {color} block and place it in the {zone} zone."
                for color in ("red", "blue") for zone in ("left", "right"))
STATE_FIELDS = ("joint1_over_pi", "joint2_over_pi", "joint3_over_pi", "joint4_over_pi", "joint5_over_pi",
                "joint6_over_pi", "relative_gripper_opening", "episode_progress")
ACTION_FIELDS = ("tcp_x_m", "tcp_y_m", "tcp_z_m", "gripper_opening_m")


def load_manifest(source):
    raw = (source / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    contract = (manifest["commands"], manifest["fps"], manifest["horizon"], manifest["image_size"])
    if contract != (list(COMMANDS), FPS, HORIZON, IMAGE_SIDE):
        raise ValueError(f"Dataset does not match the four-command PiPER X task: {source}")
    return manifest, hashlib.sha256(raw).hexdigest()


def load_split(source, manifest, split):
    layouts = [Layout(**item) for item in manifest["splits"][split]["layouts"]]
    with np.load(source / f"{split}.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in ("images", "states", "actions")}
    prefix = (len(layouts), len(COMMANDS), HORIZON)
    for key, shape, dtype in (("images", (len(layouts), IMAGE_SIDE, IMAGE_SIDE, 3), np.uint8),
                              ("states", (*prefix, len(STATE_FIELDS)), np.float32),
                              ("actions", (*prefix, len(ACTION_FIELDS)), np.float32)):
        if arrays[key].shape != shape or arrays[key].dtype != dtype:
            raise ValueError(f"Unexpected {split} {key} shape or dtype")
        if key != "images" and not np.isfinite(arrays[key]).all():
            raise ValueError(f"Non-finite values in {split} {key}")
    return layouts, arrays
