"""训练和闭环共享决策帧、观测编码以及动作标准化。"""

import numpy as np
import torch

from sim.mujoco.datasets.pick_place_chunks import normalization
from sim.mujoco.tasks.pick_place.environment import ARM_NAMES, HORIZON, STAGES
from sim.mujoco.tasks.pick_place.vision import block_features


START_FRAME = STAGES[0][1]
TRANSFER_INDEX = next(index for index, (name, _) in enumerate(STAGES) if name == "transfer")
TRANSFER_START = sum(length for _, length in STAGES[:TRANSFER_INDEX])
CHUNK = STAGES[TRANSFER_INDEX][1]
TRANSFER_END = TRANSFER_START + CHUNK
DECISIONS = (*range(START_FRAME, TRANSFER_START, 11), TRANSFER_START, *range(TRANSFER_END, HORIZON, 10))
DURATIONS = tuple(end - start for start, end in zip(DECISIONS, (*DECISIONS[1:], HORIZON), strict=True))
ACTION_DIM = len(ARM_NAMES)
OBSERVATION_DIM = ACTION_DIM + 4 + 1


def observations(state, image_features, frames, stats):
    """拼接七维状态、初始视觉四维和任务进度。支持批量和单帧。"""
    state = (state - stats["state_mean"]) / stats["state_std"]
    progress = frames.unsqueeze(-1) * (2 / (HORIZON - 1)) - 1
    return torch.cat((state, image_features.expand(*state.shape[:-1], 4), progress.expand(*state.shape[:-1], 1)), -1)


def load_dataset(run, manifest, device):
    with np.load(run / "demonstrations.npz") as data:
        arrays = {key: torch.as_tensor(data[key], device=device) for key in ("state", "action")}
        images = torch.as_tensor(block_features(data["initial_rgb"]), device=device)
    training = [row["index"] for row in manifest["episodes"] if row["split"] == "train"]
    validation = [row["index"] for row in manifest["episodes"] if row["split"] == "validation"]
    stats = normalization({key: value[training] for key, value in arrays.items()}, residual=True)
    frames = torch.tensor(DECISIONS, device=device)
    obs = observations(arrays["state"][:, frames], images[:, None], frames, stats)
    offsets = torch.arange(CHUNK, device=device)
    action_frames = (frames[:, None] + offsets).clamp_max(HORIZON - 1)
    target = (arrays["action"][:, action_frames] - stats["action_mean"][action_frames]) / stats["action_std"][action_frames]
    mask = offsets < torch.tensor(DURATIONS, device=device)[:, None]
    return obs, target.masked_fill(~mask[..., None], 0), mask, training, validation, stats
