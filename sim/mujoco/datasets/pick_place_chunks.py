"""从抓放示范读取观测，并只用训练集拟合标准化参数。"""

import numpy as np
import torch

from sim.mujoco.datasets.schema import VISUAL_KEY
from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.tasks.pick_place.environment import STAGES
from sim.mujoco.tasks.pick_place.vision import block_features, visual_observation


def load_episodes(manifest, split, device, run=RUN, keypoints=False):
    """堆叠 NPZ 示范。张量的前两维分别是轨迹和时间。"""
    keys = (VISUAL_KEY if keypoints else "wrist_rgb", "state", "action")
    arrays = {key: [] for key in keys}
    for episode in manifest["episodes"]:
        if episode["split"] == split:
            with np.load(run / episode["file"]) as trace:
                for key in keys:
                    if key == VISUAL_KEY:
                        features = block_features(trace["wrist_rgb"])
                        arrays[key].append(visual_observation(features[STAGES[0][1]], features,
                                                              np.arange(len(features))))
                    else:
                        arrays[key].append(trace[key])
    return {key: torch.as_tensor(np.stack(values), device=device) for key, values in arrays.items()}


def normalization(episodes, residual=False):
    """残差训练保留动作的时间轴，标准差下限限制近常量列的放大倍数。"""
    result = {}
    for key in ("state", "action"):
        flat = episodes[key] if residual and key == "action" else episodes[key].flatten(0, 1)
        result[f"{key}_mean"] = flat.mean(dim=0)
        if residual and key == "action":
            floor = torch.as_tensor((0.008, 0.010, 0.010, 0.010, 0.008, 0.008, 0.0015), device=flat.device)
        else:
            floor = 0.006
        result[f"{key}_std"] = flat.std(dim=0).clamp_min(floor)
    return result


def sample_chunk(episodes, stats, batch_size, chunk_size, generator, start_frame):
    """同一观测帧对应未来若干条命令。越界时用末帧占位并标记。"""
    count, horizon = episodes["state"].shape[:2]
    device = episodes["state"].device
    episode = torch.randint(count, (batch_size,), device=device, generator=generator)
    frame = torch.randint(start_frame, horizon, (batch_size,), device=device, generator=generator)
    offsets = frame[:, None] + torch.arange(chunk_size, device=device)
    frames = offsets.clamp_max(horizon - 1)
    states = (episodes["state"][episode, frame] - stats["state_mean"]) / stats["state_std"]
    actions = episodes["action"][episode[:, None], frames]
    mean, std = stats["action_mean"], stats["action_std"]
    if mean.ndim == 2:
        mean, std = mean[frames], std[frames]
    return episode, frame, states, (actions - mean) / std, offsets >= horizon
