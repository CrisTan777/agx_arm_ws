"""用俯视深度分出独立候选，并为每个候选估计属性和抓取位姿。"""

from dataclasses import dataclass

import numpy as np

from sim.mujoco.paths import ROOT

from ..grasp.perception import deproject, fit_top


DEFAULT_RUN = ROOT / "runs/piper-x-language-grounding"
FEATURES = ("length", "height", "width")


@dataclass(frozen=True)
class Candidates:
    poses: np.ndarray
    features: np.ndarray
    mask: np.ndarray


def connected_components(mask):
    """在二值图上沿八邻域搜索，返回每个连通区域的像素坐标。"""
    unseen = set(zip(*np.nonzero(mask), strict=True))
    components = []
    while unseen:
        start = unseen.pop()
        stack, pixels = [start], [start]
        while stack:
            row, column = stack.pop()
            for row_offset in (-1, 0, 1):
                for column_offset in (-1, 0, 1):
                    neighbor = (row + row_offset, column + column_offset)
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        stack.append(neighbor)
                        pixels.append(neighbor)
        if len(pixels) >= 48:
            components.append(np.array(sorted(pixels)).T)
    return components


def detect(observation):
    """对桌面工作区的深度前景做分连通域，按画面从左到右排列。"""
    _, depth, position, rotation, fovy = observation
    valid = np.isfinite(depth) & (depth > 0)
    world = np.full((*depth.shape, 3), np.nan)
    world[valid] = deproject(valid, depth, position, rotation, fovy)
    world_x, world_y, world_z = world.transpose(2, 0, 1)
    foreground = ((world_x > .412) & (world_x < .525) & (np.abs(world_y) < .109)
                  & (world_z > .016) & (world_z < .073))
    components = sorted(connected_components(foreground), key=lambda pixels: pixels[1].mean())
    if len(components) != 2:
        raise ValueError(f"应有两个候选，实际检测到 {len(components)} 个")
    poses, features = [], []
    mask = np.zeros(depth.shape, dtype=np.uint8)
    for index, (rows, columns) in enumerate(components):
        pose, fit = fit_top(world[rows, columns], position[2], depth.shape[0], fovy)
        poses.append(pose)
        features.append(fit[[4, 2, 3]])
        mask[rows, columns] = index + 1
    return Candidates(np.stack(poses), np.stack(features), mask)


def associate(candidates, true_xy):
    """为标签和评测匹配候选与仿真实体。排序器推理时不调用此函数。"""
    distances = np.linalg.norm(candidates.poses[:, None, :2] - true_xy, axis=-1)
    object_ids = distances.argmin(axis=1)
    if len(np.unique(object_ids)) != 2 or np.any(distances.min(axis=1) > .020):
        raise ValueError("深度候选无法和两个实体一一对应")
    return object_ids
