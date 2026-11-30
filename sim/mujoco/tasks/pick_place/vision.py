import numpy as np

from .environment import HORIZON


VISUAL_DIM = 9


def block_pixels(rgb, red_floor=100):
    """返回橙色区域的质心像素坐标和面积，支持单帧或批次。"""
    red, green, blue = np.moveaxis(np.asarray(rgb, dtype=np.int16), -1, 0)
    mask = (red > red_floor) & (10 * red > 13 * green) & (10 * green > 14 * blue)
    height, width = mask.shape[-2:]
    area = mask.sum(axis=(-2, -1))
    divisor = np.maximum(area, 1)
    column = (mask.sum(axis=-2) * np.arange(width)).sum(axis=-1) / divisor
    row = (mask.sum(axis=-1) * np.arange(height)).sum(axis=-1) / divisor
    return column, row, area


def block_features(rgb):
    """从腕部 RGB 提取橙色方块的质心、面积尺度和可见标志。"""
    column, row, area = block_pixels(rgb)
    visible = area >= 8
    return np.stack((np.where(visible, (column - 72) / 24, 0),
                     np.where(visible, (row - 54) / 24, 0),
                     np.where(visible, np.sqrt(area) / 20, 0), visible), axis=-1).astype(np.float32)


def visual_observation(initial, current, frame):
    """复位画面保留起点线索，当前画面提供反馈，时钟提供任务进度。"""
    progress = np.asarray(frame, dtype=np.float32)[..., None] * (2 / (HORIZON - 1)) - 1
    return np.concatenate((np.broadcast_to(initial, current.shape), current, progress), axis=-1)
