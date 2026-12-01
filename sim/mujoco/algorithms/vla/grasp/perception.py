"""从固定俯视 RGB-D 提取目标点云并估计平行夹爪抓取参数。"""

import numpy as np

from sim.mujoco.paths import ROOT
from sim.mujoco.tasks.pick_place.object_grasp import CAMERA, TCP_HEIGHT_OFFSET, GraspPose, wrap_yaw


DEFAULT_RUN = ROOT / "runs/piper-x-grasp-pose"
POSE_SCALE = np.array((.003, .003, .003, .12, .006))


def sense(env, renderer, camera=CAMERA):
    """RGB 和轴向深度来自同一视角。本函数只读取渲染缓存与相机外参。"""
    camera_id = env.model.camera(camera).id
    renderer.update_scene(env.data, camera=camera)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    return rgb, depth, env.data.cam_xpos[camera_id].copy(), env.data.cam_xmat[camera_id].reshape(3, 3).copy(), float(env.model.cam_fovy[camera_id])


def color_mask(rgb, color):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    if color == 0:
        return (red > 68) & (red - green > 45) & (red - blue > 40)
    return (blue > 82) & (blue - red > 55) & (blue - green > 38)


def deproject(mask, depth, position, rotation, fovy):
    """从像素中心反投影到世界坐标。MuJoCo 相机沿本地 -Z 轴看去。"""
    height, width = depth.shape
    row, column = np.nonzero(mask)
    distance = depth[row, column]
    focal = .5 * height / np.tan(np.deg2rad(fovy) / 2)
    local = np.column_stack(((column + .5 - width / 2) * distance / focal,
                             (height / 2 - row - .5) * distance / focal, -distance))
    return local @ rotation.T + position


def estimate(observation, color):
    """拟合上表面中心、高度和主轴，同时输出用于残差回归的观测特征。"""
    rgb, depth, position, rotation, fovy = observation
    points = deproject(color_mask(rgb, color) & np.isfinite(depth), depth, position, rotation, fovy)
    return fit_top(points, position[2], depth.shape[0], fovy)


def fit_top(points, camera_z, image_height, fovy):
    """对已分割的三维点拟合抓取位姿和顶面几何。"""
    if len(points) < 24:
        raise ValueError("目标的有效深度点不足")
    top_height = np.quantile(points[:, 2], .8)
    top = points[np.abs(points[:, 2] - top_height) < .003, :2]
    if len(top) < 24:
        raise ValueError("目标上表面的有效深度点不足")
    center = top.mean(axis=0)
    centered = top - center
    values, axes = np.linalg.eigh(centered.T @ centered / len(top))
    if values[0] <= 0:
        raise ValueError("目标上表面点云退化")
    aspect = np.sqrt(values[1] / values[0])
    round_top = aspect < 1.18
    yaw = 0. if round_top else float(wrap_yaw(np.arctan2(axes[1, 1], axes[0, 1])))
    pixel_size = float(2 * np.tan(np.deg2rad(fovy) / 2) * (camera_z - top_height) / image_height)
    span = 4 * np.sqrt(values.mean()) if round_top else np.sqrt(12 * values[0])
    length = span if round_top else np.sqrt(12 * values[1])
    pose = np.array((*center, top_height / 2 + TCP_HEIGHT_OFFSET, yaw, span))
    features = np.array((*center, top_height, span, length, aspect, float(round_top),
                         np.cos(2 * yaw), np.sin(2 * yaw), len(top) * pixel_size**2 / (length * span)))
    return pose, features


def refine(pose, features, mean, scale, weight):
    """将小幅残差加到几何估计上，并保持近圆形物体的默认转角。"""
    design = np.concatenate((np.ones((*features.shape[:-1], 1)), (features - mean) / scale), axis=-1)
    corrected = pose + np.clip(design @ weight, -2, 2) * POSE_SCALE
    corrected[..., 3] = np.where(features[..., 6] > .5, 0., wrap_yaw(corrected[..., 3]))
    return corrected


def as_pose(values):
    return GraspPose(*map(float, values))
