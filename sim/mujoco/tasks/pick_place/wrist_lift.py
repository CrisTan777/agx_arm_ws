"""通过 DaBai DC1 的模拟视角为抓举提供视觉反馈。"""

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH, WRIST_FOVY_DEG, WRIST_STEREO

from .environment import IMAGE_SIZE, frames_for
from .lift import EPISODE_STEPS, START_BOX, Lift
from .vision import block_pixels


WRIST_MODES = ("visual-residual", "oracle-residual")
WRIST_OBS_SIZE = 22
CAMERA_STRIDE = 2
ACQUIRE_UNTIL = 8
CONDITIONS = {
    "nominal": ((1.0, 1.0), (1.0, 1.0), None),
    "in_range": ((0.40, 1.15), (0.70, 1.15), None),
    "low_friction": ((0.23, 0.39), (1.0, 1.0), None),
    "dim": ((1.0, 1.0), (0.36, 0.55), None),
    "occlusion": ((1.0, 1.0), (1.0, 1.0), (0, 5)),
    "combined": ((0.23, 0.39), (0.36, 0.55), (0, 5)),
}


@dataclass(frozen=True)
class WristStart:
    xy_m: tuple[float, float]
    friction_scale: float
    gain: float
    occlusion_start: int | None = None


def sample_wrist_start(generator, condition="in_range"):
    friction, gain, occlusion = CONDITIONS[condition]
    return WristStart(tuple(generator.uniform(*START_BOX)), float(generator.uniform(*friction)),
                      float(generator.uniform(*gain)), None if occlusion is None else int(generator.integers(*occlusion)))


def stereo_point(pixels, intrinsics, baseline):
    """从已校正的同步像素对求左相机坐标，坐标轴取右、上、后。"""
    (left_u, left_v, left_area), (right_u, right_v, right_area) = pixels
    focal, center_u, center_v = intrinsics
    disparity = right_u - left_u
    if min(left_area, right_area) < 8 or disparity < 3 or abs(left_v - right_v) > 4:
        return None
    depth = focal * baseline / disparity
    if not 0.065 <= depth <= 0.32:
        return None
    return np.array(((left_u - center_u) * depth / focal,
                     (center_v - (left_v + right_v) / 2) * depth / focal, -depth))


class WristLift(Lift):
    """让视觉 IK 和两种残差策略共用同一个视觉名义控制器。"""

    def __init__(self, scene, renderers):
        super().__init__(scene)
        height, width = IMAGE_SIZE
        self.renderer = renderers.enter_context(mujoco.Renderer(self.model, height=height, width=width))
        focal = height / (2 * np.tan(np.deg2rad(WRIST_FOVY_DEG / 2)))
        self.intrinsics = (focal, (width - 1) / 2, (height - 1) / 2)
        self.left, self.right = (self.model.camera(name).id for name in WRIST_STEREO)
        self.baseline = np.linalg.norm(self.model.cam_pos[self.left] - self.model.cam_pos[self.right])

    def start(self, scenario):
        super().start(scenario, guess_xy=np.mean(START_BOX, axis=0))
        self.scenario = scenario
        self.visual_goal = self.guess.copy()
        self.point = None
        self.has_target = False
        self.visible_frames = 0
        self.camera_frames = 0
        self.capture()

    def camera_image(self, camera):
        rgb = frames_for(self, self.renderer, camera)
        if self.scenario.gain != 1.0:
            rgb = np.minimum(rgb * self.scenario.gain, 255).astype(np.uint8)
        first = self.scenario.occlusion_start
        if first is not None and first <= self.frame < first + 6:
            rgb[:, :IMAGE_SIZE[1] * 2 // 3] = 0
        return rgb

    def to_base(self, point):
        return self.data.cam_xpos[self.left] + self.data.cam_xmat[self.left].reshape(3, 3) @ point

    def locate(self, images):
        pixels = np.asarray(block_pixels(np.stack(images))).T
        point = stereo_point(pixels, self.intrinsics, self.baseline)
        return pixels, None if point is None else self.to_base(point)

    def capture(self):
        """同步采样左右图，用关节正运动学得到的相机位姿把点变到基座系。"""
        self.images = [self.camera_image(camera) for camera in (self.left, self.right)]
        self.pixels, self.point = self.locate(self.images)
        self.camera_frames += 1
        self.visible_frames += self.point is not None
        self.update_visual_goal()

    def update_visual_goal(self):
        if self.frame <= ACQUIRE_UNTIL and self.point is not None and 0.0 <= self.point[2] <= 0.065:
            xy = np.clip(self.point[:2], self.guess - 0.04, self.guess + 0.04)
            self.visual_goal = 0.55 * self.visual_goal + 0.45 * xy if self.has_target else xy
            self.has_target = True

    def nominal(self):
        reference = super().nominal()
        reference[:2] = self.visual_goal
        return reference

    def act(self, action, mode):
        reward, done = super().act(action, "ik" if mode == "visual-ik" else "residual")
        if not done and self.frame % CAMERA_STRIDE == 0:
            self.capture()
        return reward, done

    def observation(self, mode):
        if mode == "oracle-residual":
            return super().observation("residual")
        tcp = self.data.site_xpos[self.tcp]
        state = self.state()
        reference = self.nominal()
        relative_point = np.zeros(3) if self.point is None else np.clip((self.point - tcp) / 0.08, -3, 3)
        return np.asarray(np.r_[state[:6] / 2, state[6] / OPEN_WIDTH,
                               (self.request[:3] - tcp) / 0.04, self.request[-1] / OPEN_WIDTH,
                               self.frame / EPISODE_STEPS, (reference[:3] - self.request[:3]) / 0.04,
                               (reference[-1] - self.request[-1]) / 0.03, relative_point,
                               self.point is not None, np.sqrt(self.pixels[:, 2]) / 30], dtype=np.float32)

    def outcome(self):
        return {**super().outcome(), "acquired": bool(self.has_target),
                "stereo_frames": self.visible_frames, "camera_frames": self.camera_frames}
