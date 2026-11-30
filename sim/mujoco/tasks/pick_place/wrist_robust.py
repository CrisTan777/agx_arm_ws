"""亮度自适应、双目候选匹配和预抓取重观测。"""

from dataclasses import dataclass
from itertools import product

import cv2
import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH

from .environment import IMAGE_SIZE
from .lift import PREGRASP_HEIGHT, START_BOX
from .vision import block_pixels
from .wrist_lift import CAMERA_STRIDE, WristLift, WristStart, stereo_point


METHODS = ("fixed100", "fixed60", "adaptive", "adaptive_reobserve")
CONDITIONS = ("nominal", "dim", "shadow", "clutter", "blackout", "combined")
SEARCH_STEPS = 32
WAIT_STEPS = 4
SCAN_Y_M = (0.0, 0.012, 0.024, 0.024, 0.012, 0.0, -0.012, -0.024, -0.024)
CONFIRM_DISTANCE_M = 0.010
FALSE_TARGET_DISTANCE_M = 0.020


@dataclass(frozen=True)
class RobustStart(WristStart):
    shadow_center: int | None = None
    shadow_gain: float = 1.0
    distractor_xy: tuple[float, float] | None = None
    blackout_steps: int = 0


def sample_robust_start(generator, condition):
    xy = tuple(generator.uniform(*START_BOX))
    friction = float(generator.uniform(0.23, 0.39)) if condition == "combined" else 1.0
    gain = float(generator.uniform(0.31, 0.58)) if condition in ("dim", "combined") else 1.0
    shadow = int(generator.integers(20, 66)) if condition in ("shadow", "combined") else None
    shadow_gain = float(generator.uniform(0.20, 0.48)) if shadow is not None else 1.0
    blackout = int(generator.integers(10, 17)) if condition in ("blackout", "combined") else 0
    distractor = None
    if condition in ("clutter", "combined"):
        offset = float(generator.uniform(0.042, 0.061))
        distractor = (xy[0] + generator.choice((-offset, offset)), xy[1] + float(generator.uniform(-0.01, 0.01)))
    return RobustStart(xy_m=xy, friction_scale=friction, gain=gain, shadow_center=shadow,
                       shadow_gain=shadow_gain, distractor_xy=distractor, blackout_steps=blackout)


def candidates(image):
    """用色彩比例筛像素，亮度门槛随局部红色分量变化，再保留独立的区域。"""
    red, green, blue = np.moveaxis(image.astype(np.int16), -1, 0)
    local_red = cv2.blur(image[..., 0], (17, 17)).astype(np.float32)
    red_floor = np.clip(0.54 * local_red, 25, 100)
    mask = (red > red_floor) & (10 * red > 13 * green) & (10 * green > 14 * blue)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas, kind="stable")[:5]
    return np.column_stack((centers[1:][order], areas[order]))[areas[order] >= 8]


def match_target(images, intrinsics, baseline, to_base, previous=None):
    """横向视差筛左右配对，用标称 4 cm 方块的投影尺度给候选排序。"""
    left, right = map(candidates, images)
    best = (np.zeros((2, 3)), None)
    best_score = float("inf")
    for left_pixel, right_pixel in product(left, right):
        pixels = np.stack((left_pixel, right_pixel))
        local = stereo_point(pixels, intrinsics, baseline)
        if local is None:
            continue
        size = np.sqrt(pixels[:, 2]) * (-local[2]) / intrinsics[0]
        if not 0.022 <= np.mean(size) <= 0.073 or np.min(size) < np.max(size) * 0.55:
            continue
        point = to_base(local)
        if not -0.005 <= point[2] <= 0.19:
            continue
        score = np.abs(size - 0.044).mean() + 0.0015 * abs(left_pixel[1] - right_pixel[1])
        if previous is not None:
            score += 0.28 * min(np.linalg.norm(point[:2] - previous), 0.07)
        if score < best_score:
            best_score, best = score, (pixels, point)
    return best


class RobustWristLift(WristLift):
    def __init__(self, scene, renderers):
        super().__init__(scene, renderers)
        self.distractor = self.model.geom("wrist_distractor").id

    def start(self, scenario, method):
        if method not in METHODS:
            raise ValueError(f"Unknown wrist method: {method}")
        self.method = method
        self.searching = method == "adaptive_reobserve"
        self.search_steps = 0
        self.search_move_steps = 0
        self.aborted = False
        self.pending_point = None
        self.model.geom_rgba[self.distractor, 3] = float(scenario.distractor_xy is not None)
        if scenario.distractor_xy is not None:
            self.model.geom_pos[self.distractor, :2] = scenario.distractor_xy
        super().start(scenario)

    @property
    def elapsed_steps(self):
        return self.frame + self.search_steps

    def camera_image(self, camera):
        rgb = super().camera_image(camera)
        if self.elapsed_steps < self.scenario.blackout_steps:
            return np.zeros_like(rgb)
        center = self.scenario.shadow_center
        if center is not None:
            columns = np.arange(IMAGE_SIZE[1])
            blend = np.maximum(0, 1 - np.abs(columns - center) / 31)
            gain = 1 - (1 - self.scenario.shadow_gain) * blend
            rgb = (rgb * gain[None, :, None]).astype(np.uint8)
        return rgb

    def locate(self, images):
        if self.method == "fixed100":
            return super().locate(images)
        if self.method == "fixed60":
            pixels = np.asarray(block_pixels(np.stack(images), red_floor=60)).T
            point = stereo_point(pixels, self.intrinsics, self.baseline)
            return pixels, None if point is None else self.to_base(point)
        previous = self.visual_goal if self.has_target else None
        return match_target(images, self.intrinsics, self.baseline, self.to_base, previous)

    def update_visual_goal(self):
        if not self.searching:
            if self.method != "adaptive_reobserve":
                super().update_visual_goal()
            return
        point = self.point
        if point is None or not 0 <= point[2] <= 0.065 or np.any(np.abs(point[:2] - self.guess) > 0.045):
            self.pending_point = None
            return
        if self.pending_point is not None and np.linalg.norm(point[:2] - self.pending_point) <= CONFIRM_DISTANCE_M:
            self.visual_goal = (self.pending_point + point[:2]) / 2
            self.has_target = True
            self.searching = False
        self.pending_point = point[:2].copy()

    def act(self, action, mode):
        if not self.searching or self.finished:
            return super().act(action, mode)
        slot = max(0, self.search_steps - WAIT_STEPS) / 3
        offset = np.interp(slot, np.arange(len(SCAN_Y_M)), SCAN_Y_M)
        self.request = np.array((self.guess[0], self.guess[1] + offset, PREGRASP_HEIGHT, OPEN_WIDTH))
        self._solve_goal()
        self._advance()
        self.search_steps += 1
        self.search_move_steps += int(offset != 0)
        if self.search_steps % CAMERA_STRIDE == 0:
            self.capture()
        self.aborted = self.searching and self.search_steps >= SEARCH_STEPS
        self.finished = self.aborted or bool(self.data.warning.number.any())
        return 0.0, self.finished

    def outcome(self):
        return {**super().outcome(), "search_steps": self.search_steps, "search_move_steps": self.search_move_steps,
                "elapsed_steps": self.elapsed_steps, "aborted": self.aborted}
