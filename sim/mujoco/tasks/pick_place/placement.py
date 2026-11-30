"""PiPER X 桌面放置任务。策略决定搬运方向及何时启动降下、开爪原语。"""

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH

from .lift import GRASP_HEIGHT, Lift, LiftStart


XY_ORIGIN = np.array((0.44, 0.0))
XY_LIMIT = np.array((0.063, 0.153))
START_LIMIT = np.array((0.014, 0.020))
GOAL_X = (0.409, 0.471)
TRAIN_ABS_Y = (0.035, 0.087)
HELD_OUT_ABS_Y = (0.116, 0.132)
GOAL_RADIUS = 0.025
TRANSFER_Z = 0.102
PLACE_Z = GRASP_HEIGHT + 0.004
EPISODE_STEPS = 48
SETTLE_STEPS = 8
XY_STEP = 0.011
RELEASE_THRESHOLD = 0.65
ACTION_SIZE = 3
RELEASE_PHASE_INDEX = -5


@dataclass(frozen=True)
class PlacementStart:
    initial_xy: tuple[float, float]
    goal_xy: tuple[float, float]


def sample_start(rng, region="train", side=None):
    """目标在训练带或留出带抽样。两组的抓取起点分布相同。"""
    bands = {"train": TRAIN_ABS_Y, "held_out": HELD_OUT_ABS_Y}
    direction = rng.choice((-1, 1)) if side is None else side
    start_xy = XY_ORIGIN + rng.uniform(-START_LIMIT, START_LIMIT)
    goal_xy = (rng.uniform(*GOAL_X), direction * rng.uniform(*bands[region]))
    return PlacementStart(tuple(start_xy), goal_xy)


def can_relabel(achieved_xy):
    """仅重标训练目标带内的终点，避免把留出目标放进训练批次。"""
    target_x, target_y = achieved_xy
    return GOAL_X[0] <= target_x <= GOAL_X[1] and TRAIN_ABS_Y[0] <= abs(target_y) <= TRAIN_ABS_Y[1]


def is_success(achieved_xy, goals, settled):
    return settled & (np.linalg.norm(achieved_xy - goals, axis=-1) <= GOAL_RADIUS)


def reward_for(before_xy, after_xy, goals, settled, dense):
    """奖励只依赖已记录的物理量与目标，HER 可以批量重算。"""
    success = is_success(after_xy, goals, settled)
    if not dense:
        return success.astype(np.float32)
    improvement = np.linalg.norm(before_xy - goals, axis=-1) - np.linalg.norm(after_xy - goals, axis=-1)
    return (2.0 * success + 10.0 * improvement).astype(np.float32)


def condition_observation(state, achieved_xy, goal_xy):
    """把二维目标误差拼到物理观测末尾，实际目标位置由方块位置和误差共同确定。"""
    return np.concatenate((state, (goal_xy - achieved_xy) / 0.12), axis=-1).astype(np.float32)


class Placement(Lift):
    def __init__(self, scene):
        super().__init__(scene)
        self.marker = self.model.site("place_goal").id
        self.model.site_size[self.marker, 0] = GOAL_RADIUS
        self.table_geom = self.model.geom("table").id
        self.block_dof = self.model.joint("block_free").dofadr.item()

    def start(self, scenario):
        """用已有抓取初始化，再保持闭爪渐进抬到搬运高度。"""
        super().start(LiftStart(scenario.initial_xy, (0.0, 0.0), 1.0), stage="grasped")
        for height in np.linspace(GRASP_HEIGHT, TRANSFER_Z, 14)[1:]:
            self.request[2] = height
            self._solve_goal()
            self._advance()
        for _ in range(3):
            self._advance()
        if not self.contacts().all() or self.block[2] < 0.060 or self.data.warning.number.any():
            raise RuntimeError(f"Invalid pre-grasped start: {scenario.initial_xy}")
        self.goal_xy = np.asarray(scenario.goal_xy, dtype=np.float32)
        self.model.site_pos[self.marker, :2] = self.goal_xy
        mujoco.mj_forward(self.model, self.data)
        self.release_started = False
        self.settle_frames = 0
        self.settled = False

    def physical_observation(self):
        """这里保留目标无关的观测，回放采样时再拼接目标误差。"""
        tcp = self.data.site_xpos[self.tcp]
        state = self.state()
        return np.asarray(np.r_[state[:6] / 2, state[-1] / OPEN_WIDTH,
                               (self.block[:2] - XY_ORIGIN) / 0.12, self.block[2] / 0.12,
                               (tcp - self.block) / 0.12, (self.request[:3] - tcp) / 0.03,
                               self.data.qvel[self.block_dof:self.block_dof + 3] / 0.5,
                               self.request[-1] / OPEN_WIDTH, self.release_started,
                               self.settle_frames / SETTLE_STEPS, self.frame / EPISODE_STEPS], dtype=np.float32)

    def observation(self):
        return condition_observation(self.physical_observation(), self.block[:2], self.goal_xy)

    def act(self, action):
        """每次执行 50 ms。启动放置后冻结 XY，逐步降下并开爪。"""
        if self.finished:
            raise RuntimeError("Call start() before stepping a completed episode")
        action = np.clip(action, -1.0, 1.0)
        self.release_started |= bool(action[2] > RELEASE_THRESHOLD)
        if self.release_started:
            if self.request[2] > PLACE_Z:
                self.request[2] = max(PLACE_Z, self.request[2] - 0.008)
            else:
                self.request[-1] = OPEN_WIDTH
        else:
            self.request[:2] = np.clip(self.request[:2] + XY_STEP * action[:2],
                                       XY_ORIGIN - XY_LIMIT, XY_ORIGIN + XY_LIMIT)
        self._solve_goal()
        self._advance()
        self.frame += 1
        on_table = any({pair.geom1, pair.geom2} == {self.block_geom, self.table_geom}
                       for pair in self.data.contact)
        at_rest = (self.request[-1] == OPEN_WIDTH and on_table and not self.contacts().any()
                   and 0.016 < self.block[2] < 0.029
                   and np.linalg.norm(self.data.qvel[self.block_dof:self.block_dof + 3]) < 0.022
                   and np.linalg.norm(self.data.qvel[self.block_dof + 3:self.block_dof + 6]) < 0.35)
        self.settle_frames = self.settle_frames + 1 if at_rest else 0
        warning = bool(self.data.warning.number.any())
        self.settled = not warning and self.settle_frames >= SETTLE_STEPS
        self.success = bool(is_success(self.block[:2], self.goal_xy, self.settled))
        self.dropped = not self.release_started and self.block[2] < 0.045
        self.finished = self.settled or self.dropped or warning or self.frame >= EPISODE_STEPS
