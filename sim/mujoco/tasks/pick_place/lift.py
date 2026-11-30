"""从预抓取位开始的抓举任务，供 PPO 与 IK 对照共同使用。"""

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH

from .environment import FPS, PickPlace, smooth


EPISODE_STEPS = 60
LIFT_HEIGHT = 0.085
HOLD_STEPS = FPS // 2
START_BOX = ((0.421, -0.039), (0.472, 0.039))
CONDITIONS = {"nominal": (0.0, (1.0, 1.0)), "in_range": (0.012, (0.40, 1.15)),
              "stress": (0.019, (0.23, 0.39))}
ACTION_SCALE = np.array((0.008, 0.008, 0.010, 0.011))
RESIDUAL_SCALE = np.array((0.023, 0.023, 0.015, 0.010))
PREGRASP_HEIGHT, GRASP_HEIGHT, FINAL_HEIGHT = 0.072, 0.035, 0.148
OBS_SIZE = 27
MODES = ("ppo", "residual")


@dataclass(frozen=True)
class LiftStart:
    xy_m: tuple[float, float]
    xy_error_m: tuple[float, float]
    friction_scale: float


def sample_start(generator, condition="in_range"):
    error, friction = CONDITIONS[condition]
    return LiftStart(tuple(generator.uniform(*START_BOX)), tuple(generator.uniform(-error, error, 2)),
                     float(generator.uniform(*friction)))


class Lift(PickPlace):
    def __init__(self, scene):
        super().__init__(scene)
        tilt = np.deg2rad(15)
        tool_z = np.array((np.sin(tilt), 0, -np.cos(tilt)))
        tool_x = np.array((0.0, -1.0, 0.0))
        self.orientation = np.column_stack((tool_x, np.cross(tool_z, tool_x), tool_z))
        self.orientation_quat = np.empty(4)
        mujoco.mju_mat2Quat(self.orientation_quat, self.orientation.ravel())
        self.jaws = [{geom for geom in self.jaw_geoms if self.model.geom(geom).name.startswith(f"gripper_link{side}_")}
                     for side in (1, 2)]
        self.friction_geoms = np.array([self.block_geom, *sorted(self.jaw_geoms)])
        self.original_friction = self.model.geom_friction[self.friction_geoms, 0].copy()
        self.jac_position = np.zeros((3, self.model.nv))
        self.jac_rotation = np.zeros_like(self.jac_position)
        self.regularizer = np.eye(6) * 0.025**2
        self.actual_quat, self.inverse_quat, self.delta_quat = (np.empty(4) for _ in range(3))
        self.rotation_error = np.empty(3)

    def start(self, scenario, stage="pregrasp", *, guess_xy=None):
        super().reset(scenario.xy_m)
        self.guess = np.add(scenario.xy_m, scenario.xy_error_m) if guess_xy is None else np.array(guess_xy)
        self.model.geom_friction[self.friction_geoms, 0] = self.original_friction * scenario.friction_scale
        if stage == "grasped":
            self.request = np.array((*scenario.xy_m, GRASP_HEIGHT, OPEN_WIDTH))
        else:
            height = 0.047 if stage == "near" else PREGRASP_HEIGHT
            self.request = np.array((*self.guess, height, OPEN_WIDTH))
        seed = np.array((0.0, 1.7, -1.5, 1.3, 0.0, 0.0))
        self.joint_goal = self.inverse(self.request[:3], self.orientation, seed)
        self.data.qpos[self.arm_qpos] = self.joint_goal
        mujoco.mj_forward(self.model, self.data)
        self._advance()
        if stage == "grasped":
            self.request[-1] = 0.014
            for _ in range(8):
                self._advance()
        self.block_z0 = float(self.block[2])
        self.held_frames = self.best_hold = 0
        self.lifted = self.dropped = self.success = self.finished = False
        self.peak_height = self.block_z0

    @property
    def block(self):
        return self.data.body("block").xpos

    def _advance(self):
        """每个决策刷新一次偏置力补偿，再连续运行 25 个物理步。"""
        compensated = self.joint_goal + self.data.qfrc_bias[self.arm_dof] / self.kp
        self.data.ctrl[:6] = np.clip(compensated, *self.limits[:6].T)
        self.data.ctrl[-1] = self.request[-1]
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        mujoco.mj_forward(self.model, self.data)

    def _solve_goal(self):
        """以刚才的关节目标为种子做两次阻尼最小二乘迭代。"""
        scratch = self.ik_data
        scratch.qpos[:] = self.data.qpos
        for _ in range(2):
            scratch.qpos[self.arm_qpos] = self.joint_goal
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            tcp = scratch.site(self.tcp)
            mujoco.mju_mat2Quat(self.actual_quat, tcp.xmat)
            mujoco.mju_negQuat(self.inverse_quat, self.actual_quat)
            mujoco.mju_mulQuat(self.delta_quat, self.orientation_quat, self.inverse_quat)
            mujoco.mju_quat2Vel(self.rotation_error, self.delta_quat, 1.0)
            mujoco.mj_jacSite(self.model, scratch, self.jac_position, self.jac_rotation, self.tcp)
            jacobian = np.vstack((self.jac_position[:, self.arm_dof], 0.22 * self.jac_rotation[:, self.arm_dof]))
            error = np.r_[self.request[:3] - tcp.xpos, 0.22 * self.rotation_error]
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + self.regularizer, error)
            self.joint_goal = np.clip(self.joint_goal + np.clip(delta, -0.11, 0.11), *self.limits[:6].T)

    def nominal(self):
        """固定节拍的 IK 专家，XY 取复位时的带偏差定位。"""
        tick = self.frame + 1
        descend = smooth(min(tick / 10, 1))
        close = smooth(np.clip((tick - 10) / 7, 0, 1))
        raise_arm = smooth(np.clip((tick - 20) / 20, 0, 1))
        height = PREGRASP_HEIGHT + (GRASP_HEIGHT - PREGRASP_HEIGHT) * descend
        height += (FINAL_HEIGHT - GRASP_HEIGHT) * raise_arm
        return np.array((*self.guess, height, OPEN_WIDTH + (0.018 - OPEN_WIDTH) * close))

    def contacts(self):
        partners = {pair.geom2 if pair.geom1 == self.block_geom else pair.geom1
                    for pair in self.data.contact if self.block_geom in (pair.geom1, pair.geom2)}
        return np.array([bool(partners & jaw) for jaw in self.jaws])

    def proximity(self):
        grasp_point = self.block + (0, 0, 0.015)
        return np.exp(-np.linalg.norm(self.data.site_xpos[self.tcp] - grasp_point) / 0.023)

    def observation(self, mode):
        tcp = self.data.site_xpos[self.tcp]
        state = self.state()
        reference = self.nominal() if mode == "residual" else self.request
        return np.asarray(np.r_[state[:6] / 2, state[6] / OPEN_WIDTH,
                               (tcp - self.block) / 0.08, (self.request[:3] - tcp) / 0.04,
                               self.request[-1] / OPEN_WIDTH, (self.block[2] - self.block_z0) / 0.10,
                               self.data.cvel[self.model.body("block").id, 3:] / 0.5,
                               self.contacts(), self.frame / EPISODE_STEPS, self.held_frames / HOLD_STEPS,
                               (reference[:3] - self.request[:3]) / 0.04,
                               (reference[-1] - self.request[-1]) / 0.03, self.peak_height / 0.10], dtype=np.float32)

    def act(self, action, mode):
        if self.finished:
            raise RuntimeError("Call start() before stepping a completed episode")
        if mode == "ik":
            self.request = self.nominal()
        elif mode == "residual":
            self.request = self.nominal() + RESIDUAL_SCALE * np.clip(action, -1, 1)
        elif mode == "ppo":
            self.request += ACTION_SCALE * np.clip(action, -1, 1)
        else:
            raise ValueError(f"Unknown controller: {mode}")
        self.request[:2] = np.clip(self.request[:2], self.guess - 0.045, self.guess + 0.045)
        self.request[2] = np.clip(self.request[2], 0.026, 0.175)
        self.request[-1] = np.clip(self.request[-1], 0.012, 0.070)
        before_height = float(self.block[2])
        before_contact = self.contacts().mean()
        before_proximity = self.proximity()
        self._solve_goal()
        self._advance()
        self.frame += 1

        height = float(self.block[2])
        self.peak_height = max(self.peak_height, height)
        contact = self.contacts()
        qualifying = height >= LIFT_HEIGHT and contact.all()
        self.lifted |= bool(qualifying)
        self.held_frames = self.held_frames + 1 if qualifying else 0
        self.best_hold = max(self.best_hold, self.held_frames)
        self.success = self.held_frames >= HOLD_STEPS
        self.dropped |= self.lifted and height < 0.055
        warnings = bool(self.data.warning.number.any())
        self.finished = self.success or self.dropped or warnings or self.frame >= EPISODE_STEPS

        progress = (min(height, LIFT_HEIGHT) - min(before_height, LIFT_HEIGHT)) / 0.065
        airborne = np.clip((height - self.block_z0) / 0.065, 0, 1) * contact.mean()
        reward = (0.7 * (self.proximity() - before_proximity) + 0.7 * (contact.mean() - before_contact)
                  + 2 * progress + 0.35 * airborne + 0.35 * qualifying
                  + 10 * self.success - 3 * self.dropped - 0.025
                  - 0.012 * np.square(action).mean())
        return float(reward), self.finished

    def outcome(self):
        return {"success": bool(self.success), "lifted": bool(self.lifted), "dropped": bool(self.dropped),
                "peak_height_m": self.peak_height, "hold_frames": self.best_hold, "steps": self.frame,
                "warnings": self.data.warning.number.tolist()}
