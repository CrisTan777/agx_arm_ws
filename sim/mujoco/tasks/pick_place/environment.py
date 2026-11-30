# 抓放环境、脚本专家与逐帧记录共用的仿真接口。
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.robots.piper_x import ARM_GAINS, ARM_JOINTS, OPEN_WIDTH, TRAY_CENTER, TRAY_HALF_SIZE, build_scene


FPS = 20
IMAGE_SIZE = (96, 128)
STAGES = (
    ("settle", 12), ("approach", 28), ("descend", 22), ("close", 16),
    ("lift", 22), ("transfer", 26), ("lower", 16), ("release", 12),
    ("retreat", 18), ("finish", 24),
)
HORIZON = sum(steps for _, steps in STAGES)
ARM_NAMES = (*ARM_JOINTS, "gripper_width")


class PickPlace:
    def __init__(self, scene):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        # IK 在独立数据上试算姿态，执行轨迹时由 self.data 推进物理状态。
        self.ik_data = mujoco.MjData(self.model)
        self.arm_qpos = [self.model.joint(name).qposadr.item() for name in ARM_JOINTS]
        self.arm_dof = [self.model.joint(name).dofadr.item() for name in ARM_JOINTS]
        self.block_qpos = self.model.joint("block_free").qposadr.item()
        self.tcp = self.model.site("tcp").id
        self.limits = self.model.actuator_ctrlrange.copy()
        self.substeps = round(1 / (FPS * self.model.opt.timestep))
        self.kp = np.array([kp for kp, _ in ARM_GAINS])
        self.jaw_geoms = {self.model.geom(f"gripper_link{index}_{suffix}").id
                          for index in (1, 2) for suffix in ("collision_0", "pad")}
        self.block_geom = self.model.geom("block_geom").id
        self.ready = self.model.key("ready").ctrl.copy()
        self.reset((0.44, 0.0))

    def reset(self, xy):
        # 机械臂恢复同一姿态，每个试次只替换方块初始平面位置。
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("ready").id)
        self.data.qpos[self.block_qpos:self.block_qpos + 2] = xy
        mujoco.mj_forward(self.model, self.data)
        self.lifted = False
        self.peak_height = 0.0
        self.in_tray_steps = 0
        self.released = False
        self.frame = 0

    def state(self):
        # 实测状态共 7 个数，前六项是关节角（rad），末项是总开口（m）。
        return np.array([*self.data.qpos[self.arm_qpos], self.data.ten_length.item()], dtype=np.float32)

    def step(self, target, track_geom=None):
        # 20 Hz 下连续执行 25 个 2 ms 物理步。偏置力除以 kp，折算为位置目标补偿量。
        command = np.clip(np.asarray(target, dtype=np.float64), *self.limits.T)
        self.data.ctrl[:] = command
        tracked_contact = False
        for _ in range(self.substeps):
            mujoco.mj_step1(self.model, self.data)
            if track_geom is not None and not tracked_contact:
                tracked_contact = any(track_geom in (pair.geom1, pair.geom2) for pair in self.data.contact)
            self.data.ctrl[:6] = np.clip(command[:6] + self.data.qfrc_bias[self.arm_dof] / self.kp,
                                        *self.limits[:6].T)
            mujoco.mj_step2(self.model, self.data)
        self.frame += 1
        block = self.data.body("block")
        center = block.xpos.copy()
        self.peak_height = max(self.peak_height, float(center[2]))
        contacts = {pair.geom2 if pair.geom1 == self.block_geom else pair.geom1
                    for pair in self.data.contact if self.block_geom in (pair.geom1, pair.geom2)}
        # 抓起和释放是跨帧事件。入盒计数要求方块连续满足边界、高度和速度条件。
        self.lifted |= center[2] > 0.085 and bool(contacts & self.jaw_geoms)
        self.released |= self.lifted and command[-1] > 0.05 and not (contacts & self.jaw_geoms)
        cube_half_size = self.model.geom_size[self.block_geom]
        projected_half_size = np.abs(block.xmat.reshape(3, 3)) @ cube_half_size
        margin = np.abs(center[:2] - TRAY_CENTER) + projected_half_size[:2]
        self.in_tray_steps = self.in_tray_steps + 1 if (
            self.released and np.all(margin < TRAY_HALF_SIZE) and 0.025 < center[2] < 0.04
            and np.linalg.norm(block.cvel) < 0.05 and not (contacts & self.jaw_geoms)
        ) else 0
        if track_geom is not None:
            return tracked_contact

    def result(self):
        return {"lifted": bool(self.lifted), "success": self.in_tray_steps >= FPS,
                "peak_height_m": round(self.peak_height, 4), "settled_frames": self.in_tray_steps,
                "block_final_xyz_m": self.data.body("block").xpos.tolist(),
                "warnings": self.data.warning.number.tolist()}

    def inverse(self, xyz, orientation, seed):
        # 阻尼最小二乘 IK。把 TCP 的平移误差与加权旋转误差合成一个 6 维误差。
        scratch = self.ik_data
        scratch.qpos[:] = self.data.qpos
        scratch.qpos[self.arm_qpos] = seed
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros_like(jac_pos)
        target_quat, actual_quat, delta_quat = (np.empty(4) for _ in range(3))
        rotation_delta = np.empty(3)
        mujoco.mju_mat2Quat(target_quat, orientation.ravel())
        for _ in range(100):
            mujoco.mj_fwdPosition(self.model, scratch)
            tcp = scratch.site(self.tcp)
            delta = xyz - tcp.xpos
            mujoco.mju_mat2Quat(actual_quat, tcp.xmat)
            mujoco.mju_negQuat(delta_quat, actual_quat)
            mujoco.mju_mulQuat(actual_quat, target_quat, delta_quat)
            mujoco.mju_quat2Vel(rotation_delta, actual_quat, 1.0)
            if np.linalg.norm(delta) < 0.00035 and np.linalg.norm(rotation_delta) < 0.003:
                return scratch.qpos[self.arm_qpos].copy()
            mujoco.mj_jacSite(self.model, scratch, jac_pos, jac_rot, self.tcp)
            jacobian = np.vstack((jac_pos[:, self.arm_dof], 0.22 * jac_rot[:, self.arm_dof]))
            error = np.r_[delta, 0.22 * rotation_delta]
            update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.025**2 * np.eye(6), error)
            scratch.qpos[self.arm_qpos] = np.clip(scratch.qpos[self.arm_qpos] + np.clip(update, -0.14, 0.14),
                                                  *self.limits[:6].T)
        raise ValueError(f"IK failed at TCP goal {xyz.round(4)}")


def smooth(fraction):
    return fraction**2 * (3 - 2 * fraction)


def expert_plan(env, transfer_offset=0.0):
    tilt = np.deg2rad(15)
    tool_z = np.array((np.sin(tilt), 0, -np.cos(tilt)))
    tool_x = np.array((0.0, -1.0, 0.0))
    orientation = np.column_stack((tool_x, np.cross(tool_z, tool_x), tool_z))
    # 专家读取方块真值，在当前起点上一次性生成整条命令。
    block_x, block_y, _ = env.data.body("block").xpos
    grasp = np.array((block_x, block_y, 0.035))
    above = grasp - 0.105 * tool_z
    place = np.array((*TRAY_CENTER, 0.073))
    above_tray = place - 0.065 * tool_z
    seed = np.array((0.0, 1.7, -1.5, 1.3, 0.0, 0.0))
    pregrasp = env.inverse(above, orientation, seed)
    close_width = 0.018
    targets = {
        "settle": (env.ready[:6], OPEN_WIDTH), "approach": (pregrasp, OPEN_WIDTH),
        "descend": (grasp, OPEN_WIDTH), "close": (grasp, close_width), "lift": (above, close_width),
        "transfer": (above_tray, close_width), "lower": (place, close_width),
        "release": (place, OPEN_WIDTH), "retreat": (above_tray, OPEN_WIDTH), "finish": (above_tray, OPEN_WIDTH),
    }
    command = env.ready[:6].copy()
    width = OPEN_WIDTH
    xyz = above
    path = []
    phases = []
    for phase, count in STAGES:
        goal, jaw_width = targets[phase]
        start, start_width = command.copy(), width
        for frame in range(1, count + 1):
            fraction = smooth(frame / count)
            # 接近阶段在关节空间插值，直线进出料位时逐点求 IK，上一步解作初值。
            if phase in ("settle", "approach"):
                command = start + fraction * (goal - start)
            elif phase in ("descend", "lift", "transfer", "lower", "retreat"):
                waypoint = xyz + fraction * (goal - xyz)
                if phase == "transfer":
                    waypoint[0] += transfer_offset * np.sin(np.pi * fraction)**2
                command = env.inverse(waypoint, orientation, command)
            width = start_width + fraction * (jaw_width - start_width)
            path.append([*command, width])
            phases.append(phase)
        if phase in ("descend", "lift", "transfer", "lower", "retreat"):
            xyz = goal
    return np.asarray(path, dtype=np.float32), np.asarray(phases)


def frames_for(env, renderer, camera):
    renderer.update_scene(env.data, camera=camera)
    return renderer.render().copy()


def execute(env, path, phases, renderer=None):
    states, images, blocks = [], [], []
    for action in path:
        # 先记录 o_t，再执行 a_t。训练时同一行的图像、状态和动作按这个约定对齐。
        states.append(env.state())
        blocks.append(env.data.body("block").xpos.copy())
        if renderer is not None:
            images.append(frames_for(env, renderer, "wrist_rgb"))
        env.step(action)
    arrays = {"state": np.asarray(states), "action": path, "block_xyz": np.asarray(blocks),
              "phase": phases, "time": np.arange(len(path), dtype=np.float32) / FPS}
    if renderer is not None:
        arrays["wrist_rgb"] = np.asarray(images)
    return arrays


def main():
    parser = argparse.ArgumentParser(description="Run a scripted tabletop pick in MuJoCo.")
    parser.add_argument("--xy", nargs=2, type=float, default=(0.44, 0.0))
    args = parser.parse_args()
    scene = build_scene()
    env = PickPlace(scene)
    env.reset(args.xy)
    path, phases = expert_plan(env)
    arrays = execute(env, path, phases)
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN / "expert_probe.npz", **arrays)
    result = env.result()
    print(json.dumps(result, indent=2))
    if not result["success"] or any(result["warnings"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
