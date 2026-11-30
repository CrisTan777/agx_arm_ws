"""双物体、双放置区的语言抓放任务，复用 PiPER X 的 IK 与接触仿真。"""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH, build_scene, numbers, write_generated

from .environment import smooth
from .lift import GRASP_HEIGHT, Lift


COLORS = ("红", "蓝")
DESTINATIONS = ("左", "右")
COMMANDS = tuple(f"把{color}色方块放到{side}区" for color in COLORS for side in DESTINATIONS)
GOALS = np.array(((0.435, 0.123), (0.435, -0.123)))
GOAL_RADIUS = 0.031
IMAGE_SIDE = 80
CAMERA = "instruction_overhead"
CONTROL_REPEATS = 2
FPS = 10
PHASES = (("approach", 7), ("descend", 7), ("close", 7), ("lift", 8), ("carry", 11),
          ("lower", 8), ("open", 6), ("retreat", 7), ("settle", 6))
HORIZON = sum(length for _, length in PHASES)
HOME = np.array((0.365, 0.0, 0.150, OPEN_WIDTH))
COMMAND_LOW = np.array((0.35, -0.157, 0.030, 0.012))
COMMAND_HIGH = np.array((0.49, 0.157, 0.171, OPEN_WIDTH))


@dataclass(frozen=True)
class Layout:
    red_xy: tuple[float, float]
    blue_xy: tuple[float, float]


def encode_instruction(text):
    """将受控中文短句编码为颜色与放置区两个索引。"""
    text = "".join(text.split()).rstrip("。.!！")
    if text not in COMMANDS:
        raise ValueError(f"指令可选 {'、'.join(COMMANDS)}")
    return divmod(COMMANDS.index(text), len(DESTINATIONS))


def sample_layouts(seed, count):
    """每两个场景交换一次颜色侧别，并独立扰动两个物体的位置。"""
    generator = np.random.default_rng(seed)
    sides = np.resize(generator.permutation((0, 1)), count)
    generator.shuffle(sides)
    layouts = []
    for red_side in sides:
        positions = np.array(((0.442, 0.055), (0.442, -0.055)))
        positions += generator.uniform((-0.015, -0.012), (0.015, 0.012), size=(2, 2))
        layouts.append(Layout(tuple(positions[red_side]), tuple(positions[1 - red_side])))
    return layouts


def build_instruction_scene():
    scene = build_scene(table_goal=True)
    tree = ET.parse(scene)
    world = tree.find("worldbody")
    world.remove(world.find("site[@name='place_goal']"))
    red = world.find("body[@name='block']/geom")
    red.set("rgba", "0.89 0.10 0.13 1")
    blue = ET.SubElement(world, "body", name="blue_block", pos="0.44 -0.055 0.022")
    ET.SubElement(blue, "freejoint", name="blue_free")
    ET.SubElement(blue, "geom", {**red.attrib, "name": "blue_geom", "rgba": "0.09 0.29 0.96 1"})
    for side, goal in enumerate(GOALS):
        ET.SubElement(world, "site", name=f"instruction_goal_{side}", type="cylinder", pos=numbers((*goal, .001)),
                      size=numbers((GOAL_RADIUS, .001)), rgba="0.19 0.77 0.60 0.72")
    ET.SubElement(world, "camera", name=CAMERA, pos="0.448 0 0.52", xyaxes="0 -1 0 1 0 0", fovy="42")
    output = scene.with_name("scene_instruction.xml")
    write_generated(output, ET.tostring(tree.getroot(), encoding="unicode"))
    return output


class InstructionPickPlace(Lift):
    def __init__(self):
        super().__init__(build_instruction_scene())
        self.blue_qpos = self.model.joint("blue_free").qposadr.item()
        self.objects = tuple(self.model.body(name).id for name in ("block", "blue_block"))
        self.object_geoms = (self.block_geom, self.model.geom("blue_geom").id)
        self.home_joints = self.inverse(HOME[:3], self.orientation, np.array((0., 1.7, -1.5, 1.3, 0., 0.)))

    def start(self, layout):
        """四条指令共用同一复位，不从目标颜色获取机械臂初始位置。"""
        self.reset(layout.red_xy)
        self.data.qpos[self.blue_qpos:self.blue_qpos + 2] = layout.blue_xy
        self.data.qpos[self.arm_qpos] = self.home_joints
        self.joint_goal = self.home_joints.copy()
        self.request = HOME.copy()
        mujoco.mj_forward(self.model, self.data)
        for _ in range(5):
            self._advance()
        self.grasped = np.zeros((len(COLORS),), dtype=bool)
        self.goal_streak = np.zeros((len(COLORS), len(GOALS)), dtype=int)

    @property
    def positions(self):
        return self.data.xpos[list(self.objects)]

    def observation(self):
        """只读关节位置、夹爪实际开口和从复位开始的进度。"""
        state = self.state()
        return np.r_[state[:6] / np.pi, state[6] / OPEN_WIDTH, self.frame / HORIZON].astype(np.float32)

    def act(self, command):
        self.request[:] = np.clip(command, COMMAND_LOW, COMMAND_HIGH)
        for _ in range(CONTROL_REPEATS):
            self._solve_goal()
            self._advance()
        self.frame += 1
        self.track_objects()

    def track_objects(self):
        """按双指接触和高度检测真实抓起，再按释放后的连续静止帧计入区。"""
        positions = self.positions
        contacts = [{pair.geom2 if pair.geom1 == geom else pair.geom1 for pair in self.data.contact
                     if geom in (pair.geom1, pair.geom2)} for geom in self.object_geoms]
        held = np.array([all(neighbors & jaw for jaw in self.jaws) for neighbors in contacts])
        self.grasped |= held & (positions[:, 2] > .07)
        touching = np.array([bool(neighbors & self.jaw_geoms) for neighbors in contacts])
        resting = (positions[:, 2] > .015) & (positions[:, 2] < .029) & ~touching
        resting &= np.linalg.norm(self.data.cvel[list(self.objects)], axis=1) < .075
        inside = np.linalg.norm(positions[:, None, :2] - GOALS, axis=-1) <= GOAL_RADIUS
        self.goal_streak = np.where(resting[:, None] & inside, self.goal_streak + 1, 0)

    def outcome(self, color, side):
        warnings = self.data.warning.number.tolist()
        selected = bool(self.grasped[color])
        wrong = bool(self.grasped[1 - color])
        placed = self.grasped[:, None] & (self.goal_streak >= 3)
        return {"picked_target": selected, "picked_other": wrong, "placed_target": bool(placed[color, side]),
                "placed_other_zone": bool(placed[color, 1 - side]), "grasped": self.grasped.tolist(),
                "placed": placed.tolist(), "positions": self.positions.tolist(), "warnings": warnings,
                "success": bool(selected and not wrong and placed[color, side] and not any(warnings))}


def expert_plan(start_positions, color, side):
    """专家使用复位后的真值，生成光滑的绝对 TCP 位置与夹爪开口轨迹。"""
    source = start_positions[color, :2]
    goal = GOALS[side]
    high, grasp, release, closed = .150, GRASP_HEIGHT, .039, .016
    waypoints = ((*source, high, OPEN_WIDTH), (*source, grasp, OPEN_WIDTH), (*source, grasp, closed),
                 (*source, high, closed), (*goal, high, closed), (*goal, release, closed),
                 (*goal, release, OPEN_WIDTH), (*goal, high, OPEN_WIDTH), (*goal, high, OPEN_WIDTH))
    current = HOME
    commands = []
    for goal, (_, length) in zip(waypoints, PHASES, strict=True):
        destination = np.array(goal)
        weight = smooth(np.arange(1, length + 1) / length)[:, None]
        commands.append(current + weight * (destination - current))
        current = destination
    return np.concatenate(commands).astype(np.float32)
