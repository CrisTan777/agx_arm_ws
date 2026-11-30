"""俯视语言抓放任务，物体实例的尺寸、质量和朝向在复位时指定。"""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH, numbers, write_generated

from .environment import smooth
from .instruction import COLORS, CONTROL_REPEATS, DESTINATIONS, HOME, PHASES, build_instruction_scene
from .lift import Lift


COMMANDS = tuple(f"把{color}色物体放到{side}区" for color in COLORS for side in DESTINATIONS)
GOALS = np.array(((.400, .128), (.400, -.128)))
GOAL_RADIUS = .038
CAMERA = "instruction_overhead"
IMAGE_SIDE = 160
TCP_HEIGHT_OFFSET = .007


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    kind: str
    length: float
    width: float
    height: float


CATALOG = {
    "train": (ObjectSpec("box_a", "box", .047, .027, .039), ObjectSpec("box_b", "box", .061, .031, .047),
              ObjectSpec("box_c", "box", .069, .036, .034), ObjectSpec("box_d", "box", .055, .024, .042),
              ObjectSpec("cyl_a", "cylinder", .032, .032, .037), ObjectSpec("cyl_b", "cylinder", .043, .043, .047)),
    "validation": (ObjectSpec("box_val", "box", .058, .029, .039),
                   ObjectSpec("cyl_val", "cylinder", .038, .038, .041)),
    "unseen": (ObjectSpec("long_box", "box", .073, .023, .044), ObjectSpec("wide_box", "box", .064, .039, .039),
               ObjectSpec("tall_box", "box", .050, .028, .053), ObjectSpec("round_tin", "cylinder", .046, .046, .033)),
}
SPLIT_SEEDS = {"train": 41811, "validation": 41812, "seen": 41813, "unseen": 41814}


@dataclass(frozen=True)
class Scene:
    objects: tuple[ObjectSpec, ObjectSpec]
    xy: tuple[tuple[float, float], tuple[float, float]]
    yaws: tuple[float, float]


@dataclass(frozen=True)
class GraspPose:
    """基座系 TCP 位置、桌面内转角与预计接触宽度，单位为米和弧度。"""

    x: float
    y: float
    z: float
    yaw: float
    span: float


def encode_instruction(text):
    text = "".join(text.split()).rstrip("。.!！")
    if text not in COMMANDS:
        raise ValueError(f"可用指令包括 {'、'.join(COMMANDS)}")
    return divmod(COMMANDS.index(text), len(DESTINATIONS))


def make_scenes(split, count):
    """每个实例在两种颜色上出现同样多次，并平衡颜色侧别。"""
    specs = CATALOG["train" if split == "seen" else split]
    if count < 2 * len(specs) or count % (2 * len(specs)):
        raise ValueError(f"{split} 布局数须为 {2 * len(specs)} 的正整数倍")
    rng = np.random.default_rng(SPLIT_SEEDS[split])
    offsets = rng.permutation(np.arange(1, len(specs)))
    sides = np.tile((1., -1.), count // (2 * len(specs)))
    scenes = []
    for index, red in enumerate(specs):
        blue = specs[(index + offsets[0]) % len(specs)]
        for sign in rng.permutation(sides):
            centers = np.array(((.461, sign * .060), (.461, -sign * .060)))
            centers += rng.uniform((-.011, -.006), (.011, .006), size=(2, 2))
            yaws = rng.uniform(-np.deg2rad(68), np.deg2rad(68), size=2)
            scenes.append(Scene((red, blue), tuple(map(tuple, centers)), tuple(yaws)))
    return scenes


def build_scene(specs):
    base = build_instruction_scene()
    root = ET.parse(base).getroot()
    world = root.find("worldbody")
    for spec, name in zip(specs, ("block", "blue_block"), strict=True):
        geom = world.find(f"body[@name='{name}']/geom")
        geom.set("type", spec.kind)
        dims = (spec.width, spec.height) if spec.kind == "cylinder" else (spec.length, spec.width, spec.height)
        geom.set("size", numbers(np.asarray(dims) / 2))
        area = np.pi * (spec.width / 2)**2 if spec.kind == "cylinder" else spec.length * spec.width
        geom.set("mass", f"{460 * area * spec.height:.7f}")
        geom.set("friction", "0.85 0.01 0.001")
    for side, goal in enumerate(GOALS):
        site = world.find(f"site[@name='instruction_goal_{side}']")
        site.set("pos", numbers((*goal, .001)))
        site.set("size", numbers((GOAL_RADIUS, .001)))
    path = base.with_name(f"scene_grasp_{specs[0].name}_{specs[1].name}.xml")
    write_generated(path, ET.tostring(root, encoding="unicode"))
    return path


def wrap_yaw(angle):
    """平行夹爪旋转 180° 得到等价闭合轴。"""
    return (angle + np.pi / 2) % np.pi - np.pi / 2


class ObjectGrasp(Lift):
    def __init__(self, specs):
        super().__init__(build_scene(specs))
        self.specs = specs
        self.base_orientation = self.orientation.copy()
        self.home_joints = self.inverse(HOME[:3], self.base_orientation, np.array((0., 1.7, -1.5, 1.3, 0., 0.)))
        self.object_ids = [self.model.body(name).id for name in ("block", "blue_block")]
        self.object_geoms = [self.block_geom, self.model.geom("blue_geom").id]
        self.object_qpos = [self.block_qpos, self.model.joint("blue_free").qposadr.item()]
        self.heights = np.asarray([spec.height for spec in specs])

    def start(self, scene):
        self.reset(scene.xy[0])
        for address, xy, yaw, height in zip(self.object_qpos, scene.xy, scene.yaws, self.heights, strict=True):
            self.data.qpos[address:address + 7] = (*xy, height / 2 + .001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        self.data.qpos[self.arm_qpos] = self.home_joints
        self.joint_goal = self.home_joints.copy()
        self.request = HOME.copy()
        mujoco.mj_forward(self.model, self.data)
        for _ in range(5):
            self._advance()
        self.grasped = np.zeros(2, dtype=bool)
        self.peak_z = self.data.xpos[self.object_ids, 2].copy()
        self.goal_streak = np.zeros((2, len(GOALS)), dtype=int)

    def oracle(self, color):
        """此分支使用真实物体姿态和几何，只用于标签及仿真诊断。"""
        spec = self.specs[color]
        body = self.data.body(self.object_ids[color])
        rotation = body.xmat.reshape(3, 3)
        yaw = wrap_yaw(np.arctan2(rotation[1, 0], rotation[0, 0])) if spec.kind == "box" else 0.
        return GraspPose(*body.xpos[:2], spec.height / 2 + TCP_HEIGHT_OFFSET, yaw, spec.width)

    def act(self, command):
        target_yaw = command[4]
        cosine, sine = np.cos(target_yaw), np.sin(target_yaw)
        rotation = np.array(((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1)))
        mujoco.mju_mat2Quat(self.orientation_quat, (rotation @ self.base_orientation).ravel())
        self.request[:] = command[:4]
        for _ in range(CONTROL_REPEATS):
            self._solve_goal()
            self._advance()
        self.frame += 1
        self.track()

    def track(self):
        """用双指接触与实际抬升判定抓取，用连续静止帧判定释放。"""
        touching = [set() for _ in self.object_ids]
        for contact in self.data.contact:
            for index, geom in enumerate(self.object_geoms):
                if contact.geom1 == geom:
                    touching[index].add(contact.geom2)
                if contact.geom2 == geom:
                    touching[index].add(contact.geom1)
        positions = self.data.xpos[self.object_ids]
        self.peak_z = np.maximum(self.peak_z, positions[:, 2])
        held = [all(neighbors & jaw for jaw in self.jaws) for neighbors in touching]
        self.grasped |= np.asarray(held) & (positions[:, 2] > self.heights / 2 + .05)
        released = np.asarray([not (neighbors & self.jaw_geoms) for neighbors in touching])
        upright = self.data.xmat[self.object_ids, 8] > .85
        stable = np.linalg.norm(self.data.cvel[self.object_ids], axis=1) < .075
        on_table = np.abs(positions[:, 2] - self.heights / 2) < .009
        in_zone = np.linalg.norm(positions[:, None, :2] - GOALS, axis=-1) <= GOAL_RADIUS
        self.goal_streak = np.where((released & upright & stable & on_table)[:, None] & in_zone, self.goal_streak + 1, 0)

    def outcome(self, color, side):
        placed = self.grasped[:, None] & (self.goal_streak >= 3)
        warnings = self.data.warning.number.tolist()
        return {"picked": bool(self.grasped[color]), "picked_other": bool(self.grasped[1 - color]),
                "placed": bool(placed[color, side]), "placed_wrong_zone": bool(placed[color, 1 - side]),
                "success": bool(placed[color, side] and not self.grasped[1 - color] and not any(warnings)),
                "peak_z_m": self.peak_z.tolist(), "final_xyz_m": self.data.xpos[self.object_ids].tolist(),
                "warnings": warnings}


def grasp_plan(pose, side):
    """把 5 个抓取参数变成每步的 TCP XYZ、开口与转角。"""
    high, release = .150, pose.z + .006
    opened = np.clip(pose.span + .018, .036, OPEN_WIDTH)
    closed = np.clip(pose.span - .017, .008, .036)
    source, goal = (pose.x, pose.y), GOALS[side]
    waypoints = ((*source, high, opened), (*source, pose.z, opened), (*source, pose.z, closed),
                 (*source, high, closed), (*goal, high, closed), (*goal, release, closed),
                 (*goal, release, OPEN_WIDTH), (*goal, high, OPEN_WIDTH), (*goal, high, OPEN_WIDTH))
    current = np.r_[HOME, 0.]
    commands = []
    for waypoint, (_, length) in zip(waypoints, PHASES, strict=True):
        target = np.r_[waypoint, pose.yaw]
        weight = smooth(np.arange(1, length + 1) / length)[:, None]
        commands.append(current + weight * (target - current))
        current = target
    return np.concatenate(commands)
