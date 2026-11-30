# 从工作区的 Xacro 和网格生成 MuJoCo 场景，并提供查看器入口。
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh

from sim.mujoco.paths import ROOT


DESCRIPTION = ROOT / "src/agx_arm_ros/src/agx_arm_description"
URDF = DESCRIPTION / "agx_arm_urdf/piper_x/urdf/piper_x_with_gripper_camera_description.xacro"
OUTPUT = ROOT / "build/piper_x_mujoco"
ARM_JOINTS = tuple(f"joint{number}" for number in range(1, 7))
ARM_GAINS = ((140, 12), (190, 17), (160, 13), (50, 5), (50, 5), (32, 3))
OPEN_WIDTH = 0.06
WRIST_STEREO = ("wrist_ir_left", "wrist_ir_right")
WRIST_BASELINE_M = 0.040
WRIST_FOVY_DEG = 50
READY_ANGLES = (-0.02, 0.79, -0.86, 0.85, -0.19, -0.04)
TRAY_CENTER = (0.41, 0.18)
TRAY_HALF_SIZE = (0.072, 0.057)
XACRO = "{http://www.ros.org/wiki/xacro}"


def numbers(values):
    return " ".join(f"{value:.12g}" for value in values)


def write_generated(path, text):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


def description_elements(path):
    # 这里只展开本机械臂描述用到的 include，逐层产出连杆、关节和材质。
    for element in ET.parse(path).getroot():
        if element.tag == f"{XACRO}include":
            prefix = "$(find agx_arm_description)/"
            filename = element.attrib["filename"]
            if not filename.startswith(prefix):
                raise ValueError(f"Unsupported include: {filename}")
            yield from description_elements(DESCRIPTION / filename.removeprefix(prefix))
        elif element.tag in {"material", "link", "joint"}:
            yield element
        else:
            raise ValueError(f"Unsupported element in {path.name}: {element.tag}")


def pose(element):
    origin = element.find("origin")
    if origin is None:
        return {}
    return {"pos": origin.get("xyz", "0 0 0"), "euler": origin.get("rpy", "0 0 0")}


def add_geometry(body, geometry, attributes, assets, meshes):
    # 同一网格和缩放只注册一次。MJCF 的盒子尺寸与圆柱高度使用半尺寸。
    shape = geometry.find("geometry")[0]
    if shape.tag == "mesh":
        prefix = "package://agx_arm_description/"
        filename = shape.attrib["filename"]
        if not filename.startswith(prefix):
            raise ValueError(f"Unsupported mesh: {filename}")
        source = DESCRIPTION / filename.removeprefix(prefix)
        scale = shape.get("scale", "1 1 1")
        key = (source, scale)
        if key not in meshes:
            name = f"mesh_{len(meshes)}_{source.stem}"
            target = source
            if source.suffix == ".dae":
                target = OUTPUT / f"{name}.obj"
                obj = trimesh.load_scene(source).to_mesh().export(file_type="obj")
                write_generated(target, obj)
            meshes[key] = name
            ET.SubElement(assets, "mesh", name=name, file=str(target), scale=scale)
        parameters = {"type": "mesh", "mesh": meshes[key]}
    elif shape.tag == "box":
        parameters = {"type": "box", "size": numbers(float(value) / 2 for value in shape.attrib["size"].split())}
    elif shape.tag == "cylinder":
        parameters = {"type": "cylinder", "size": f"{shape.attrib['radius']} {float(shape.attrib['length']) / 2}"}
    else:
        raise ValueError(f"Unsupported geometry: {shape.tag}")
    ET.SubElement(body, "geom", **parameters, **pose(geometry), **attributes)


def add_link(parent, link, joint, assets, meshes, materials):
    name = link.attrib["name"]
    body = ET.SubElement(parent, "body", name=name, **(pose(joint) if joint is not None else {}))
    inertial = link.find("inertial")
    if inertial is not None:
        # URDF 惯量写在惯性坐标系中。旋转到连杆坐标系后再写入 fullinertia。
        inertia = inertial.find("inertia").attrib
        attributes = pose(inertial)
        angles = np.fromstring(attributes.pop("euler", "0 0 0"), sep=" ")
        mass = inertial.find("mass").attrib["value"]
        xx, yy, zz, xy, xz, yz = (float(inertia[key]) for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
        quat = np.empty(4)
        matrix = np.empty(9)
        mujoco.mju_euler2Quat(quat, angles, "XYZ")
        mujoco.mju_quat2Mat(matrix, quat)
        rotation = matrix.reshape(3, 3)
        tensor = rotation @ np.array(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))) @ rotation.T
        values = tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]
        ET.SubElement(body, "inertial", mass=mass, fullinertia=numbers(values), **attributes)
    if joint is not None and joint.attrib["type"] != "fixed":
        joint_type = {"revolute": "hinge", "prismatic": "slide"}[joint.attrib["type"]]
        limit = joint.find("limit").attrib
        ET.SubElement(body, "joint", name=joint.attrib["name"], type=joint_type,
                      axis=joint.find("axis").attrib["xyz"], range=f"{limit['lower']} {limit['upper']}")
    # visual 用于渲染，collision 参与接触。指尖另加近似接触垫。
    for index, visual in enumerate(link.findall("visual")):
        material = visual.find("material")
        fallback = "0.66 0.69 0.72 1" if name.startswith("link") else "0.23 0.25 0.28 1"
        rgba = materials.get(material.get("name"), fallback) if material is not None else fallback
        add_geometry(body, visual, {"name": f"{name}_visual_{index}", "rgba": rgba, "group": "2",
                                    "contype": "0", "conaffinity": "0"}, assets, meshes)
    for index, collision in enumerate(link.findall("collision")):
        properties = {"name": f"{name}_collision_{index}", "group": "3",
                      "rgba": "0.08 0.70 0.50 0.35", "friction": "0.8 0.01 0.001"}
        if name in ("gripper_link1", "gripper_link2"):
            properties.update(condim="4", friction="1.1 0.025 0.001")
        add_geometry(body, collision, properties, assets, meshes)
    if name in ("gripper_link1", "gripper_link2"):
        ET.SubElement(body, "geom", name=f"{name}_pad", type="box", group="3", pos="0 -0.017 -0.001",
                      size="0.021 0.015 0.003", friction="1.15 0.020 0.001", condim="4", priority="1",
                      rgba="0.08 0.70 0.50 0.35")
    return body


def build_scene(*, wrist_distractor=False, table_goal=False):
    # 台面为 z=0，料盒固定，方块的 freejoint 允许 MuJoCo 模拟滑动和掉落。
    OUTPUT.mkdir(parents=True, exist_ok=True)
    elements = list(description_elements(URDF))
    links = {item.attrib["name"]: item for item in elements if item.tag == "link"}
    joints = {item.attrib["name"]: item for item in elements if item.tag == "joint"}
    materials = {item.attrib["name"]: item.find("color").attrib["rgba"]
                 for item in elements if item.tag == "material" and item.find("color") is not None}
    model = ET.Element("mujoco", model="PiPER X | AgxGripper | DaBai DC1")
    ET.SubElement(model, "compiler", angle="radian", eulerseq="XYZ", inertiafromgeom="auto")
    ET.SubElement(model, "option", timestep="0.002", integrator="implicitfast", gravity="0 0 -9.81", cone="elliptic")
    ET.SubElement(model, "statistic", center="0.24 0 0.24", extent="0.81")
    visual = ET.SubElement(model, "visual")
    ET.SubElement(visual, "global", azimuth="130", elevation="-22", offwidth="1024", offheight="768")
    ET.SubElement(visual, "headlight", ambient="0.34 0.34 0.34", diffuse="0.62 0.62 0.62", specular="0.15 0.15 0.15")
    assets = ET.SubElement(model, "asset")
    ET.SubElement(assets, "texture", name="bench", type="2d", builtin="checker", width="256", height="256",
                  rgb1="0.22 0.26 0.29", rgb2="0.26 0.30 0.33")
    ET.SubElement(assets, "material", name="bench", texture="bench", texrepeat="7 6")
    world = ET.SubElement(model, "worldbody")
    ET.SubElement(world, "light", directional="true", pos="0 -0.4 1.8", dir="-0.25 0.35 -1")
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -0.64", size="2 2 0.1", rgba="0.15 0.16 0.18 1")
    ET.SubElement(world, "geom", name="table", type="box", pos="0.24 0 -0.03", size="0.56 0.42 0.03", material="bench")
    ET.SubElement(world, "geom", name="table_stand", type="box", pos="0.24 0 -0.345",
                  size="0.45 0.32 0.285", rgba="0.18 0.20 0.22 1")
    tray = ET.SubElement(world, "body", name="tray", pos=numbers((*TRAY_CENTER, 0)))
    half_x, half_y = TRAY_HALF_SIZE
    tray_color = "0.10 0.43 0.48 1"
    ET.SubElement(tray, "geom", name="tray_floor", type="box", pos="0 0 0.004",
                  size=numbers((half_x + 0.006, half_y + 0.006, 0.004)), rgba=tray_color)
    for side in (-1, 1):
        ET.SubElement(tray, "geom", name=f"tray_x_{side}", type="box",
                      pos=numbers((side * (half_x + 0.003), 0, 0.023)),
                      size=numbers((0.003, half_y + 0.006, 0.015)), rgba=tray_color)
        ET.SubElement(tray, "geom", name=f"tray_y_{side}", type="box",
                      pos=numbers((0, side * (half_y + 0.003), 0.023)),
                      size=numbers((half_x, 0.003, 0.015)), rgba=tray_color)
    if table_goal:
        world.remove(tray)
        ET.SubElement(world, "site", name="place_goal", type="cylinder", pos="0.44 0 0.001",
                      size="0.025 0.001", rgba="0.13 0.78 0.79 0.72")
    cube = ET.SubElement(world, "body", name="block", pos="0.44 0 0.022")
    ET.SubElement(cube, "freejoint", name="block_free")
    ET.SubElement(cube, "geom", name="block_geom", type="box", size="0.02 0.02 0.02", mass="0.025",
                  rgba="0.96 0.39 0.13 1")
    if wrist_distractor:
        ET.SubElement(world, "geom", name="wrist_distractor", type="box", pos="0.4 0 0.01",
                      size="0.014 0.014 0.01", rgba="0.96 0.39 0.13 0", contype="0", conaffinity="0")
    ET.SubElement(world, "camera", name="overview", pos="1.09 -1.23 0.86", xyaxes="0.811 0.585 0 -0.204 0.283 0.937", fovy="39")

    meshes = {}
    bodies = {}

    # 按 URDF 的父子关节把连杆嵌套为 MJCF body 树。
    def add_branch(parent, name, joint=None):
        body = add_link(parent, links[name], joint, assets, meshes, materials)
        bodies[name] = body
        for child_joint in joints.values():
            if child_joint.attrib["name"] != "gripper" and child_joint.find("parent").attrib["link"] == name:
                add_branch(body, child_joint.find("child").attrib["link"], child_joint)

    add_branch(world, "base_link")
    # TCP 是 IK 的参考点。腕部相机随光学坐标系移动，视场角取仿真近似值。
    ET.SubElement(bodies["flange_link"], "site", name="tcp", pos="0 0 0.1425", size="0.005", rgba="0.3 1 0.4 1", group="3")
    ET.SubElement(bodies["wrist_camera_color_optical_frame"], "camera", name="wrist_rgb", quat="0 1 0 0",
                  fovy=str(WRIST_FOVY_DEG))
    for camera, lateral in zip(WRIST_STEREO, (-WRIST_BASELINE_M / 2, WRIST_BASELINE_M / 2), strict=True):
        ET.SubElement(bodies["camera_link"], "camera", name=camera, pos=numbers((0, lateral, 0)),
                      xyaxes="0 -1 0 0 0 1", fovy=str(WRIST_FOVY_DEG))

    contact = ET.SubElement(model, "contact")
    for body1, body2 in (("base_link", "link1"), ("gripper_link1", "gripper_link2"),
                        ("gripper_link1", "gripper_base"), ("gripper_link2", "gripper_base")):
        ET.SubElement(contact, "exclude", body1=body1, body2=body2)
    # 两侧指头等幅反向运动，用虚拟肌腱表示总开口 q1-q2 并接收宽度目标。
    equality = ET.SubElement(model, "equality")
    ET.SubElement(equality, "joint", joint1="gripper_joint2", joint2="gripper_joint1", polycoef="0 -1 0 0 0")
    tendon = ET.SubElement(ET.SubElement(model, "tendon"), "fixed", name="jaw_width")
    ET.SubElement(tendon, "joint", joint="gripper_joint1", coef="1")
    ET.SubElement(tendon, "joint", joint="gripper_joint2", coef="-1")

    # 位置范围和力限值来自 URDF。位置环增益、阻尼和接触摩擦采用仿真参数。
    actuator = ET.SubElement(model, "actuator")
    for name, (kp, kv) in zip(ARM_JOINTS, ARM_GAINS, strict=True):
        limit = joints[name].find("limit").attrib
        ET.SubElement(actuator, "position", name=name, joint=name, kp=str(kp), kv=str(kv),
                      ctrlrange=f"{limit['lower']} {limit['upper']}", forcerange=f"-{limit['effort']} {limit['effort']}")
    jaw_limit = joints["gripper"].find("limit").attrib
    ET.SubElement(actuator, "position", name="gripper_width", tendon="jaw_width", kp="280", kv="8",
                  ctrlrange=f"{jaw_limit['lower']} {jaw_limit['upper']}", forcerange=f"-{jaw_limit['effort']} {jaw_limit['effort']}")

    # 先编译以取得各关节在 qpos 中的地址，再把就绪姿态存成 reset 用的关键帧。
    initial_model = mujoco.MjModel.from_xml_string(ET.tostring(model, encoding="unicode"))
    ready = initial_model.qpos0.copy()
    for name, angle in zip(ARM_JOINTS, READY_ANGLES, strict=True):
        ready[initial_model.joint(name).qposadr[0]] = angle
    ready[initial_model.joint("gripper_joint1").qposadr[0]] = OPEN_WIDTH / 2
    ready[initial_model.joint("gripper_joint2").qposadr[0]] = -OPEN_WIDTH / 2
    ET.SubElement(ET.SubElement(model, "keyframe"), "key", name="ready", qpos=numbers(ready),
                  ctrl=numbers((*READY_ANGLES, OPEN_WIDTH)))
    ET.indent(model)
    variant = ("_wrist_robust" if wrist_distractor else "") + ("_table_goal" if table_goal else "")
    scene = OUTPUT / f"scene{variant}.xml"
    xml = ET.tostring(model, encoding="unicode")
    mujoco.MjModel.from_xml_string(xml)
    write_generated(scene, xml)
    return scene


def main():
    parser = argparse.ArgumentParser(description="Build and open the PiPER X MuJoCo scene.")
    parser.add_argument("--build-only", action="store_true", help="Generate and validate MJCF without opening a window.")
    args = parser.parse_args()
    scene = build_scene()
    model = mujoco.MjModel.from_xml_path(str(scene))
    print(scene, flush=True)
    if not args.build_only:
        from mujoco import viewer

        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
        mujoco.mj_forward(model, data)
        viewer.launch(model, data, show_left_ui=True, show_right_ui=True)


if __name__ == "__main__":
    main()
