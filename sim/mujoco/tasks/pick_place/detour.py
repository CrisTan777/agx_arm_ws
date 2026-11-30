"""PiPER X 抓放变体。夹持方块从立柱的两侧绕行。"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sim.mujoco.robots.piper_x import build_scene, numbers, write_generated

from .environment import PickPlace, expert_plan


POST_XY = (0.419, 0.092)
POST_RADIUS = 0.014
POST_HEIGHT = 0.128
ROUTES = {"inner": -0.084, "outer": 0.115}
START_BOX = ((0.430, -0.034), (0.449, -0.022))


def build_detour_scene():
    scene = build_scene()
    tree = ET.parse(scene)
    world = tree.find("worldbody")
    ET.SubElement(world, "geom", name="detour_post", type="cylinder",
                  pos=numbers((*POST_XY, POST_HEIGHT / 2)), size=numbers((POST_RADIUS, POST_HEIGHT / 2)),
                  rgba="0.48 0.55 0.85 1")
    ET.indent(tree)
    output = scene.with_name("scene_detour.xml")
    write_generated(output, ET.tostring(tree.getroot(), encoding="unicode"))
    return output


class DetourPickPlace(PickPlace):
    """碰撞和越过立柱中线是独立于抓起、放置的评估量。"""

    def __init__(self):
        super().__init__(build_detour_scene())
        self.post_id = self.model.geom("detour_post").id

    def reset(self, xy):
        super().reset(xy)
        self.post_contact = False
        self.crossing_x = None

    def step(self, target):
        before = self.data.body("block").xpos.copy()
        self.post_contact |= super().step(target, track_geom=self.post_id)
        after = self.data.body("block").xpos
        if self.crossing_x is None and before[1] < POST_XY[1] <= after[1]:
            fraction = (POST_XY[1] - before[1]) / (after[1] - before[1])
            self.crossing_x = float(before[0] + fraction * (after[0] - before[0]))

    def result(self):
        result = super().result()
        route = None
        if self.crossing_x is not None:
            clearance = self.crossing_x - POST_XY[0]
            if abs(clearance) >= POST_RADIUS + 0.02:
                route = "inner" if clearance < 0 else "outer"
        return {**result, "placed": result["success"], "route": route, "crossing_x_m": self.crossing_x,
                "post_contact": self.post_contact,
                "success": result["success"] and route is not None and not self.post_contact}


def detour_expert(env, route):
    return expert_plan(env, transfer_offset=ROUTES[route])
