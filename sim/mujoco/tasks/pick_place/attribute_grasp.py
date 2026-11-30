"""同色盒体的相对属性选取与抓放。"""

import numpy as np

from .instruction import DESTINATIONS
from .object_grasp import ObjectGrasp, ObjectSpec, Scene


DESCRIPTORS = ("更长", "更高")
COMMANDS = tuple(f"把{descriptor}的放到{side}区" for descriptor in DESCRIPTORS for side in DESTINATIONS)
SPLIT_SEEDS = {"train": 51811, "validation": 51812, "test": 51813}
PAIR_DIMENSIONS_MM = {
    "train": (((70, 29, 30), (51, 32, 46)), ((64, 33, 39), (53, 29, 50)),
              ((59, 27, 28), (45, 32, 42)), ((72, 31, 40), (63, 29, 54)),
              ((67, 25, 35), (57, 33, 48)), ((58, 32, 38), (48, 26, 51))),
    "validation": (((62, 28, 34), (54, 30, 44)), ((69, 33, 42), (61, 29, 52))),
    "test": (((73, 27, 37), (65, 30, 47)), ((60, 28, 31), (49, 32, 45)),
             ((65, 32, 41), (56, 27, 53)), ((71, 30, 34), (62, 32, 49))),
}


def encode_instruction(text):
    text = "".join(text.split()).rstrip("。.!！")
    if text not in COMMANDS:
        raise ValueError(f"可用指令包括 {'、'.join(COMMANDS)}")
    return divmod(COMMANDS.index(text), len(DESTINATIONS))


def make_scenes(split, count):
    """同一对盒子的一半布局把长盒放左边，另一半放右边。"""
    pairs = PAIR_DIMENSIONS_MM[split]
    unit = 2 * len(pairs)
    if count < unit or count % unit:
        raise ValueError(f"{split} 布局数须为 {unit} 的正整数倍")
    rng = np.random.default_rng(SPLIT_SEEDS[split])
    scenes = []
    for index, pair in enumerate(pairs):
        specs = tuple(ObjectSpec(f"attr_{split}_{index}_{member}", "box", *(np.array(size) / 1000))
                      for member, size in enumerate(pair))
        sides = np.tile((1., -1.), count // unit)
        for side in rng.permutation(sides):
            centers = np.array(((.464, side * .062), (.464, -side * .062)))
            centers += rng.uniform((-.008, -.005), (.008, .005), size=(2, 2))
            yaws = rng.uniform(-np.deg2rad(62), np.deg2rad(62), size=2)
            scenes.append(Scene(specs, tuple(map(tuple, centers)), tuple(yaws)))
    return scenes


def intended_objects(scene):
    """按实体尺寸标注更长、更高各自的物体编号。"""
    attributes = np.array([(spec.length, spec.height) for spec in scene.objects])
    return attributes.argmax(axis=0)


class AttributeGrasp(ObjectGrasp):
    def __init__(self, specs):
        super().__init__(specs)
        self.model.geom_rgba[self.object_geoms[0]] = self.model.geom_rgba[self.object_geoms[1]]
