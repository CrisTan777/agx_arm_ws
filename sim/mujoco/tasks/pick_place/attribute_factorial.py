"""给同色抓放任务生成长、高独立变化的四格实验场景。"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .attribute_grasp import PAIR_DIMENSIONS_MM
from .object_grasp import ObjectSpec, Scene


ASSIGNMENTS = tuple(product(range(2), repeat=2))
FAMILY_COUNTS = {"train": 24, "validation": 6, "test": 12}
FAMILY_SEEDS = {"train": 52911, "validation": 52912, "test": 52913}


@dataclass(frozen=True)
class LayoutFamily:
    """A/B 标识固定桌面槽位。同一家族只交换长或高的归属。"""

    name: str
    lengths_mm: tuple[int, int]
    heights_mm: tuple[int, int]
    widths_mm: tuple[int, int]
    xy: tuple[tuple[float, float], tuple[float, float]]
    yaws: tuple[float, float]

    def scenes(self):
        for longer, taller in ASSIGNMENTS:
            specs = []
            for slot in range(2):
                length = self.lengths_mm[int(slot == longer)] / 1000
                height = self.heights_mm[int(slot == taller)] / 1000
                width = self.widths_mm[slot] / 1000
                specs.append(ObjectSpec(f"{self.name}_{slot}", "box", length=length, width=width, height=height))
            yield Scene(tuple(specs), self.xy, self.yaws)


def make_families():
    """先创建固定的完整划分，测试时可取前缀而不改变已采样的布局。"""
    used_sizes = {(length, height, width) for pairs in PAIR_DIMENSIONS_MM.values() for pair in pairs
                  for length, width, height in pair}
    splits = {}
    for split, count in FAMILY_COUNTS.items():
        rng = np.random.default_rng(FAMILY_SEEDS[split])
        families = []
        while len(families) < count:
            lengths = (int(rng.integers(50, 59)), int(rng.integers(65, 75)))
            heights = (int(rng.integers(24, 30)), int(rng.integers(36, 45)))
            widths = tuple(map(int, rng.choice(np.arange(27, 37), size=2, replace=False)))
            sizes = set(product(lengths, heights, widths))
            if sizes & used_sizes:
                continue
            used_sizes.update(sizes)
            side = rng.choice((1., -1.))
            xy = np.array(((.464, side * .062), (.464, -side * .062)))
            xy += rng.uniform((-.008, -.005), (.008, .005), size=(2, 2))
            yaws = rng.uniform(-np.deg2rad(62), np.deg2rad(62), size=2)
            name = f"factorial_{split}_{len(families):02d}"
            families.append(LayoutFamily(name, lengths, heights, widths,
                                         tuple(tuple(map(float, center)) for center in xy), tuple(map(float, yaws))))
        splits[split] = families
    return splits
