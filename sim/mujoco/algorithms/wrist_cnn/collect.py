"""采集同步左右图，用几何投影和 MuJoCo 分割自动生成标签。"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import IMAGE_SIZE
from sim.mujoco.tasks.pick_place.wrist_robust import CONDITIONS, RobustWristLift, sample_robust_start


DEFAULT_RUN = DEFAULT_PICK_PLACE_RUN.parent / "piper-x-wrist-cnn"
MIN_TARGET_PIXELS = 24


def project(point, position, rotation, intrinsics):
    """MuJoCo 相机看向局部 -Z，图像行坐标向下。"""
    local = rotation.T @ (point - position)
    focal, center_u, center_v = intrinsics
    depth = -local[2]
    if depth <= 0:
        return np.array((-1.0, -1.0))
    return np.array((center_u + focal * local[0] / depth, center_v - focal * local[1] / depth))


class LabelledLift(RobustWristLift):
    def __init__(self, scene, resources):
        super().__init__(scene, resources)
        self.labels = resources.enter_context(mujoco.Renderer(self.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]))
        self.labels.enable_segmentation_rendering()
        self.samples = []

    def capture(self):
        super().capture()
        if self.elapsed_steps % 4:
            return
        point = self.block.copy()
        coordinates, visible, areas = [], [], []
        height, width = IMAGE_SIZE
        for camera in (self.left, self.right):
            position = self.data.cam_xpos[camera]
            rotation = self.data.cam_xmat[camera].reshape(3, 3)
            uv = project(point, position, rotation, self.intrinsics)
            if self.elapsed_steps < self.scenario.blackout_steps:
                area = 0
            else:
                self.labels.update_scene(self.data, camera=camera)
                objects = self.labels.render()
                area = np.count_nonzero((objects[..., 0] == self.block_geom)
                                        & (objects[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
            available = area >= MIN_TARGET_PIXELS and 0 <= uv[0] < width and 0 <= uv[1] < height
            coordinates.append(uv if available else np.zeros(2))
            visible.append(available)
            areas.append(area if available else 0)
        self.samples.append((np.stack(self.images), coordinates, visible, areas, point,
                             self.data.cam_xpos[self.left].copy(), self.data.cam_xmat[self.left].reshape(3, 3).copy(),
                             self.elapsed_steps))


def collect_split(env, count, seed, path):
    generator = np.random.default_rng(seed)
    episode_ids, conditions = [], []
    env.samples.clear()
    for index in range(count):
        condition = CONDITIONS[index % len(CONDITIONS)]
        scenario = sample_robust_start(generator, condition)
        before = len(env.samples)
        env.start(scenario, "adaptive_reobserve")
        while not env.finished:
            env.act(np.zeros(4), "visual-ik")
        if env.data.warning.number.any():
            raise RuntimeError(f"MuJoCo warning while collecting {path.stem} episode {index}")
        frames = len(env.samples) - before
        episode_ids.extend([index] * frames)
        conditions.extend([condition] * frames)
        if (index + 1) % 72 == 0:
            print(f"{path.stem}: {index + 1}/{count} episodes, {len(env.samples)} image pairs", flush=True)
    images, uv, visible, area, point, origin, rotation, steps = zip(*env.samples, strict=True)
    np.savez_compressed(path, rgb=np.asarray(images), uv=np.asarray(uv, dtype=np.float32),
                        visible=np.asarray(visible), area=np.asarray(area, dtype=np.int32),
                        world_xyz=np.asarray(point, dtype=np.float32), camera_xyz=np.asarray(origin, dtype=np.float32),
                        camera_rotation=np.asarray(rotation, dtype=np.float32), step=np.asarray(steps, dtype=np.int16),
                        episode=np.asarray(episode_ids, dtype=np.int32), condition=np.asarray(conditions),
                        intrinsics=np.asarray(env.intrinsics), baseline_m=env.baseline)
    return {"seed": seed, "episodes": count, "pairs": len(episode_ids), "visible_images": int(np.sum(visible))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--train-episodes", type=int, default=360)
    parser.add_argument("--validation-episodes", type=int, default=72)
    parser.add_argument("--test-episodes", type=int, default=72)
    parser.add_argument("--seed", type=int, default=26031)
    args = parser.parse_args()
    counts = (args.train_episodes, args.validation_episodes, args.test_episodes)
    if min(counts) < 1 or args.seed < 0:
        parser.error("episode counts must be positive and seed non-negative")
    output = args.run / "dataset"
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"image_size_hw": IMAGE_SIZE, "splits": {}}
    with ExitStack() as resources:
        env = LabelledLift(build_scene(wrist_distractor=True), resources)
        for offset, (name, count) in enumerate(zip(("train", "validation", "test"), counts, strict=True)):
            manifest["splits"][name] = collect_split(env, count, args.seed + offset, output / f"{name}.npz")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
