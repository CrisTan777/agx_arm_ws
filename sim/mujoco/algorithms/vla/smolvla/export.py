"""将四指令示范导成独立的 LeRobot 训练与验证集。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from sim.mujoco.tasks.pick_place.instruction import COMMANDS, FPS, IMAGE_SIDE

from ..collect import DEFAULT_RUN
from .data import ACTION_FIELDS, CAMERA_KEY, DEFAULT_OUTPUT, PROMPTS, STATE_FIELDS, load_manifest, load_split


def export_split(source, manifest, split, output, limit):
    layouts, arrays = load_split(source, manifest, split)
    count = min(len(layouts), limit) if limit else len(layouts)
    features = {CAMERA_KEY: {"dtype": "video", "shape": (IMAGE_SIDE, IMAGE_SIDE, 3),
                             "names": ["height", "width", "channels"]},
                "observation.state": {"dtype": "float32", "shape": (len(STATE_FIELDS),), "names": list(STATE_FIELDS)},
                "action": {"dtype": "float32", "shape": (len(ACTION_FIELDS),), "names": list(ACTION_FIELDS)}}
    dataset = LeRobotDataset.create(f"local/piper-x-four-command-{split}", fps=FPS, features=features,
                                    root=output / split, robot_type="piper_x_sim", video_backend="pyav",
                                    vcodec="h264", streaming_encoding=True, encoder_threads=1)
    try:
        for index in range(count):
            image = arrays["images"][index]
            for command, prompt in enumerate(PROMPTS):
                for state, action in zip(arrays["states"][index, command], arrays["actions"][index, command], strict=True):
                    # 四条指令独立成四个 episode。每步用同一张开局图，与现有 ACT 的观测一致。
                    dataset.add_frame({CAMERA_KEY: image, "observation.state": state, "action": action, "task": prompt})
                dataset.save_episode()
            if (index + 1) % 16 == 0 or index + 1 == count:
                print(f"{split}: {index + 1}/{count} layouts", flush=True)
    finally:
        dataset.finalize()
    return count * len(PROMPTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN / "dataset")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "lerobot")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists() or args.limit is not None and args.limit < 1:
        parser.error("需要新的输出路径和正数布局上限")
    manifest, digest = load_manifest(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        output = Path(stage) / "dataset"
        output.mkdir()
        counts = {split: export_split(args.source, manifest, split, output, args.limit) for split in ("train", "validation")}
        report = {"manifest_sha256": digest, "episodes": counts, "prompts": dict(zip(COMMANDS, PROMPTS, strict=True))}
        (output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        output.rename(args.output)


if __name__ == "__main__":
    main()
