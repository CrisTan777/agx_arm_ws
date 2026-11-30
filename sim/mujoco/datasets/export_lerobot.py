# 把原始 NPZ 示范导成供 LeRobot 工具读取的本地数据集。训练脚本直接读取 NPZ。
import json

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from sim.mujoco.datasets.schema import IMAGE_KEY, STATE_KEY
from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.tasks.pick_place.environment import ARM_NAMES, FPS, IMAGE_SIZE


TASK = "Pick up the orange block and place it in the fixed tray."


def main():
    manifest = json.loads((RUN / "manifest.json").read_text())
    destination = RUN / "lerobot-dataset"
    if destination.exists():
        raise SystemExit(f"Dataset already exists at {destination}")
    # 导出图像保持 HWC 通道顺序，保留实测状态和位置目标各自的 7 列。
    features = {
        IMAGE_KEY: {"dtype": "video", "shape": (*IMAGE_SIZE, 3), "names": ["height", "width", "channels"]},
        STATE_KEY: {"dtype": "float32", "shape": (7,), "names": list(ARM_NAMES)},
        "action": {"dtype": "float32", "shape": (7,), "names": list(ARM_NAMES)},
    }
    dataset = LeRobotDataset.create("local/piper-x-mujoco-pick-place", fps=FPS, features=features,
                                    root=destination, robot_type="piper_x_sim", video_backend="pyav",
                                    vcodec="h264", streaming_encoding=True, encoder_threads=2)
    try:
        for index, episode in enumerate(manifest["episodes"], start=1):
            with np.load(RUN / episode["file"]) as trace:
                for frame, state, action in zip(trace["wrist_rgb"], trace["state"], trace["action"], strict=True):
                    dataset.add_frame({IMAGE_KEY: frame, STATE_KEY: state, "action": action, "task": TASK})
            # 每个 NPZ 对应一个完整 episode。TASK 是数据集标签，本项目策略使用图像和状态。
            dataset.save_episode()
            if index % 10 == 0:
                print(f"Exported {index} episodes", flush=True)
    finally:
        dataset.finalize()
    print(destination, flush=True)


if __name__ == "__main__":
    main()
