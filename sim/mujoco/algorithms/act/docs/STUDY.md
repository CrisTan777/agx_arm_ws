# PiPER X 桌面抓放与 ACT

第一次学 ACT 可以先读 [ACT 内部原理入门](ACT_INTERNALS.md)，用三帧真实闭爪记录手算注意力和潜变量，再用 [ACT 实验教程](ACT_TUTORIAL.md) 对照示范采集、训练和闭环执行。

[ACT 改进实验](ACT_UPGRADE.md) 记录了视觉关键点、动作残差、独立测试及同起点回放。本页以下保留原实验作为学习和复现基线。

从[可视化报告](../../../../../runs/piper-x-act/review/index.html)开始。页面展示腕部 RGB 和第三人称回放、关节与夹爪的时序、训练曲线，以及每种方法的抓起和入盒次数。首版 ACT 的结果也已保留。[首版报告](../../../../../runs/piper-x-act/evaluation/index.html)

## 实验结果

脚本从桌面抓取边长 4 cm 的方块，将其放进固定料盒。抓起要求夹爪接触时方块中心高于桌面 8.5 cm。入盒要求松爪后方块完全进入料盒内，并连续稳定约 1 秒。每次仿真运行 9.8 秒，三个方法使用相同的起始位置和评估规则。

| 方法 | 训练采样区内抓起 | 区内入盒 | 留出 X 区域抓起 | 留出区入盒 |
| --- | ---: | ---: | ---: | ---: |
| 读取方块位姿的脚本 | 10/10 | 10/10 | 10/10 | 10/10 |
| 固定轨迹回放 | 0/10 | 0/10 | 0/10 | 0/10 |
| ACT | 7/10 | 7/10 | 1/10 | 1/10 |

训练 X 范围为 0.402–0.467 m，留出范围为 0.469–0.485 m。训练采样区内的测试位置也重新采样。此次评估使用种子 `22817`。固定回放的示范起点为 `(0.44, 0.0)` m。[逐试次结果](../../../../../runs/piper-x-act/review/results.json)

首版在另一批起始位置评估，训练区内和留出区的入盒数均为 0/10。失败回放里能看到原地停滞、闭爪偏位和抬升时滑落。复测版把开头 0.6 秒的静置固定为复位步骤，并对训练时的归一化关节状态加入小幅噪声。验证集测试了每次重算前执行 5、10、15 和 20 帧，成功次数分别为 1、1、4、4，选择了 15 帧。复测训练了 4,800 步，按验证集动作误差选择第 3,300 步的权重。[验证集动作块对照](../../../../../runs/piper-x-act/validation_replan.json)

## 阅读顺序

1. [`piper_x.py`](../../../robots/piper_x.py) 从工作区模型生成 MuJoCo 场景，追加料盒与近似的指尖接触垫。
2. [`environment.py`](../../../tasks/pick_place/environment.py) 用阻尼最小二乘逆运动学生成预抓取、闭爪、抬升、搬运和松爪的分段目标。接触、滑落、松爪和落料都由仿真计算。执行器接收位置目标，底层位置环用动力学偏置补偿重力。
3. [`collect_pick_place.py`](../../../datasets/collect_pick_place.py) 在 20 Hz 下先读取图像与状态，再记录并执行该帧的动作。每条完整轨迹有 196 帧。方块位姿和阶段标签保留给脚本、评估和复盘。
4. [`export_lerobot.py`](../../../datasets/export_lerobot.py) 将原始轨迹另存为本地 LeRobotDataset，便于用数据集工具查看。
5. [`train.py`](../train.py) 从原始轨迹训练 LeRobot 的 ACT。输入是腕部 RGB、六个关节角和实测夹爪宽度。输出是后续 20 帧的六个关节目标和目标夹爪宽度。标准化参数仅使用训练集计算。
6. [`evaluate.py`](../evaluate.py) 在闭环中重新采样腕部画面和关节状态，比较 ACT、固定回放和脚本。 [`report.py`](../report.py) 从试次结果和回放轨迹生成图表。

## 留存文件

| 内容 | 文件 |
| --- | --- |
| 5 条试采 | [`pilot-5/manifest.json`](../../../../../runs/piper-x-act/pilot-5/manifest.json) |
| 50 条成功示范，45 条训练、5 条验证，合计 9,800 帧 | [`manifest.json`](../../../../../runs/piper-x-act/manifest.json) |
| LeRobotDataset v3 本地导出 | [`lerobot-dataset/meta/info.json`](../../../../../runs/piper-x-act/lerobot-dataset/meta/info.json) |
| 首版和复测版权重 | [`act_best.pt`](../../../../../runs/piper-x-act/act_best.pt)、[`act_motion_best.pt`](../../../../../runs/piper-x-act/act_motion_best.pt) |
| 优化器续训权重 | `act_latest.pt`、`act_motion_latest.pt` |
| 训练日志 | [`train.jsonl`](../../../../../runs/piper-x-act/train.jsonl)、[`train_motion.jsonl`](../../../../../runs/piper-x-act/train_motion.jsonl) |
| 成功与失败回放 | [ACT 入盒](../../../../../runs/piper-x-act/review/act.mp4)、[ACT 失败](../../../../../runs/piper-x-act/review/act_failure.mp4) |

原始每条轨迹是 `episodes/episode_*.npz`。`state` 和 `action` 各 7 列，前六列单位为 rad，末列为夹爪宽度 m。`wrist_rgb` 为 `uint8` 的 `T×96×128×3` 图像数组。`time` 是仿真时间。数据集、模型和视频位于 `runs/piper-x-act/`，该目录由 Git 忽略。

## 复现命令

已安装的环境使用 MuJoCo 3.14.0、PyTorch 2.8.0 CUDA 12.8、LeRobot 0.4.4。以下命令从工作区根目录运行。训练和采集会写入同名输出，复现时可以先备份现有输出目录。若已有 `lerobot-dataset` 目录，导出脚本会保留它并退出。

```bash
.venv/bin/python -m sim.mujoco.tasks.pick_place.environment
.venv/bin/python -m sim.mujoco.datasets.collect_pick_place --count 5
.venv/bin/python -m sim.mujoco.datasets.collect_pick_place
.venv/bin/python -m sim.mujoco.datasets.export_lerobot
.venv/bin/python -m sim.mujoco.algorithms.act.train --steps 3600
.venv/bin/python -m sim.mujoco.algorithms.act.train --motion-only --steps 4800
.venv/bin/python -m sim.mujoco.algorithms.act.evaluate --checkpoint act_motion_best.pt --count 10 --replan 15 --seed 22817 --output review
.venv/bin/python -m sim.mujoco.algorithms.act.report --output review
```
