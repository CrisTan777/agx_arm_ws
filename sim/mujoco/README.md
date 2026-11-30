# PiPER X MuJoCo 工作区

| 目录 | 内容 |
| --- | --- |
| [`robots/`](robots/) | PiPER X 模型与桌面场景的 MJCF 生成、查看器入口 |
| [`tasks/pick_place/`](tasks/pick_place/) | 抓放环境、脚本专家、采样区域、腕部视觉和通用回放 |
| [`datasets/`](datasets/) | 示范采集、观测字段和 LeRobot 格式导出 |
| [`algorithms/act/`](algorithms/act/) | ACT 的训练、闭环评估、基准测试与报告 |
| [`algorithms/act/docs/`](algorithms/act/docs/) | ACT 原理课、实验导读和改进记录 |
| [`algorithms/mlp/`](algorithms/mlp/) | MLP 动作块回归及行为克隆教程 |
| [`algorithms/diffusion/`](algorithms/diffusion/) | 条件时间卷积、DDIM 动作采样及教程 |
| [`algorithms/bet/`](algorithms/bet/) | Behavior Transformer、绕立柱闭环实验与教程 |
| [`algorithms/ppo/`](algorithms/ppo/) | 直接 PPO、残差 PPO、DaBai DC1 双目抓举评测与教程 |
| [`algorithms/wrist_cnn/`](algorithms/wrist_cnn/) | 腕部双目标注、CNN 热图训练与抓举对照 |
| [`algorithms/sac/`](algorithms/sac/) | 可变桌面目标的 SAC、HER、配对评测与教程 |
| [`algorithms/iql/`](algorithms/iql/) | 固定离线放置数据、行为克隆与 IQL 对照 |
| [`algorithms/rlpd/`](algorithms/rlpd/) | 混合旧轨迹和在线经验的 RLPD 与样本效率对照 |
| [`algorithms/tdmpc2/`](algorithms/tdmpc2/) | 动力学预测诊断、TD-MPC2 潜空间规划与 RLPD 配对比较 |

在工作区根目录用 `python -m` 运行。基础仿真依赖见 [`requirements.txt`](requirements.txt)，运行 ACT 时安装 [`algorithms/act/requirements.txt`](algorithms/act/requirements.txt)，该文件也包含基础依赖。单独使用 LeRobot 导出时，安装基础依赖和 [`datasets/requirements-lerobot.txt`](datasets/requirements-lerobot.txt)。

```bash
.venv/bin/python -m sim.mujoco.robots.piper_x --build-only
.venv/bin/python -m sim.mujoco.datasets.collect_pick_place --help
.venv/bin/python -m sim.mujoco.algorithms.act.train --help
.venv/bin/python -m sim.mujoco.algorithms.train_chunks --help
.venv/bin/python -m sim.mujoco.algorithms.ppo.train --help
.venv/bin/python -m sim.mujoco.algorithms.ppo.evaluate_wrist --help
.venv/bin/python -m sim.mujoco.algorithms.ppo.evaluate_wrist_robust --help
.venv/bin/python -m sim.mujoco.algorithms.wrist_cnn.collect --help
.venv/bin/python -m sim.mujoco.algorithms.sac.train --help
.venv/bin/python -m sim.mujoco.algorithms.sac.evaluate --help
.venv/bin/python -m sim.mujoco.algorithms.iql.collect --help
.venv/bin/python -m sim.mujoco.algorithms.iql.train --help
.venv/bin/python -m sim.mujoco.algorithms.iql.evaluate --help
.venv/bin/python -m sim.mujoco.algorithms.rlpd.train --help
.venv/bin/python -m sim.mujoco.algorithms.rlpd.evaluate --help
.venv/bin/python -m sim.mujoco.algorithms.tdmpc2.diagnostics --help
.venv/bin/python -m sim.mujoco.algorithms.tdmpc2.train --help
.venv/bin/python -m sim.mujoco.algorithms.tdmpc2.evaluate --help
```

新增策略放在 `algorithms/<算法名>/`。沿用桌面抓放任务时，可直接使用 [`PickPlace`](tasks/pick_place/environment.py) 和通用 [`rollout`](tasks/pick_place/rollout.py)。传给 `rollout` 的闭环策略提供 `reset()`，并通过 `agent(frame, env, renderer)` 返回当帧的七维位置目标。该回放接口统一执行复位、仿真推进和成功判定。

已有示范与 ACT 产物见 [`runs/piper-x-act/`](../../runs/piper-x-act/)，MLP 和 Diffusion 的权重、回放和计数图见 [`runs/piper-x-chunks/`](../../runs/piper-x-chunks/)，PPO 的训练与抓举记录见 [`runs/piper-x-ppo-lift/`](../../runs/piper-x-ppo-lift/)。学习和复现从 [具身学习与实验入口](STUDY.md) 开始。
