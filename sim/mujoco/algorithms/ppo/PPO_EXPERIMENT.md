# PiPER X 抓举对照实验

三种方法从同一个带误差的预抓取位起步，动态条件、目标限幅和关节位置环一致。IK 采用固定的下降、闭爪和抬升节拍，使用复位时的带偏差定位。直接 PPO 以笛卡尔增量生成目标，残差 PPO 以 IK 的名义轨迹为基础修正目标。两种学习策略都有仿真器提供的方块相对位置与夹爪接触。姿态固定，偏置力补偿在每个 `20 Hz` 决策步更新，期间运行 25 个 `2 ms` 物理步。 [PPO 原理教程](PPO_TUTORIAL.md)

## 训练与选权重

两种方法各采样了 `96,000` 个策略动作，训练随机化采用下表的训练范围。直接 PPO 在训练早期从已夹持、近抓取位和标准预抓取位混合起步，辅助起点的占比在前 70 次更新内线性衰减。残差 PPO 每次都从标准预抓取位开始。两种策略每 10 次更新在相同的 20 个固定验证起点上跑确定性闭环，按成功次数选权重，平局比较平均回报。两者都达到了 `20/20`。选中直接 PPO 的第 40 次更新（`38,400` 策略步）和残差 PPO 的第 100 次更新（`96,000` 策略步）。

早期方案用接触状态的绝对值持续发奖励，直接 PPO 在验证中 `0/20`。执行轨迹显示它会夹住方块，然后停在桌面。最终版在同一轮实验中同时调整了奖励和起点课程，结果衡量这两项改动合并后的效果。 [早期直接 PPO 日志](../../../../runs/piper-x-ppo/ppo/train.jsonl)

## 配对测试

独立测试种子为 `7327`。每组抽 60 个起点，三种方法逐一复用同一份方块位置、定位偏差和摩擦系数。摩擦乘数用于缩放方块与夹爪相关几何体的滑动摩擦，因而也会改变方块与桌面接触的摩擦。偏差独立施加在 X 和 Y，每轴单位为毫米。

| 测试条件 | 每轴定位偏差 | 滑动摩擦乘数 | IK | 直接 PPO | 残差 PPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 标称 | `0` | `1.00` | 60/60 | 60/60 | 60/60 |
| 训练范围内的新起点 | `±12` | `0.40–1.15` | 34/60 | 60/60 | 60/60 |
| 压力测试 | `±19` | `0.23–0.39` | 17/60 | 51/60 | 55/60 |

表中是**举到 8.5 cm 且双侧接触保持 0.5 秒**的次数。压力测试中 IK 有 `23/60` 次达到高度并双侧接触，其中 6 次掉落。两种 PPO 达到高度与接触条件的试次均保持到了结束。总共 `540` 次执行均无 MuJoCo 警告。比较来自一组训练种子、固定朝向和单一方块，两种 PPO 在更低摩擦或更大的定位偏差下仍有失败。

## 曲线和回放

训练图的横轴是累计交互数，上图是固定验证起点成功率，下图是验证回报。逐试次记录还包括是否掉落、最大高度和最长保持时间。三段回放使用同一个压力测试起点，摩擦乘数约为 `0.333`，定位偏差约为 `(-4.9, +10.8) mm`。IK 的方块留在桌面，两种 PPO 都完成了抬升与保持。

- [训练曲线](../../../../runs/piper-x-ppo-lift/benchmark/training.png) · [测试统计图](../../../../runs/piper-x-ppo-lift/benchmark/benchmark.png) · [逐试次 JSON](../../../../runs/piper-x-ppo-lift/benchmark/results.json)
- [IK 回放](../../../../runs/piper-x-ppo-lift/benchmark/stress_ik.mp4) · [直接 PPO 回放](../../../../runs/piper-x-ppo-lift/benchmark/stress_ppo.mp4) · [残差 PPO 回放](../../../../runs/piper-x-ppo-lift/benchmark/stress_residual.mp4)
- [直接 PPO 日志](../../../../runs/piper-x-ppo-lift/ppo/train.jsonl) · [残差 PPO 日志](../../../../runs/piper-x-ppo-lift/residual/train.jsonl)

## 复现命令

从工作区根目录运行。现有 `.venv` 可直接使用，新环境安装 [PyTorch 和仿真依赖](../requirements-chunks.txt)。训练以 CPU 运行，完整命令分别保存 `best.pt`、`last.pt` 和每次更新的 `train.jsonl`。评测用 `best.pt`，生成报告、同起点视频及对应的 `.npz`。轨迹文件记录了每步方块和 TCP 坐标、目标、策略动作与奖励。

```bash
PPO_RUN=runs/piper-x-ppo-reproduction
.venv/bin/python -m sim.mujoco.algorithms.ppo.train ppo --run "$PPO_RUN"
.venv/bin/python -m sim.mujoco.algorithms.ppo.train residual --run "$PPO_RUN"
.venv/bin/python -m sim.mujoco.algorithms.ppo.evaluate --run "$PPO_RUN"
.venv/bin/python -m sim.mujoco.algorithms.ppo.report --run "$PPO_RUN"
```

快速验证数据流可在新目录用 `--updates 1` 训练，并用 `--count 2 --no-video` 评测。学习奖励与课程的影响时，可在新目录给直接 PPO 加 `--curriculum-updates 0`，保持现有奖励与评测种子做一次对照。
