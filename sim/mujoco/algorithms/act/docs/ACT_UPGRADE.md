# PiPER X 抓放的 ACT 改进实验

改进后的残差 ACT 在 120 个 MuJoCo 测试起点上全部抓起方块，其中 113 次完成入盒。测试覆盖原采样区、两块训练区域之间的留出条带，以及超出两块训练区域的外推区。[逐试次结果](../../../../../runs/piper-x-act/conditioned/final/results.json)

![原版与改进版的入盒率和起点分布](../../../../../runs/piper-x-act/conditioned/final/benchmark.png)

## 同起点对照

随机种子 `39651` 为每个区域独立抽取 40 个起点。每一种方法都跑同一批 120 个起点。表中每个单元格依次给出抓起次数和稳定入盒次数，分母均为 40。

| 方法 | 原采样区 40.2–46.7 cm | 留出条带 46.9–48.5 cm | 外推区 51.2–53.0 cm |
| --- | ---: | ---: | ---: |
| 读取方块位姿的脚本专家 | 40 / 40 | 40 / 40 | 40 / 40 |
| 固定轨迹回放 | 6 / 5 | 0 / 0 | 0 / 0 |
| 原版 RGB ACT | 34 / 31 | 1 / 1 | 0 / 0 |
| 视觉关键点 ACT | 40 / 40 | 40 / 39 | 39 / 7 |
| 残差 ACT | **40 / 40** | **40 / 40** | **40 / 33** |

表头的坐标是方块的初始 X 值，Y 也重新抽样。新的示范采样 X 范围是 38.0–46.9 cm 和 48.5–51.0 cm。两段之间没有示范起点，因此留出条带测试的是跨空缺的插值。51.2–53.0 cm 在两段采样范围之外，测试的是外推。成功入盒沿用原实验判定，方块松爪后需要完整进入料盒并维持稳定约 1 秒。[示范清单](../../../../../runs/piper-x-act/conditioned/manifest.json)

两段留出条带回放的起点完全相同，方块初始坐标为 `(47.15, -0.08)` cm。原版最高将方块带到约 2.1 cm，残差版将其抬至约 12.1 cm 并稳定入盒。[原版回放](../../../../../runs/piper-x-act/conditioned/final/rgb_act.mp4) · [残差版回放](../../../../../runs/piper-x-act/conditioned/final/residual_act.mp4) · [外推失败回放](../../../../../runs/piper-x-act/conditioned/final/residual_act_failure.mp4)

## 这两版怎样训练

1. **扩展示范。** 用脚本专家重新采集 180 条成功轨迹，共 35,280 帧。162 条训练，18 条做离线验证与闭环验证。新增示范覆盖两段起点范围。
2. **用腕部 RGB 提取方块特征。** 按颜色取橙色像素，计算横纵质心、面积尺度和可见标志。策略保留复位画面的特征，并在每次重算时读取当前画面与实测关节状态。训练和推理均使用同一个颜色提取器。两个版本都向 ACT 提供经过的控制帧数，以对齐这项固定节奏的抓放任务。脚本专家和判定器使用的方块三维位姿不进入策略输入。[视觉特征代码](../../../tasks/pick_place/vision.py)
3. **按时刻学习动作残差。** 对训练示范的每个时刻和每个动作维度，计算专家位置目标的均值及标准差。模型输出「当前应当偏离均值多少」，推理时把偏离量乘回该时刻的尺度，再加上均值。公式是 `目标动作 = 当帧训练均值 + 当帧训练标准差 × ACT 输出`，标准差有下限。这样，方块起点不同造成的抓取目标变化仍交给网络，而示范一致的入盒与退回阶段围绕共同轨迹调整。[训练脚本](../train.py) · [闭环执行](../evaluate.py)

关键点版直接预测经全局标准化的绝对位置目标。两个版本都使用 LeRobot 的 ACT Transformer 和 CVAE，输出 20 个控制时刻的 7 维目标。两版在最终测试中共享训练数据和感知输入，并分别在验证集上选择检查点和重算周期。原版和改进版同时改变了数据覆盖、视觉输入和控制节奏。它们的差值代表整套改动的效果。

## 怎样选权重

在 18 个独立的验证起点上比较每隔 1,000 次更新保存的模型，以及执行 5、10、15 步后重算的三种设置。先按入盒、抓起和仿真警告次数排序，再用同一变体的离线动作误差和重算间隔打破平局。最终残差版使用第 5,000 次更新的权重，每执行 5 步重新观察，验证入盒 `18/18`。关键点版使用第 4,000 次更新的权重，每执行 10 步重算，验证入盒 `17/18`。[残差版权重](../../../../../runs/piper-x-act/conditioned/act_residual_step_005000.pt) · [验证对照](../../../../../runs/piper-x-act/conditioned/selection_residual.json) · [关键点版验证对照](../../../../../runs/piper-x-act/conditioned/selection.json)

第一轮独立测试使用种子 `28349`，关键点版在外推区抓起 `36/40`、入盒 `8/40`。据此继续改进了搬运阶段，添加按时刻学习的残差目标，再用新种子 `39651` 比较各版。最后一批残差版的 7 次失败全部发生在外推区，均已抓起方块，最终落在料盒外。所有成绩对应同一个 MuJoCo 场景，感知依赖橙色方块，执行依赖固定料盒、复位姿态和任务节奏。[第一轮测试](../../../../../runs/piper-x-act/conditioned/benchmark/results.json)

## 复现命令

从工作区根目录运行。`conditioned-repro` 是新输出目录，可换成任意尚未使用的名字。最终比较会加载原实验的 `runs/piper-x-act/act_motion_best.pt` 作为 RGB ACT 基线。

```bash
run_dir=runs/piper-x-act/conditioned-repro
.venv/bin/python -m sim.mujoco.datasets.collect_pick_place --expanded --count 180 --run-dir "$run_dir"
.venv/bin/python -m sim.mujoco.algorithms.act.train --keypoints --steps 6000 --interval 1000 --batch-size 64 --run-dir "$run_dir"
.venv/bin/python -m sim.mujoco.algorithms.act.train --keypoints --residual --steps 7000 --interval 1000 --batch-size 64 --run-dir "$run_dir"
.venv/bin/python -m sim.mujoco.algorithms.act.benchmark select --run-dir "$run_dir"
.venv/bin/python -m sim.mujoco.algorithms.act.benchmark select --variant residual --run-dir "$run_dir"
.venv/bin/python -m sim.mujoco.algorithms.act.benchmark compare --variant residual --seed 39651 --run-dir "$run_dir" --output "$run_dir/final"
.venv/bin/python -m sim.mujoco.algorithms.act.report --benchmark "$run_dir/final"
```
