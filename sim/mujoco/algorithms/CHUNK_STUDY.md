# PiPER X 抓放实验 · MLP、Diffusion Policy 和 ACT

建议先看第一课，手算一维动作的标准化、误差和反标准化，再顺着第二课手算加噪、去噪和 DDIM。两份课都有可直接运行的 CPU 示例，并链接到对应的模型代码。

- [第一课 · MLP 行为克隆](mlp/MLP_TUTORIAL.md)
- [第二课 · Diffusion Policy](diffusion/DIFFUSION_TUTORIAL.md)
- [ACT 内部原理](act/docs/ACT_INTERNALS.md)

## 比较的条件

三种方法用已有的 180 条 MuJoCo 抓放示范，其中 162 条训练、18 条验证。输入相同，包括腕部图像提取的方块特征、实测关节和夹爪状态、任务进度。三种方法都预测 `20×7` 个标准化动作残差，每次只执行前 5 帧，保持 `20 Hz`。残差的公共轨迹和尺度只从训练集拟合。脚本专家按固定节拍演示如何抓橙色方块并放进固定托盘。

MLP 与 Diffusion 都训练 6000 步。每种方法在第 2000、4000、6000 步保存权重，分别在 18 个验证起点跑闭环。先按稳定放置数排序，再看抓起数、仿真警告试次数与离线 L1。两种方法在三个检查点都放置成功 `18/18`，各自按离线 L1 选中了第 6000 步。Diffusion 每次生成做 12 次 DDIM 更新。两种网络使用不同的训练目标，Diffusion 还对权重做 EMA。残差 ACT 使用先前选好的第 5000 步权重，其训练配置见 [ACT 改进记录](act/docs/ACT_UPGRADE.md)。

测试用 `seed=28349` 抽出 120 个起点，每种方法按相同的位置逐一重新运行。这个种子与先前残差 ACT 升级报告的 `39651` 不同，所以这里的表格以本次重跑结果为准。Diffusion 验证和测试采用独立的噪声种子范围，测试每个起点用一个固定的噪声种子，完整记录在逐试次 JSON 中。

## 120 个配对起点的结果

数字是 **抓起次数 / 稳定放置次数**，每格共 40 次。抓起要求方块超过高度阈值且接触夹爪。稳定放置要求方块释放后完全处于托盘边界内，并保持低速至少 20 帧。

| 起点所在区域 | MLP | Diffusion Policy | 残差 ACT |
| --- | ---: | ---: | ---: |
| 原始训练区域内的新位置 | 40 / 40 | 40 / 40 | 40 / 40 |
| 两片训练区域之间的留出窄带 | 40 / 40 | 40 / 40 | 40 / 40 |
| 超出两片训练区域的外推带 | 40 / 40 | 40 / 38 | 38 / 30 |
| 总计（120 个起点） | 120 / 120 | 120 / 118 | 118 / 110 |

两次 Diffusion 失败都已经把方块抬起来，但方块最后落在托盘外。外推试次 `9` 的三段回放使用同一起点 `(0.52979 m, 0.01134 m)`，可以逐帧看两种失败分别发生在哪个阶段。这个任务含有逐帧均值轨迹，且专家的抓放方式固定。结果反映这套任务、观测、训练配置和选定起点上的表现。要评估扩散能否保留多种合理做法，需要为同类观测采集具有不同可行轨迹的示范。

## 数据、结果和视频

- [结果目录](../../../runs/piper-x-chunks/benchmark/) · [统计图](../../../runs/piper-x-chunks/benchmark/benchmark.png) · [逐试次结果](../../../runs/piper-x-chunks/benchmark/results.json)
- 留出区同起点回放。[MLP](../../../runs/piper-x-chunks/benchmark/held_out_mlp.mp4) · [Diffusion](../../../runs/piper-x-chunks/benchmark/held_out_diffusion.mp4) · [ACT](../../../runs/piper-x-chunks/benchmark/held_out_residual_act.mp4)
- 外推试次 `9` 对照回放。[MLP](../../../runs/piper-x-chunks/benchmark/failure_diffusion_mlp.mp4) · [Diffusion](../../../runs/piper-x-chunks/benchmark/failure_diffusion_diffusion.mp4) · [ACT](../../../runs/piper-x-chunks/benchmark/failure_diffusion_residual_act.mp4)
- 每个视频旁的同名 `.npz` 保存时间、指令、实测状态及方块三维轨迹。训练目录里有 [MLP 日志](../../../runs/piper-x-chunks/mlp/train.jsonl) 和 [Diffusion 日志](../../../runs/piper-x-chunks/diffusion/train.jsonl)，同目录的 `config.json`、`selection.json` 和 `step_*.pt` 记录配置、选择过程与权重。运行产物在本地的 Git 忽略目录 `runs/`。

## 复现命令

从工作区根目录执行。现有 `.venv` 可直接使用。新环境可安装 [`requirements-chunks.txt`](requirements-chunks.txt)，同时对照 ACT 时再装 [ACT 依赖](act/requirements.txt)。训练和评估支持 `--device cpu`，下表实验用本机 CUDA 跑完。默认原始数据目录为 `runs/piper-x-act/conditioned`。如果另有一份同格式的 NPZ 数据，可以用 `--dataset` 指向其 `manifest.json` 所在目录。

```bash
OUTPUT=runs/piper-x-chunks-reproduction
.venv/bin/python -m sim.mujoco.algorithms.train_chunks mlp --output "$OUTPUT"
.venv/bin/python -m sim.mujoco.algorithms.train_chunks diffusion --output "$OUTPUT"
.venv/bin/python -m sim.mujoco.algorithms.evaluate_chunks select --output "$OUTPUT"
.venv/bin/python -m sim.mujoco.algorithms.evaluate_chunks compare --output "$OUTPUT" --with-act --noise-seed 70311
.venv/bin/python -m sim.mujoco.algorithms.report_chunks "$OUTPUT/benchmark/results.json"
```

只验证代码是否跑通时，可以在新目录训练加 `--steps 1 --interval 1`，在 `select` 和 `compare` 加 `--methods mlp`，在 `compare` 加 `--count 1 --no-video`。一次梯度更新仅检查数据与接口。修改采样步数时可以使用 `select --ddim-steps`，随后 `compare` 会从选择记录读取所用步数。
