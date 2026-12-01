# 在 PiPER X 仿真上微调 SmolVLA

## 1. 先把任务说清楚

桌上有一红一蓝两个方块，两边各有一个放置区。给机器人一条指令，比如「把红色方块放到右区」，模型要生成机械臂的运动。同一个开局会复位四次，分别执行红／蓝与左／右的四种组合。这样可以检查在视觉输入相同的情况下，文字是否改变了动作。

这一课从 Hugging Face 的 `lerobot/smolvla_base` 权重出发。视觉语言骨干保持冻结，训练动作专家以及它用到的状态和动作投影。现有语言条件 ACT 作为同场对照。两者观察同一张俯视开局 RGB 和当前机器人状态。ACT 接收颜色与区域索引，SmolVLA 接收完整句子的 token。两者在仿真中都输出 TCP 位置与夹爪开口，由现有 IK 和位置伺服执行。[现有 ACT 课程](../VLA_TUTORIAL.md) · [SmolVLA 官方文档](https://huggingface.co/docs/lerobot/smolvla)

```mermaid
flowchart LR
    RGB[一张俯视开局图] --> VLM[冻结的视觉语言骨干]
    Text[任务句子] --> VLM
    State[当前关节角、开口与进度] --> Expert[动作专家]
    VLM --> Expert
    Noise[一段随机噪声] --> Expert
    Expert --> Chunk[未来 12 步 TCP 与夹爪命令]
    Chunk --> Control[执行前 4 步，再读取状态]
```

## 2. 输入输出长什么样

| 字段 | 实验中的内容 | 用途 |
| --- | --- | --- |
| RGB | 每个布局一张 `80 × 80 × 3` 开局图，进入模型时调整到 `256 × 256` | 提供方块颜色和初始位置 |
| 任务句 | `Pick up the red block and place it in the right zone.` | 指定物体和放置区 |
| `observation.state` | 6 个关节角除以 π、相对夹爪开口、回合进度，共 8 维 | 提供机器人当前状态 |
| `action` | 世界坐标系的 TCP `x, y, z` 和夹爪目标开口，共 4 维，米 | 供 MuJoCo 控制器执行 |

中文任务名与英文提示一一对应，实验报告使用中文记录原始指令。训练集有 192 个布局和 768 条示范，验证集有 32 个布局和 128 条示范。一个布局的四条指令放在同一个数据划分里。测试保留 48 个布局用于抓放评测。

LeRobot 导出和训练都读取同一份原始 `NPZ`。导出把开局图重复为每个 episode 的视频帧，便于 LeRobot 读取。微调直接从 `NPZ` 取原始图和连续动作，避免重复解码。设采样起点为第 20 步，`chunk=12` 时，监督目标是第 20 到 31 步的动作。回合末尾不足 12 步时重复最后一个动作。状态和动作的均值、标准差仅从训练集计算。模型输出反标准化后才交给控制器。[数据字段](data.py) · [导出实现](export.py) · [采样和标准化](train.py)

## 3. 从一段噪声到一段动作

把一段专家动作记作 `a`，把形状相同的高斯噪声记作 `ε`。训练时随机取一个时刻 `t`，构造两者之间的动作 `x_t = (1 − t) a + t ε`。在 LeRobot 这里，`t=0` 是专家动作，`t=1` 是纯噪声。沿这条直线随 `t` 增大的速度是 `ε − a`。

模型看到带噪动作 `x_t` 和时刻 `t`，再结合开局图、句子和机器人状态，预测这个速度。训练损失是预测速度与目标速度之间的均方误差。推理从 `t=1` 的随机动作出发，沿预测速度反向积分到 `t=0`。实验用 5 次速度估计获得一块 12 步动作。前 4 步交给仿真，接着读取新状态并生成下一块。[SmolVLA 论文](https://arxiv.org/abs/2506.01844)

一个一维例子。专家动作取 `0.2`，噪声取 `0.8`，那么 `t=0.5` 时中间值是 `0.5`，向较大 `t` 的速度是 `0.6`。如果推理从 `0.8` 开始，以 `Δt=−0.5` 连走两步，便得到 `0.8 → 0.5 → 0.2`。真实模型同时预测整块动作各个维度的速度，速度也会随着当前动作和文字条件变化。

### Flow Matching、Diffusion Policy 和 ACT 的联系

| 方法 | 训练时主要学什么 | 执行动作块时怎么做 |
| --- | --- | --- |
| 本仓库的 Diffusion Policy | DDPM 噪声预测 | 用 DDIM 逐步更新带噪动作 |
| 本仓库的 ACT | 由示范动作学习 CVAE 潜变量，并重建动作块 | 用观测和推理时的潜变量生成一块动作 |
| 本实验的 SmolVLA | 给定图像、任务句和状态，估计动作的速度场 | 从噪声出发，反向积分得到动作块 |

它们都在学习连续动作块。你可以先读 [动作标准化与批次组装](policy.py)，再看 [训练更新](train.py) 怎样调用官方 `SmolVLAPolicy.forward()`，最后看 [闭环评测](evaluate.py) 怎样调用 `predict_action_chunk()` 并执行前几步。

## 4. 怎样复现

在工作区根目录运行。依赖使用 LeRobot `0.4.4` 和 Transformers `4.57.6`。首次加载会下载固定版本的 SmolVLA 权重和 SmolVLM2 的配置与分词器，后续可用 `HF_HUB_OFFLINE=1` 从缓存加载。训练使用仓库里的四指令示范和 ACT 基线，准备方法见 [ACT 复现小节](../VLA_TUTORIAL.md#9-复现和读代码)。

```bash
.venv/bin/python -m pip install -r sim/mujoco/algorithms/vla/smolvla/requirements.txt

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.export
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.train \
  --steps 8 --output runs/piper-x-smolvla/smoke
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.train
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate
```

默认微调 1500 步，批量 8。CUDA 支持 BF16 时用自动混合精度。训练每隔 250 步用固定的验证样本和噪声计算动作平均绝对误差（MAE），保存最低 MAE 对应的可训练权重。日志中的 `allocated_mib` 是 PyTorch 的峰值张量分配量。若输出目录已有结果，用 `--output` 指向新目录。评测 CLI 从原始清单核对 ACT 基线的权重校验值和布局编号，再逐个复位执行 SmolVLA。

## 5. 怎样读配对评测

同一个开局中的四条指令在每次规划时共用同一份初始噪声。第一块动作开始生成时，机械臂状态也相同，可以在 `first_chunk` 中查看改句子后预测的变化。最终用双指接触和抬升判定抓取，用指定区中的稳定释放判定放置。`all_four_correct` 要求四条指令在同一个布局上全部成功。

回放上排为 ACT，下排为 SmolVLA，四列对应四条指令。录像挑出 SmolVLA 完成指令最多的测试布局，整体表现以 `benchmark.png` 和逐回合 `results.json` 为准。ACT 使用原基准的两步重规划设置，SmolVLA 用四步。图表比较的是两套策略各自的运行设置。

尝试打开 `results.json`，挑一条 `picked_target` 为真但 `success` 为假的记录。看它是否放入错误目标区，回放中又是在抬升、搬运、下降、释放的哪个阶段出现问题。训练动作 MAE 用专家示范的状态算，仿真评测则持续使用策略自己执行后的状态，所以两类数值能帮助定位不同阶段的问题。

## 6. 首轮结果

| 策略 | 抓起正确物体 | 抓起另一物体 | 完整抓放 | 四条指令均成功 |
| --- | ---: | ---: | ---: | ---: |
| 语言条件 ACT | 192/192 | 0/192 | 192/192 | 48/48 |
| SmolVLA，实时关节状态 | 5/192 | 4/192 | 2/192 | 0/48 |

RTX 5060 Laptop GPU 上训练循环用时约 166 秒，峰值张量分配为 1993 MiB。1500 步时，固定验证样本的归一化动作 MAE 为 0.138。进入仿真后，下降与闭合阶段的横向 `y` 命令与专家示范平均相差约 56 mm，接近目标方块与桌面中线的距离。5 次正确抬升里有 2 次完成放置，瓶颈首先出现在接近与抓取。配对录像中两条红色指令都把蓝色方块放进了指定区，判定为抓错目标。

[测试结果图](../../../../../runs/piper-x-smolvla/benchmark/benchmark.png) · [ACT 与 SmolVLA 同场回放](../../../../../runs/piper-x-smolvla/benchmark/paired_replay.mp4) · [逐回合动作与判定](../../../../../runs/piper-x-smolvla/benchmark/results.json)

## 7. 状态消融

专家示范里的关节姿态有时足以提示方块位于哪一侧。自主执行时，模型早期的误差会改变这些姿态。为检查只依靠进度能否缓解这一问题，我用同样的预训练权重和训练步数再训练一遍，屏蔽关节与开口，只输入回合进度、视觉和语言。两套权重各按自己的验证动作 MAE 选保存点，然后在同一批 32 个验证布局上做抓放。

| SmolVLA 设置 | 归一化验证动作 MAE | 验证抓起目标 | 验证完整抓放 |
| --- | ---: | ---: | ---: |
| 实时关节、开口及进度 | 0.138 | 0/128 | 0/128 |
| 状态只保留进度 | 0.226 | 1/128 | 0/128 |

屏蔽关节和开口后，完整抓放在这批验证布局上仍为零。现有证据说明单独改变状态输入不足以解决抓放失败。两次训练的日志都有动作误差下降，真实接触判定仍然揭示了轨迹偏差。

```bash
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.train \
  --progress-only --output runs/piper-x-smolvla/fit-progress
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate \
  --split validation --checkpoint runs/piper-x-smolvla/fit-progress/best.pt \
  --output runs/piper-x-smolvla/benchmark-progress-validation
```

[实时状态验证结果](../../../../../runs/piper-x-smolvla/benchmark-validation/results.json) · [状态消融验证结果](../../../../../runs/piper-x-smolvla/benchmark-progress-validation/results.json)

## 8. 用抓点和放点给 SmolVLA 一个水平参考

上一版在下降和闭爪时的横向偏差约为 56 mm。这里把定位和动作生成分开。冻结四指令 ACT 里的视觉定位头，从开局 RGB 和指令解析出的颜色、区域索引预测抓点与放点。沿用它的平滑时序，从初始 XY 移到抓点，抓稳后再移向放点。整条参考在开局计算一次。评测时它接收开局 RGB 和指令，仿真物体坐标只用来复位和判定结果。[参考轨迹实现](grounded_xy.py)

每一帧的训练目标仍有四个数。前两个是专家动作减去该帧的参考 XY，后两个是绝对高度与夹爪开口。四维一起做标准化，再送入原来的 Flow Matching 训练。推理先反标准化，再把 XY 参考加回未来各帧的残差。例如抓点的参考 `y` 是 55 mm，模型给出的残差是 −2 mm，执行器收到的 `y` 目标就是 53 mm。网络仍输入 RGB 和任务句，关节和开口通道用训练均值代替，回合进度保留。[训练与采样](train.py) · [执行时加回参考](evaluate.py)

这个实验测的是「视觉定位 + SmolVLA 动作专家」组成的策略。四条指令的颜色与区域需要由已有解析器处理，水平移动的时序也沿用这个抓放任务的设定。两版模型的动作标准化尺度不同，用抓取结果和毫米误差比较，归一化 MAE 各自用于选择权重。

从工作区根目录运行。需要先按 [语言条件 ACT 教程](../VLA_TUTORIAL.md#9-复现和读代码)准备同一数据集的 `language/best.pt`。训练从该权重预测参考，并记录其 SHA-256。评测以同一个权重重建参考。当使用 `--compare` 时，评测读取原版报告并核对数据清单、场景、随机种子和动作重规划间隔。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.train \
  --grounded-xy --progress-only --output runs/piper-x-smolvla/fit-grounded-xy
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate \
  --split validation --checkpoint runs/piper-x-smolvla/fit-grounded-xy/best.pt \
  --compare runs/piper-x-smolvla/benchmark-progress-validation/results.json \
  --output runs/piper-x-smolvla/benchmark-grounded-xy-validation --no-video
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate \
  --checkpoint runs/piper-x-smolvla/fit-grounded-xy/best.pt \
  --compare runs/piper-x-smolvla/benchmark/results.json \
  --output runs/piper-x-smolvla/benchmark-grounded-xy
```

| 测试策略 | 正确抬升 | 抓错物体 | 完整抓放 | 同一布局四条全对 |
| --- | ---: | ---: | ---: | ---: |
| 语言条件 ACT | 192/192 | 0/192 | 192/192 | 48/48 |
| 原版 SmolVLA | 5/192 | 4/192 | 2/192 | 0/48 |
| SmolVLA + XY，仅保留进度 | 89/192 | 0/192 | 61/192 | 10/48 |

在验证集上，固定「仅保留进度」的输入方式，增加 XY 参考后，抓对从 1/128 提升到 58/128，完整抓放从 0/128 提升到 42/128。下降到闭爪期间的平均横向指令误差从 56.4 mm 降至 0.6 mm。闭爪时仍有 11.3 mm 的平均高度误差，剩余的偏差主要应从高度和夹爪执行时机检查。

去掉训练命令中的 `--progress-only`，另训一版使用实时关节和夹爪状态的 XY 残差策略。同一验证集上，它只完成 4/128，闭爪高度误差达到 122 mm。测试表中的 XY 版本使用仅保留进度的权重。[实时状态对照](../../../../../runs/piper-x-smolvla/benchmark-grounded-xy-state-validation/results.json)

测试集上的动作块交界处，平均末端指令跳变从 26.5 mm 降至 16.0 mm。段内从 13.9 mm 降至 11.3 mm。两版都预测 12 步、执行前 4 步。这些数字由送入控制器的指令计算，物理是否抓住仍以接触和抬升判定。

[三策略同场录像](../../../../../runs/piper-x-smolvla/benchmark-grounded-xy/paired_replay.mp4) · [成功率图](../../../../../runs/piper-x-smolvla/benchmark-grounded-xy/benchmark.png) · [测试逐回合记录](../../../../../runs/piper-x-smolvla/benchmark-grounded-xy/results.json) · [验证逐回合记录](../../../../../runs/piper-x-smolvla/benchmark-grounded-xy-validation/results.json)

## 9. 用视觉和接触反馈验证每一步抓放

### 9.1 一条指令如何变成动作

1. 规则解析器从中文短句提取颜色和目标区。两步指令保留原始顺序。
2. 固定俯视 RGB-D 按颜色找出方块像素，再用深度把像素投回三维空间。顶面点云给出方块的中心、高度和宽度。
3. 由方块几何计算闭爪高度和开口。加载 `--checkpoint` 时，SmolVLA 同时给首轮闭爪提出高度和开口。候选高度要落在几何值的 ±1.5 mm 内，开口要落在几何值到几何值加 1 mm 之间。每次尝试都记录是否采用候选。
4. 机械臂先从上方接近目标，再下降和闭爪。双指接触同一个物体且实际开口符合所见尺寸时才抬升。抬升、搬运和下降完成时分别检查接触。放下后回到高处，再拍一次确认目标所在位置。遇到失败会重新定位，单步最多尝试三次。

可沿着 [接触和抓放执行器](verified.py) 读代码。把抓放分为几段之后，回放中的掉落就能和 JSON 中的失败阶段一一对应。例如 `lost_during_lower` 表示下降结束时已经失去两指接触。

### 9.2 如何定位滑落

第一轮全量评测通过 954/960 条。逐帧看失败录像时，方块有时在夹爪还没打开、TCP 仍高于台面 100 mm 时就已经滑脱。单独抬高释放点解决不了这一阶段的失稳。当前执行器以 150 mm 高度直接搬运。几何抓点相对原始专家下移 5.5 mm，绝对高度受 `InstructionPickPlace` 的 30 mm 下限约束。闭爪时的 TCP 目标也沿固定的工具倾斜方向平移 6 mm。这是根据当前夹爪和方块的接触复测得到的补偿。第一次夹持失败后，执行器会重新拍摄并尝试不同的闭爪高度。

两步换区还有一种失败。第一次成功放下方块，第二次下探时张开的夹爪推到了旁边的另一个方块。现在用同一帧 RGB-D 定位两个方块。检测到夹爪张开方向上空间不足时，就把落点在目标区内向远离邻居的一侧移 16 mm。报告同时保留目标区中心和实际下发的释放位置，验收仍使用原先的入区半径和 8 mm 位移阈值。

评分器独立读取仿真位置、速度和接触。它先确认正确物体曾被双指夹持并抬起，然后确认释放后连续稳定入区。两步任务要求每一步独立成功，结束时还要检查各物体的最终去向。整条指令未要求移动的物体，最后的位移必须在 8 mm 以内。执行器通过图像获得物体坐标，双指接触来自仿真引擎。将来在实物上重做这些检查时，可以结合夹爪电流、实际开口和视觉高度观测。

### 9.3 如何复现和读报告

原始留出集有 48 个布局，每个布局测试 4 条单步指令。随机布局分别为两个物体采样初始位置，保留物块之间及目标区周围的空间。夹爪和方块的滑动摩擦系数在标称值的 0.8 到 1.2 倍之间采样。每个新布局跑 4 条单步指令、4 条双物体指令、4 条同一物体换区指令。每条指令均重新复位场景，评测单位是完整指令。[任务生成和独立评分](evaluate_verified.py)

在工作区根目录运行以下命令。`--require-perfect` 在任一任务失败时返回非零退出码，同时保存结果与回放。指定 `--no-reference` 可以只跑随机布局。给第二条命令加上 `--checkpoint` 可以在同一批布局上启用学习模型的闭爪候选。

```bash
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate_verified \
  --layouts 64 --seed 981243 --require-perfect \
  --output runs/piper-x-smolvla/verified-reproduction-regression
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate_verified \
  --layouts 64 --seed 325734289 --no-reference --require-perfect \
  --output runs/piper-x-smolvla/verified-reproduction
.venv/bin/python -m sim.mujoco.algorithms.vla.smolvla.evaluate_verified \
  --task '先夹起蓝块放入右区，然后把红色积木移到左边区域' \
  --require-perfect --output runs/piper-x-smolvla/verified-my-task
```

`results.json` 保存布局、指令、摩擦倍率和每轮尝试的结果。`success / trials` 是整条指令的成功率，`accepted_proposals / proposals` 是学习模型候选实际参与闭爪的比例，`retries` 是额外尝试次数。`benchmark.png` 按任务类型显示成功条数。`replay.mp4` 回放第一条失败指令，全通过时回放一条双物体指令。回放使用报告里相同的任务和种子重新执行，并检查两次的评分是否一致。

### 9.4 本轮验收结果

| 评测组 | 原始留出 | 随机单步 | 依次搬两个物体 | 同一物体换区 | 总计 |
|---|---:|---:|---:|---:|---:|
| 回归集，`981243` | 192/192 | 256/256 | 256/256 | 256/256 | 960/960 |
| 新布局，`325734289` | — | 256/256 | 256/256 | 256/256 | 768/768 |

两组均使用 RGB-D 和接触反馈控制，全程没有重试。报告在 `runs/piper-x-smolvla/verified-clearance-regression` 和 `runs/piper-x-smolvla/verified-clearance-fresh`。成功率适用于本节的红蓝方块、固定双区和最多两步的中文抓放任务。

在新种子的前 16 个布局上做了配对对照。启用模型与只用控制器均通过 192/192 条。模型的 320 组高度和开口候选全部超出允许范围，闭爪参数均由控制器给出。对照报告保存在 `runs/piper-x-smolvla/verified-clearance-model-subset`。
