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
