# 从三帧闭爪动作看懂 ACT

ACT 每次拿到当前观测，就生成一段未来的位置命令。在 PiPER X 上，一段有 20 行，每行写着六个关节的目标角度和一个夹爪目标开口。**Transformer 负责把观测信息变成这 20 行。CVAE 在训练时让模型能用一个短向量表达示范之间的动作差异。** 这两个角色可以沿着同一条抓取示范来理解。[ACT 论文第 IV 节](https://arxiv.org/abs/2304.13705)

## 第一课　模型正在学填哪张表

一条实际示范里，第 61 帧还在下降，第 62 帧开始闭爪。表里只摘出关节 2 和夹爪两列。[示范记录](../../../../../runs/piper-x-act/conditioned/episodes/episode_000.npz)

| 帧 | 当时测得的夹爪开口 | 专家下发的关节 2 目标 | 专家下发的夹爪目标 |
| ---: | ---: | ---: | ---: |
| 61 | 60.00 mm | 1.9669 rad | 60.00 mm |
| 62 | 60.00 mm | 1.9669 rad | 59.53 mm |
| 63 | 59.61 mm | 1.9669 rad | 58.20 mm |

假设把第 61 帧交给 ACT。模型拿到第 61 帧的相机信息和实测状态，其中夹爪开口为 60 mm。训练标签是第 61 到 80 帧的 **20 行专家目标**。从模型输入看，这 20 行都需要预测。执行时，第 61 行是当前要下发的命令，随后才轮到第 62 行。

同样测到 60 mm 开口，第 61 帧的专家还维持在 60 mm，第 62 帧已经把目标改为 59.53 mm。因此，光看一个夹爪开口还不足以决定下一步。画面和关节姿态提供了更多线索，例如夹爪离方块还有多远。新版本还把复位画面的特征和已经过去的控制时间一起交给模型。

**停一下算一题。** 如果从第 62 帧开始预测 20 行，最后一行对应第几帧？答案是第 81 帧，因为第 62 帧已经占了第一行。这个表的每一行都是关节和夹爪的目标位置，底层控制器再去跟踪它们。

## 第二课　Transformer 怎样填写一行动作

### 2.1 先把不同来源的数据变成向量

以当前残差版为例，模型收到三份信息。把一份信息写成一串数，并映射到网络内部所用的统一长度，这串内部数字就是一个 **token**。映射的权重由训练学出来。可以先把它理解为一个带来源标记的向量，长度是 128。

| 来源 | 进入模型前 | 进入观测编码器时 |
| --- | --- | --- |
| 机械臂实测状态 | 六个关节角和夹爪开口，共 7 个数 | 一个 128 维向量 |
| 腕部视觉与时间 | 复位画面特征 4 个数，当前画面特征 4 个数，加 1 个进度值 | 一个 128 维向量 |
| 潜变量 `z` | 16 个数，第三课解释它们从哪里来 | 一个 128 维向量 |

以关节状态为例，用一个 `128×7` 的矩阵乘上 7 维状态，再加一个 128 维偏置，就得到一个 128 维 token。这一步叫线性投影。原版 RGB ACT 会先用 ResNet 把照片变成较小的特征图，再把图里的不同位置展开成多个视觉 token。下面的注意力算法在两个版本中都适用。[工作区模型配置](../train.py) · [LeRobot ACT 网络源码](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)

### 2.2 手算一次注意力

假设某个未来动作需要读取观测。为了手算，把里面的一组向量缩成两维，只留两个信息来源。给动作槽一个 **查询向量 Q**，给每个来源一个 **键向量 K** 和一个 **值向量 V**。Q 和 K 负责计算关联分数，V 是最后按权重取用的内容。实际网络对这些向量的投影都能训练。

| 来源 | 键 K | 值 V |
| --- | --- | --- |
| 视觉特征 | `(1, 0)` | `(2, 0)` |
| 关节状态 | `(0, 1)` | `(0, 3)` |

令当前动作槽的 `Q = (2, 0)`。依次做三步。

1. **打分。** 把 Q 分别与两个 K 做点积，得到 `2` 和 `0`。Transformer 再各除以 `√2`（向量长度 2 的平方根），得到约 `1.414` 和 `0`。
2. **换成权重。** 对两个分数各取指数，再除以指数之和。这一步叫 softmax。算出来 `exp(1.414) / (exp(1.414) + exp(0)) ≈ 0.804`，另一个权重约为 `0.196`。两个权重加起来等于 1。
3. **取用内容。** 给两个 V 乘上各自的权重，再相加。结果约为 `0.804 × (2, 0) + 0.196 × (0, 3) = (1.61, 0.59)`。这是一个内部特征向量，后续还要经过网络运算才会变成夹爪开口或关节角。

把查询改为 `Q = (0, 2)`，同样两个来源的权重就互换了。这样，同一批观测可以为不同的动作行提供不同比重的信息。真实模型会做四组这种计算，称为四个**注意力头**。各头的投影参数分别学习，结果再合并。[Transformer 论文第 3.2 节](https://arxiv.org/abs/1706.03762)

### 2.3 从一次加权到 20 行命令

**观测编码器**让观测 token 彼此读取。同一组 token 既提供 Q，也提供 K 和 V，这叫**自注意力**。编码器输出的仍是一组向量，每个向量带上了从其他来源汇入的信息。

**动作解码器**预先放好 20 个位置。每个位置有一个可学习的位置向量，所以第 0 个槽和第 19 个槽可以代表不同的未来时刻。槽之间也会做自注意力。读取观测时，槽提供 Q，观测编码器的输出提供 K 和 V，这叫**交叉注意力**。上面的手算就是这一步的简化形式。

20 个槽在一次前向计算中一起处理。最终每个槽留下一个 128 维向量，同一个线性层逐行把它从 128 维转成 7 维。这样便得到 `20×7` 的动作块。新版本的输出先用对应时刻的示范统计量换算成带物理单位的位置目标，再取前 5 行执行。正好是 0.25 秒后重新观察。[LeRobot ACT 网络源码](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py) · [工作区闭环执行](../evaluate.py)

## 第三课　训练时为什么多出一个 CVAE

### 3.1 同一个开头可以接不同示范

设想两位操作者面对相近的初始观测。两人都顺利抓住方块，一位在接下来的三步里较早开始闭爪，另一位多保持一步开口。这是学习用的假设例子，下面的单位是 mm。

| 示范中的选择 | 当前步 | 下一步 | 下两步 |
| --- | ---: | ---: | ---: |
| 较早闭爪 | 60 | 52 | 44 |
| 较晚闭爪 | 60 | 60 | 52 |

只给当前观测时，两条示范的输入很相近。CVAE 让动作生成器多拿到一个短向量 `z`，用来表达该次示范的动作变化。可以用一维 `z` 来设想，训练后某些较小的 `z` 对应较早闭爪，某些较大的 `z` 对应较晚闭爪。这里只是举例，实际 16 维 `z` 的含义由模型自己学。[ACT 论文第 IV-B 节](https://arxiv.org/abs/2304.13705)

CVAE 的全称是 **条件变分自编码器**。先把专家动作编码成一个概率分布，从中抽取 `z`，再用 `z` 尝试还原动作，这就是这里的变分自编码过程。**有条件**指还原时还提供当前观测，同一个 `z` 可以配合不同的方块位置和机械臂状态生成不同的动作。

### 3.2 `z` 怎样来，梯度怎样回去

训练时，单独的 **CVAE 编码器**读取实测状态和这次示范的 20 行专家动作。它从这些 token 汇总信息，输出每个 `z` 分量的均值 `μ` 和对数方差 `log(σ²)`。这里 `σ` 是标准差，表示抽样值在均值附近能散开多少。

先用一个分量手算。假设编码器给出 `μ = -0.8`、`σ = 0.5`，我们从标准正态分布抽一次，拿到 `ε = 0.4`。那么 `z = μ + σ × ε = -0.6`。这个写法把随机性的来源放在 `ε` 上。计算图里，`z` 仍随 `μ` 和 `σ` 变化，动作误差的梯度可以沿这条链传回编码器。这一步叫**重参数化**。

动作生成器拿到当前观测和抽出的 `z`，用第二课的观测编码器与动作解码器生成动作块。两处名字都有「编码器」，可以看输入分辨。**CVAE 编码器读专家动作，给出 `z` 的分布。观测编码器读当前观测和 `z`，给动作解码器提供信息。** 观测编码器和动作解码器合起来就是 CVAE 的生成端。[ACT 论文第 IV-C 节](https://arxiv.org/abs/2304.13705) · [LeRobot ACT 网络源码](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)

### 3.3 训练损失各管什么

**L1 管命令是否接近示范。** 假设三行的某一列在标准化后，专家目标是 `[0, 1, 1]`，模型预测 `[0, 0.6, 1.2]`。逐行取绝对差得到 `[0, 0.4, 0.2]`，平均是 `0.2`。工作区模型会比较整张动作表，并把超出示范末尾的补齐位置的误差置零。

**KL 管训练时的 `z` 分布离标准正态分布有多远。** 例如一维 `z` 的标准正态分布中心是 0，标准差是 1。当编码器也给出 `μ = 0`、`σ = 1` 时，这一维的 KL 是 0。均值偏得很远或者分布缩得很窄都会使惩罚增加。推理只有实时观测，训练时加入这项约束，可以让生成端在训练中接触到更接近推理所用区域的 `z`。

两项一起训练。在工作区，`总损失 = 动作 L1 + 0.15 × KL`。如果某一批的 L1 是 `0.2`，KL 是 `0.4`，总损失就是 `0.26`。这些数只是手算示例。[工作区配置](../train.py) · [LeRobot ACT 损失实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)

### 3.4 运行时 `z` 从哪里来

```mermaid
flowchart TD
    demo[训练时的专家动作块和实测状态] --> vae[CVAE 编码器]
    vae -->|从学到的分布抽样| latent[z 向量]
    zero[推理时的 16 维零向量] --> latent
    observe[当前观测] --> encode[观测编码器]
    latent --> encode
    encode --> decode[动作解码器]
    decode --> outputs[20 行预测]
```

训练时，用示范动作推断 `z` 的分布，再抽样给生成端。运行时，原论文和本地 LeRobot 的推理路径取标准正态先验的中心，把 `z` 设为全零。生成端仍然每次读取观测，因此改变方块位置或机械臂状态时，预测的命令块可以跟着变。`z = 0` 是送入网络的一组数，最后的命令由训练好的网络计算。[ACT 论文第 IV-B、IV-C 节](https://arxiv.org/abs/2304.13705) · [LeRobot 推理实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)

## 第四课　用真实权重追一遍内部数据

在工作区根目录运行下面的练习。它只用 CPU，读取前面那条示范和已保存的残差 ACT 权重。示例会各运行一次训练分支和推理分支的前向计算。`register_forward_hook` 会在指定模块算完后打印输出形状，所以可以看到两条路径实际经过哪些模块。

```bash
.venv/bin/python - <<'PY'
from pathlib import Path

import numpy as np
import torch

from sim.mujoco.algorithms.act.train import CHUNK, make_policy
from sim.mujoco.datasets.schema import STATE_KEY, VISUAL_KEY
from sim.mujoco.tasks.pick_place.vision import block_features, visual_observation

torch.set_num_threads(2)
torch.manual_seed(7)
device = torch.device("cpu")
run = Path("runs/piper-x-act/conditioned")
saved = torch.load(run / "act_residual_step_005000.pt", map_location=device, weights_only=True)
policy = make_policy(device, keypoints=True)
policy.load_state_dict(saved["model"])
stats = saved["stats"]
frame = 61
window = slice(frame, frame + CHUNK)
with np.load(run / "episodes/episode_000.npz") as trace:
    reset_features, current_features = block_features(trace["wrist_rgb"][[saved["start_frame"], frame]])
    visual = visual_observation(reset_features, current_features, frame)
    state = torch.from_numpy(trace["state"][frame])
    expert = torch.from_numpy(trace["action"][window])

observation = {
    STATE_KEY: ((state - stats["state_mean"]) / stats["state_std"])[None],
    VISUAL_KEY: torch.from_numpy(visual[None]),
}
training_batch = {
    **observation,
    "action": ((expert - stats["action_mean"][window]) / stats["action_std"][window])[None],
    "action_is_pad": torch.zeros((1, CHUNK), dtype=torch.bool),
}

def print_shape(module, inputs, output):
    print(type(module).__name__, tuple(output.shape))

for module in (policy.model.vae_encoder, policy.model.encoder, policy.model.decoder, policy.model.action_head):
    module.register_forward_hook(print_shape)

with torch.no_grad():
    print("训练分支")
    policy.train()
    total, terms = policy(training_batch)
    print("L1 / KL / total", terms["l1_loss"], terms["kld_loss"], total.item())

    print("推理分支")
    predicted = policy.predict_action_chunk(observation)[0]
    targets = predicted * stats["action_std"][window] + stats["action_mean"][window]
    print("前 3 步专家目标开口 mm", (1000 * expert[:3, -1]).tolist())
    print("前 3 步预测目标开口 mm", (1000 * targets[:3, -1]).tolist())
PY
```

训练分支会先打印 `ACTEncoder (22, 1, 128)`，对应 1 个负责汇总的 token、1 个状态 token、20 个专家动作 token。之后两个分支都会打印 `ACTEncoder (3, 1, 128)`、`ACTDecoder (20, 1, 128)` 和 `Linear (1, 20, 7)`。前两个内部模块使用「序列、批次、通道」的顺序，最后的线性层使用「批次、序列、通道」。这里批次大小为 1，表示只看了一条样本。

## 自测

1. 把手算注意力里的 `Q` 改为 `(0, 2)`，哪个来源的权重更大，最后读出的向量是多少？
2. 运行时跳过了哪个编码器？当前图像的特征还会通过哪个编码器？
3. 如果输出 20 行、执行 5 行，第 61 帧开始推理后，下一次什么时候读新的画面？

<details>
<summary>参考答案</summary>

1. 关节状态的权重约为 `0.804`，视觉约为 `0.196`。合成结果约为 `(0.39, 2.41)`。
2. 跳过读取专家动作的 CVAE 编码器。当前画面的特征仍进入观测编码器，然后由动作解码器生成动作块。
3. 使用第 61 到 65 行，第 66 帧重新观测并预测新的 20 行。

</details>

完整的示范采集、训练和评估管线见 [ACT 实验教程](ACT_TUTORIAL.md)。残差版的结果和复现命令见 [ACT 改进实验](ACT_UPGRADE.md)。
