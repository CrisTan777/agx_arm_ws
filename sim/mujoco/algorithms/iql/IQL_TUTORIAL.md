# 用 PiPER X 学 IQL

旧轨迹里同时有准确搬运、过早松爪和走错方向后再修正的动作。给定同一份数据，行为克隆会拟合记录中的动作，IQL 会先估计动作的长期回报，再按相对价值给模仿损失加权。两组最终都用同一个结构的 Actor，每 50 ms 输出 XY 位置增量和松爪请求。 [配对实验与回放](IQL_EXPERIMENT.md)

## 1. 数据从哪里来

先在 MuJoCo 里启动四种采集控制器。直接搬运组朝着目标移动，偏航修正组先往反方向移动再返回，过早松爪组很快触发放置，错误目标组往镜像位置搬运。每一回合的奖励仍然按原始目标和现有的放稳判据计算，放稳且命中目标的最后一步拿到 1，其余步骤为 0。 [采集代码](collect.py) · [放置环境](../../tasks/pick_place/placement.py)

采集完成后，数据集固定下来。每行保存 `(s, a, r, s_next, terminal)`。`s` 的最后两维包含目标与方块的平面坐标差，整条轨迹沿用同一目标。训练模块从同一个 NPZ 文件反复抽样，等模型冻结后再进仿真测试。SHA-256 用来核对两组训练与评估使用的文件一致。

## 2. 先看行为克隆

行为克隆只需要状态 `s` 与记录动作 `a`。网络输出 `actor(s)`，把它和 `a` 逐维相减并平方。训练让平均误差变小。

假设在相似的搬运状态下，数据有两条记录。第一条往正确方向走，第二条往反方向走。如果两条记录在训练里权重相同，只考虑 Y 轴，平方损失会让两种动作的拟合值相互抵消。IQL 保留同样的回归形式，并让预计回报更高的动作在优化中占更大的比重。

## 3. Q、V 和优势怎样分工

`Q(s,a)` 估计在状态 `s` 执行记录动作 `a` 后的折扣回报。`V(s)` 给当前状态提供一个参考值，并且更关注该状态下数据中价值较高的动作。两者的差 `Q(s,a) - V(s)` 叫作优势，表示这个动作相对于参考值有多好。 [IQL 原论文](https://arxiv.org/abs/2110.06169)

### 用 expectile 拟合 V

代码先在记录的动作上算两个目标 Q，并取较小值 `q`。设残差 `u = q - V(s)`，它的平方损失为

```text
u > 0   取 expectile       × u²
u ≤ 0   取 (1 - expectile) × u²
```

本实验的 `expectile = 0.7`。如果某一状态在数据里有两个动作，它们的 Q 分别是 `0.8` 和 `0.2`，暂且设 `V(s) = 0.5`。两个残差的绝对值都为 `0.3`，但对应损失分别是 `0.7 × 0.09 = 0.063` 和 `0.3 × 0.09 = 0.027`。梯度更重视第一条，推动 V 朝较高值移动。这两个样本等频时，该损失的最优 V 是 `0.62`。将 expectile 调到 `0.5`，最优 V 就是两者的均值 `0.5`。

### 用下一状态的 V 更新 Q

```text
target_q = reward + gamma × (1 - terminal) × V(s_next)
```

假设这一步仍在搬运，`reward = 0` 且 `V(s_next) = 0.6`，折扣 `gamma = 0.98` 给出目标 `0.588`。两个 Q 网络都回归这个目标。成功放稳后 `terminal = 1`，该步的目标就是 `reward = 1`。更新里使用数据中实际记录的当前动作，下一状态只需算 V。目标 Q 网络是当前双 Q 的慢速副本，每次移动 `0.005` 的比例。 [价值更新代码](policy.py)

### 用优势给模仿加权

```text
advantage = q - V(s)
weight = min(100, exp(10 × advantage))
actor_loss = mean(weight × squared_error(actor(s), recorded_action))
```

当优势是 `+0.2`，权重约为 `7.39`。优势是 `−0.2` 时，权重约为 `0.14`。这里的 `10` 是指数里的优势系数，对应命令行参数 `--inverse-temperature`，`100` 是截断上限。本实现把 Actor 写成有界均值回归，平方误差等价于固定方差高斯负对数似然的可学习部分。行为克隆使用同一实现，并把每条样本的权重设为 1。

松爪请求触发后，动作由原语接管。Actor 损失只使用还在搬运的样本，Q 和 V 仍然使用接管后的步骤，从最终放稳结果沿时间向前传播价值。可以在 [`train.py`](train.py) 里对照 `agent.update()` 和 `imitation_loss()` 两次调用。

## 4. 复现完整实验

从仓库根目录执行。依赖沿用 [MuJoCo、PyTorch 和绘图依赖](../requirements-chunks.txt)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run=runs/piper-x-iql-repro
.venv/bin/python -m sim.mujoco.algorithms.iql.collect --output "$run/transitions.npz"
for seed in 9241 9242; do
  for mode in bc iql; do
    .venv/bin/python -m sim.mujoco.algorithms.iql.train "$mode" \
      --dataset "$run/transitions.npz" --run "$run" --seed "$seed"
  done
done
.venv/bin/python -m sim.mujoco.algorithms.iql.evaluate --run "$run"
```

各策略执行 18,000 次梯度更新，每批大小 128。评估使用最终权重，在训练带内的新目标、两侧留出带和统一偏航后接管三种情况下对照。偏航测试从与训练带评估相同的起点开始，沿 Y 轴反向走五步，再交给策略。批处理环境可以给评估命令加 `--no-video`，生成结果和对照图。

看视频时可以记下两条时间线。第一条是进入目标圆所需的时间，第二条是实际放稳的时间。方块到达圆内后仍可能需要继续闭环控制和松爪。打开回放的 `.npz`，可以用 `release_started` 找到策略触发放置的帧，再用 `settle_frames` 和最终坐标核对成功判据。
