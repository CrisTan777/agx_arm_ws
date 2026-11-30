# 用 PiPER X 学 RLPD

IQL 实验收集的 1,200 回合里，有成功放置，也有过早松爪和走错方向。RLPD 把这份数据用到在线训练中，同时让机械臂继续在 MuJoCo 里试错。在可变目标放置任务里，我们测量有这份旧数据时，策略达到同一成功率需要多少次新交互。 [实验记录](RLPD_EXPERIMENT.md)

## 1. 一次交互和一次更新

机器人每轮从夹稳方块的状态出发。Actor 读取关节、末端、方块和目标的仿真状态，输出两个平面位置增量和一个松爪信号。触发松爪后，低层控制器负责降下和开爪。方块稳定停在目标 2.5 cm 范围内时，最后一步获得 1 分，其余步骤为 0。 [放置环境](../../tasks/pick_place/placement.py)

**交互**是执行一次动作并记录 `(s, a, r, s_next, terminal)`。每次决策推进 50 ms 的仿真。**更新**是从已记录的数据抽一批样本并调整网络权重。新版训练仍可反复抽到几千步前的经验。

| 方法 | 每次 Q 更新抽取的 128 行 |
| --- | --- |
| 纯在线 | 128 行来自本次训练的在线回放 |
| RLPD | 64 行来自固定数据，64 行来自本次训练的在线回放 |

固定数据包含 31,206 条转移。在线缓冲每次交互追加一行，装满后按环形顺序覆盖。两个缓冲分别抽样，使先验数据在训练前期和后期都占一半。抽样比例描述的是**训练批次**的来源，新增交互计数只由本次训练采集的步数决定。 [混合采样实现](replay.py) · [RLPD 论文](https://proceedings.mlr.press/v202/ball23a.html)

## 2. 双目标值与 Q 集成

这里使用五个独立初始化的 Q 网络。每个 Q 读取同一个状态和动作，各自输出长期回报估计。每个隐藏层的 LayerNorm 对这一个样本的隐藏特征做归一化。例如，输入隐藏层归一化前的三个激活值是 `[2, 4, 6]`，它们的均值是 4。减去均值后是 `[−2, 0, 2]`，再除以标准差并应用可学习的缩放和偏移。 [网络实现](policy.py)

每次 Q 更新时，从五个慢速目标网络里随机抽两个。当前 Actor 为下一状态抽样动作 `a_next`，两个目标网络对 `(s_next, a_next)` 打分。取较小值并计算普通折扣目标。

```text
target = r + 0.98 × (1 - terminal) × min(Qi_target, Qj_target)
```

假设两个目标值是 `0.60` 和 `0.45`，这一步还在搬运，`r = 0`，用于训练的目标就是 `0.98 × 0.45 = 0.441`。如果这一步成功并结束回合，目标就是 `1`。五个当前 Q 都拟合同一个目标。每次 Q 更新后，慢速网络向当前网络移动 `0.005` 的比例。此实现的熵项用于 Actor 更新，Q 的自举目标直接使用折扣价值。 [目标计算](policy.py) · [RLPD 论文](https://proceedings.mlr.press/v202/ball23a.html)

## 3. Actor 怎样从混合数据学习

Actor 在抽到的状态上生成自己的动作，再用五个当前 Q 的平均值给这些动作打分。它最小化 `alpha × log π(a|s) − mean(Q(s,a))`，在偏向高回报动作的同时保留探索。`alpha` 用目标熵自动调整。松爪原语接管后的动作固定，相关行用于训练 Q，Actor 和温度更新使用仍能选择动作的行。 [策略更新](policy.py)

用你已经学过的 IQL 对照理解。IQL 对数据里的记录动作算优势，再用优势权重训练 Actor 拟合动作。这里过去的动作参与 Q 回归，Actor 根据自己生成的动作在 Q 网络里的得分更新。两组在线实验都使用随机初始化的 SAC Actor。

**UTD** 是每次新交互对应的 Q 更新次数。本实验先用随机动作收集 512 步。随后每新增一步做两次 Q 更新，Actor 和温度在第二批数据上各更新一次。比如新增步数达到 1,000 时，两组各完成 `(1000 − 512) × 2 = 976` 次 Q 更新。RLPD 这时累计抽到 `976 × 64 = 62,464` 行旧样本，重复抽样包含在计数里。五个宽度为 96 的 Q 和 UTD 2 是本地 MuJoCo 实验使用的配置。 [训练循环](train.py)

## 4. 复现与验读

在仓库根目录运行，环境依赖沿用已有的 [MuJoCo、PyTorch 和绘图依赖](../requirements-chunks.txt)。如果还没有旧轨迹，可以先运行 IQL 的采集命令。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
prior=runs/piper-x-iql-placement/transitions.npz
if [ ! -f "$prior" ]; then
  .venv/bin/python -m sim.mujoco.algorithms.iql.collect --output "$prior"
fi
run=runs/piper-x-rlpd-repro
for seed in 9311 9312 9313; do
  for mode in online rlpd; do
    .venv/bin/python -m sim.mujoco.algorithms.rlpd.train "$mode" \
      --seed "$seed" --dataset "$prior" --run "$run"
  done
done
.venv/bin/python -m sim.mujoco.algorithms.rlpd.evaluate --run "$run"
```

两组都用 20,000 次新决策，每 1,000 步在同样的 24 个训练带验证试次上评估一次。80% 对应至少成功 20 次。首次达到门槛的步数只精确到这个采样间隔。最终用第 20,000 步的权重，在独立起点和目标上配对评估。留出带的目标距离更远。可以用 `--no-video` 只生成统计和图。

打开任一个种子的 `train.jsonl`，核对 `prior_rows / sampled_rows`。有网络更新后，混合组应是 0.5，纯在线组应是 0。再看实际运行的曲线，关注首次越过门槛的时间、后续回落，以及留出带的最终成功率。在逐回合记录里，`settled` 与 `success` 可以区分松爪后没放稳、已经放稳但位置超出容差这两种情况。
