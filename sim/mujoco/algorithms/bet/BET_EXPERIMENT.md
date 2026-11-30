# PiPER X 绕立柱实验

方块和托盘之间加了一根固定立柱。脚本专家把同一个方块分别从立柱两侧送进同一个托盘。共采集 76 个起点、152 条示范，64 个起点用来训练，12 个起点用来验证。同一起点的两条路线放进同一个数据分区。BeT 和 MLP 共用数据、观测、动作标准化和决策时刻。MLP 每次用当前观测做平方损失回归。BeT 使用观测历史、24 个动作簇和连续偏移。两种策略都训练 3000 步，使用最后一步的权重。原理和形状变化见 [BeT 教程](BET_TUTORIAL.md)。

## 闭环结果

在 20 个新起点上分别跑 MLP、取最大概率类别的 BeT，以及在转运起点按概率采样类别的 BeT。每个起点的采样模式重复 8 次。成功判据要求方块从立柱一侧通过、全程无立柱接触，并稳定留在托盘内。接触按 MuJoCo 的 `2 ms` 物理步检查。内外侧由方块中心第一次越过立柱所在的 Y 中线时的 X 坐标确定。

| 方法 | 成功试次 | 接触立柱 | 成功内侧 / 外侧 | 同一起点成功走出两侧 |
| --- | ---: | ---: | ---: | ---: |
| MLP 平方损失回归 | 0/20 | 20/20 | 0 / 0 | 0/20 |
| BeT 取最大概率类 | 20/20 | 0/20 | 10 / 10 | 0/20 |
| BeT 在分岔处采样 | 152/160 | 8/160 | 77 / 75 | 20/20 |

MLP 的 20 次都把方块放进托盘，但每次都接触了立柱。单看放置数会漏掉这类失败。采样 BeT 有 8 次接触立柱，其中 7 次取了同一类别。这 20 个测试起点覆盖了示范区域内的新位置。立柱、转运时刻和两条专家路线的形状固定，采样也固定在第 100 帧。任务测试的是相同观测下的两种已示范动作选择。

## 对着一组回放看因果关系

试次 0 的方块起点是 `(43.82 cm, −2.22 cm)`。两次 BeT 得到相同的类别概率，只更改采样种子。一次选中类别 `9`，方块在 `X=32.66 cm` 过线，另一次选中类别 `0`，在 `X=50.49 cm` 过线。MLP 在 `X=41.82 cm` 过线，立柱中心在 `X=41.9 cm`。这些类别编号来自本次 K-means 和随机种子。

- [顶视轨迹图](../../../../runs/piper-x-bet/benchmark/routes.png) · [逐试次 JSON](../../../../runs/piper-x-bet/benchmark/results.json)
- [BeT 内侧视频](../../../../runs/piper-x-bet/benchmark/bet_inner.mp4) · [BeT 外侧视频](../../../../runs/piper-x-bet/benchmark/bet_outer.mp4) · [MLP 接触对照](../../../../runs/piper-x-bet/benchmark/mlp.mp4)
- [示范清单](../../../../runs/piper-x-bet/manifest.json) · [训练日志](../../../../runs/piper-x-bet/train.jsonl) · [权重](../../../../runs/piper-x-bet/weights.pt)

## 复现

在工作区根目录使用现有 `.venv`。BeT 使用与 MLP、Diffusion 相同的 [Python 依赖](../requirements-chunks.txt)。默认训练在可用时使用 CUDA，闭环评估默认使用 CPU。

```bash
BET_RUN=runs/piper-x-bet-reproduction
.venv/bin/python -m sim.mujoco.datasets.collect_detours --run "$BET_RUN"
.venv/bin/python -m sim.mujoco.algorithms.bet.train --run "$BET_RUN"
.venv/bin/python -m sim.mujoco.algorithms.bet.evaluate --run "$BET_RUN"
.venv/bin/python -m sim.mujoco.algorithms.bet.report "$BET_RUN/benchmark/results.json"
```

第一次执行会生成含立柱的 `build/piper_x_mujoco/scene_detour.xml`。`demonstrations.npz` 保存动作、实测状态、方块轨迹和初始腕部图像。每段评估视频旁的同名 `.npz` 保存执行轨迹。数据和运行产物位于 Git 忽略目录 `runs/`。
