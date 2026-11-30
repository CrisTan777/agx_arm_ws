# PiPER X 腕部双目视觉与残差 PPO

机械臂每次从同一个预抓取区中心起步，方块的位置会变。它先用装在夹爪侧面的两只镜头找方块，然后下降、闭爪和抬升。这个实验的目标是把方块抬到 **8.5 cm**，同时保持双侧接触 **0.5 秒**。先看流程和一段回放，再结合 [PPO 原理教程](PPO_TUTORIAL.md) 看策略如何更新。

## 1. 确认相机怎么装

仓库里的 Xacro 把 **奥比中光 DaBai DC1** 装在 `gripper_base` 侧面的支架上。`camera_stand_joint` 的平移是 `(-34, -1, +22) mm`，安装座绕 `Y` 转 `-1.22 rad`。`camera_link` 从安装座再平移 `(+10.6, 0, +12.5) mm`。MuJoCo 使用这条装配链，左右光心在 `camera_link` 的 `Y=-20 mm` 和 `+20 mm`，镜头沿 `+X` 看出去。彩色相机 `wrist_rgb` 取 Xacro 的彩色光学坐标系。 [相机装配 Xacro](../../../../src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/urdf/piper_x_with_camera_description.xacro) · [MJCF 生成器](../../robots/piper_x.py)

查看器里的 `wrist_ir_left` 和 `wrist_ir_right` 对应两路 IR 光心。本实验把这一对视角渲染成彩色，用橙色区域做匹配。模型使用平行光轴、40 mm 基线、暂定 50° 垂直视场及 `128×96` 图像。真机的左右图像是红外图，已有 ROS 取流脚本目前发布彩色图。实机复现需要左右 IR 同步取流、内外参和红外匹配算法。 [工作区相机说明](../../../../README.md#腕部相机dabai-dc1)

## 2. 从两张图算出一个三维点

先在左右两张图上各找一次橙色区域，对选中的像素求平均坐标。方块越近，两张图上的横坐标差越大。这里的镜头名沿用 Xacro，图像横坐标向右增大，所以代码用 `d = u_right - u_left`。

```text
f = 96 / (2 × tan(50° / 2)) ≈ 102.94 px
B = 0.04 m
d = u_right - u_left
深度 Z = f × B / d
```

如果两个质心横坐标分别是 `22 px` 和 `46 px`，深度就是 `102.94 × 0.04 / 24 ≈ 0.172 m`。再用左图质心相对图像中心的偏移，还原横向和纵向坐标。相机随腕部一起运动，所以每次都用当时的关节位置，通过正运动学把这个三维点变换到机械臂基座系。 [颜色提取](../../tasks/pick_place/vision.py) · [双目定位](../../tasks/pick_place/wrist_lift.py)

两个视图各至少要找到 8 个像素，质心纵坐标相差至多 4 px，视差至少 3 px，深度在 65–320 mm 内，才接受该点。左右质心可能对应方块不同的可见表面，遮挡或裁边时会产生偏差。控制每秒执行 20 次，每秒采两路图像各 10 帧，两次采样间复用前一帧估计。

## 3. 从三维点到一次抓举

视觉 IK 在第 0、2、4、6、8 个控制帧用有效视觉点更新抓取平面目标。遇到缺帧就沿用上一个已接收的目标，从未收到目标则沿用预抓取区中心。进入闭爪阶段后锁住名义平面坐标，按原抓举节拍继续执行。

视觉残差 PPO 从同一条名义轨迹出发。Actor 输入 22 个数，包括关节角、夹爪开度、当前目标与 TCP 的相对偏移、当前开口指令、任务进度、名义目标与上一指令的偏移、视觉点相对 TCP 的偏移、视觉有效标志和两个区域的面积尺度。相机坐标来自机器人正运动学。奖励和成功计数使用 MuJoCo 的方块高度及接触状态。作对照的状态残差 PPO 共用视觉 IK 名义轨迹，Actor 和 Critic 使用旧版抓举的 27 维仿真状态观测。

```text
执行目标 = 视觉 IK 的名义目标 + 动作上限 × PPO 输出
动作上限 = [23, 23, 15, 10] mm，对应 X、Y、Z 和夹爪总开口
```

例如 PPO 输出 `[-0.20, 0.10, 0, -0.30]`，这一帧会在 `X` 上减 4.6 mm、在 `Y` 上加 2.3 mm，并把开口缩小 3 mm。目标还要经过抓举工作区和开口限幅，再由 IK 和关节位置环执行。把 PPO 输出设为四个零，就得到同一个视觉 IK 控制律。 [抓举任务与限幅](../../tasks/pick_place/lift.py) · [PPO 训练](train.py)

## 4. 复现与读回放

从工作区根目录执行，现有 `.venv` 包含训练和绘图依赖。需要重建环境时可复用 [项目依赖文件](../act/requirements.txt)。`MUJOCO_GL=egl` 用于无窗口渲染，两次训练和评测分别创建输出目录。

```bash
export MUJOCO_GL=egl
WRIST_RUN=runs/piper-x-ppo-wrist-repro
.venv/bin/python -m sim.mujoco.robots.piper_x --build-only
.venv/bin/python -m sim.mujoco.algorithms.ppo.train visual-residual --run "$WRIST_RUN" --updates 65 --envs 8
.venv/bin/python -m sim.mujoco.algorithms.ppo.train oracle-residual --run "$WRIST_RUN" --updates 65 --envs 8
.venv/bin/python -m sim.mujoco.algorithms.ppo.evaluate_wrist --run "$WRIST_RUN"
.venv/bin/python -m sim.mujoco.algorithms.ppo.report --run "$WRIST_RUN"
```

训练日志按策略步数记录回报和验证成绩，`best.pt` 先按验证成功数选取，平局再比平均回报。评测使用独立种子，三种方法在每组里共用完全相同的方块坐标、摩擦和图像扰动。回放右边是同步左右图，青圈是各自检测到的像素质心。`Stereo: valid` 表示整对质心通过视差校验，`Target: tracked` 表示该次抓取已锁存过视觉目标。`npz` 记录每步动作之前的质心、三维点、名义平面目标、残差动作与方块真值。三维点缺失以 `NaN` 表示。

## 5. 本次结果

两版各采样 `41,600` 个控制步，用种子 `7174` 的 20 个固定起点验证。视觉版选中第 20 次更新，状态版选中第 60 次，两者的验证成功数均为 `20/20`。下表来自测试种子 `7336`，每种条件抽取 60 个相同分布的新方块位置。摩擦乘数同时施加于方块和指尖，亮度系数乘在左右图像像素上。遮挡在第 0–4 控制帧之间随机开始，持续 6 个控制帧，覆盖图像左侧三分之二。

| 条件 | 摩擦乘数 | 亮度系数 | 遮挡 | 视觉 IK | 视觉残差 PPO | 状态残差 PPO |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 标称 | 1.00 | 1.00 | 无 | 60/60 | 60/60 | 60/60 |
| 训练范围内的新起点 | 0.40–1.15 | 0.70–1.15 | 无 | 57/60 | 57/60 | 57/60 |
| 低摩擦 | 0.23–0.39 | 1.00 | 无 | 58/60 | 59/60 | 59/60 |
| 暗图像 | 1.00 | 0.36–0.55 | 无 | 49/60 | 50/60 | 49/60 |
| 局部遮挡 | 1.00 | 1.00 | 有 | 57/60 | 57/60 | 53/60 |
| 组合扰动 | 0.23–0.39 | 0.36–0.55 | 有 | 49/60 | 48/60 | 47/60 |
| 合计 | | | | 330/360 | 331/360 | 325/360 |

逐次配对后，视觉 PPO 有 4 次在视觉 IK 失败的起点成功，也有 3 次在视觉 IK 成功的起点失败。这组数据中，两者整体表现接近。暗图像下，视觉 PPO 的 10 次失败都没能在闭爪前获得有效视觉目标。组合扰动下，12 次失败中有 9 次出现同样的情况。状态残差 PPO 的名义轨迹也来自视觉定位，表中的状态版成绩衡量的是换掉残差策略观测后的表现。三种方法共执行 1,080 次，仿真警告为零。

- [训练曲线](../../../../runs/piper-x-ppo-wrist-lift/benchmark/training.png) · [配对评测图](../../../../runs/piper-x-ppo-wrist-lift/benchmark/benchmark.png) · [逐次 JSON](../../../../runs/piper-x-ppo-wrist-lift/benchmark/results.json)
- [同起点视觉 IK](../../../../runs/piper-x-ppo-wrist-lift/benchmark/paired_visual-ik.mp4) · [同起点视觉残差 PPO](../../../../runs/piper-x-ppo-wrist-lift/benchmark/paired_visual-residual.mp4) · [同起点状态残差 PPO](../../../../runs/piper-x-ppo-wrist-lift/benchmark/paired_oracle-residual.mp4)
- [视觉残差 PPO 失败回放](../../../../runs/piper-x-ppo-wrist-lift/benchmark/failure_visual-residual.mp4) · [成功回放的数据轨迹](../../../../runs/piper-x-ppo-wrist-lift/benchmark/paired_visual-residual.npz)

同起点回放选用了低摩擦组的第 15 号试次（从 0 起算）。视觉残差 PPO 在接近阶段获得了双目抓取目标，并完成抓举。可以打开相邻的 `npz`，找出双目点首次从 `NaN` 变为有效值的时刻，再对照动作和名义目标。所有训练产物、录像和评测数据都在工作区的 `runs/` 下。

指定同一份视觉残差 PPO 权重继续做暗光、同色物体和丢帧实验。 [腕部视觉鲁棒性实验](WRIST_ROBUST_TUTORIAL.md)
