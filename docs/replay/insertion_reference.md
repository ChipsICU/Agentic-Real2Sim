# 插入示范的几何重建与力估计

这里记录 `episode_0` 的历史运动学参考、简化动力学和力估计方法。运行当前 PhysX 流程请看[插头插入](../tasks/peg_insertion.md)。

输入为项目根目录 `data/real/peg_insertion/data/episode_0.hdf5`。1500 帧，30 Hz，共 50 秒；前 7 列为左臂六关节与夹爪，后 7 列为右臂。未改写原始 HDF5、机器人资产或原有随机任务默认配置。

## 已生成的结果

历史结果保存在 `data/runs/peg_insertion/`。

- `comparison.mp4`：左侧原始前相机、右侧 Isaac Sim，原速同步 1500 帧。
- `third_person.mp4`：使用 `view.sh` 默认 `/World/Overview` 相机的独立视频，保留 config.json 中的完整位姿、焦距、光圈和 16:9 画面；同样为 1500 帧、30 Hz。两份视频均附全过程按压力曲线和当前时刻指示。
- `end_effector_force.png`、`end_effector_force.csv`：0–50 秒的有符号末端 **Fx、Fy、Fz 模型估计**，含搬运段放大图。采用世界坐标系，表示环境/插头作用于末端，+Z 向上。
- `end_effector_wrench.npz`、`force_report.json`：60 g 插头负载、质心加速度、切向/向心分量、抓持负载过渡权重与符号约定。该文件目前只估计三维力，不估计三维力矩。
- `contact_correction.npz`、`contact_report.json`：逐帧保留原始与接触约束后的 qpos、指尖高度、插头顶面高度、修正位移和作用区间。
- `replay.usda`：完整双臂关节轨迹、估计的插头运动及物体布局，可播放、拖动时间轴。依赖包内原有资产，不能单独搬走这个 USD 文件。
- `reconstruction.npz`：保留全部原始 qpos、action、qvel、SDK effort，同时另存拟合力矩和标定力曲线。夹爪开口转换为每指半行程，原始夹爪反馈力矩不转换为牛顿。
- `report.json`、`fit.png`：模型、参数、逐关节误差、相机投影误差、物体坐标、来源哈希与局限。
- `dynamics.npz`、`dynamics_report.json`：240 Hz 连续积分的简化接触动力学，包含实际模拟位置、力及电机驱动力矩。
- `visual_states.npz`、`scene_report.json`：USD 动画使用的连杆与插头变换及来源。
- `validation.json`：原始数据保真、正运动学、模拟峰值力、跟踪误差与视频时长/帧数校验。

这里包含两种不同结果：**Isaac 动画使用记录轨迹与明确保存的接触约束 IK 修正；MuJoCo 连续积分检验原记录参考轨迹跟踪和简化接触受力。** 动画不是自由动力学仿真，简化动力学也不是完整插头碰撞仿真。不能把二者合称为已验证的完整物理复现。

按压穿模修正使用实际可见的两指网格：在松爪后靠近插头的区间，求所有指尖网格顶点的最低高度，使其至少位于插头顶面以上 0.3 mm；法向修正包络经保守平滑后，以保持腕部姿态的 IK 实现，各连杆仍满足 FK。当前最大原始穿入约 22.89 mm，最大法向修正约 23.19 mm、单关节修正约 0.05228 rad。原始 HDF5 和 `reconstruction.npz` 中 qpos 不变。此约束只检查该段夹爪相对插头顶面的接触，不等于全场景三角面碰撞求解。

## 生成几何参考

```bash
./scripts/python.sh -m envs.peg_insertion.real_replay.reconstruct   data/real/peg_insertion/data/episode_0.hdf5 --output data/validation/insertion_reference
./scripts/python.sh -m envs.peg_insertion.real_replay.scene data/validation/insertion_reference --reference
./scripts/python.sh -m envs.peg_insertion.real_replay.render data/validation/insertion_reference --reference
```

`reconstruct --fps`、`--peak-force`、`--press-start`、`--press-end` 可改参数。默认按压窗口为帧 835–1058，来自该录像的人工观察。相机/物体像素标注和动作阶段也是 **episode_0 专用**，换另一条数据需要重新标注，不能直接宣称通用重建。

## 数学模型和参数来源

机器人使用包内 PiPER MJCF 的连杆、关节轴和惯性。关闭模型原有的理想重力补偿后，计算

\[
\tau_{\rm nominal}=M(q)\ddot q+C(q,\dot q)\dot q+g(q),\qquad
\tau_{\rm motor}=\tau_{\rm nominal}-J(q)^T f_{\rm environment}.
\]

导数采用 Savitzky–Golay 局部三次平滑，避免直接差分放大量化噪声。自由运动段拟合每个 SDK 估计力矩通道的名义逆动力学系数、速度项、Coulomb 项、偏置和 Dahl 摩擦记忆。Dahl 状态按位移而非经过的时间更新，因此停止后可以保留摩擦状态。自由运动段每五帧留一帧检查；这是同一轨迹内的交错验证，不是新任务上的独立泛化验证。

法向接触使用单边 Kelvin–Voigt 模型：

\[
\delta=\max(z_0-z_{\rm tip},0),\quad
F_z=\begin{cases}\max(k\delta-c\dot z_{\rm tip},0),&\delta>0,\\0,&\delta=0.\end{cases}
\]

用户补充插头质量 **0.060 kg** 后，搬运段采用刚体质心加速度
`a_COM = a_wrist + alpha × r + omega × (omega × r)`，以及插头对末端的反作用力
`F_payload = m * (g - a_COM)`。质心假设位于插头几何中心，重力取世界 `[0,0,-9.80665] m/s²`。
静止抓持因此产生 `Fz = -0.588399 N`；按压为正向反力，峰值仍保持用户给定 `+41.7 N`，不再重复叠加重量。
抓取/释放的负载转移用 0.2 秒平滑过渡，未知的线缆力和碰撞冲击不包含在估计中。
简化动力学通过质心雅可比 `J_COM.T @ F_payload` 加入这项规定负载；它仍不等同于自由插头的耦合碰撞仿真。

拟合接触起点与阻尼比，再用 **用户给定的 41.7 N** 确定刚度尺度；通过 `-J_z^T F_z` 拟合 SDK 电流估计力矩的有效观测增益。SDK 力矩有 N·m 单位，但不是独立力矩传感器测量，也没有扣除重力、摩擦或惯性，故不能直接做 `pinv(J.T) @ effort` 并把结果当作实测接触力。

模型惯性和 SDK 固定电流系数都可能有误差，所辨识的系数是**有效观测模型参数**，不能据此修改真实机器人的电流标定。纯竖直力对部分关节不可观，未拟合的侧向力和腕部力矩保留在残差中。原始 SDK 力矩与名义模型的实际电机驱动力矩分别输出，未冒充同一个量。

连续动力学使用 240 Hz 积分和计算力矩跟踪器（Kp=2500、Kd=100），仅初始时设置一次状态，之后施加电机力矩和 `J.T @ F` 反作用力。目标是检查在标定接触环境下能否跟踪记录动作，并非重放原始 action 验证真实机器人控制器。

## 几何估计与不能保证的部分

结合抓取/按压时的正运动学、前相机手工像素标记、插排与托架轮廓以及包内几何尺寸，联合优化相机外参、物体 XY 和机器人高度。相机内参沿用包内工厂值；绝对桌高设为 0.77 m，作为世界坐标约定。`report.json` 给出全部标记、假设、投影残差和最终坐标。

插头抓取段采用固定手爪相对变换，松爪后的姿态和最终约 5 mm 下移由图像估计。**HDF5 没有插头位姿真值、连续六维力、传感器时间戳或真实刚度**，因此这部分不是测量真值。接触模型中的有效末端位移不能直接解释为插入深度：它还包含未辨识的柔顺、几何与运动学误差。

当前结果适合查看该条示范、比较轨迹及进行有明确假设的受力拟合；不能承诺物理上“一模一样”。尤其 41.7 N 是标定输入，模拟峰值接近它是数值一致性检查，不能视为独立验证。动态模型未包含完整插脚侧碰撞、抓持滑动、线缆张力、接触力矩和实际驱动器闭环。
