# 笔记本电脑合盖

## 动态回放

将左右臂示范放到 `data/real/close_laptap/data/left.hdf5` 和 `right.hdf5`。目录沿用采集时的拼写。每条记录 500 帧，按 30 Hz 回放约 16.67 秒。

```bash
./scripts/close_laptop.sh replay --episode both --output data/validation/laptop_dynamic
./scripts/close_laptop.sh view --episode left --output data/validation/laptop_dynamic
./scripts/close_laptop.sh render --episode right --output data/validation/laptop_dynamic
```

`--episode` 可选 `left`、`right` 或 `both`。回放会在输出目录中按手臂分组保存结果。查看和渲染时仍传入父目录。两组均检查关节跟踪、实际接触与合盖保持，未设置力目标。详见[回放结果](../replay/results.md)。

配置在 `env_cfg/close_laptop.json`。`episodes.left` / `episodes.right` 的环境、物体位姿、升降安装高度修正、相机和盖板角度各自独立。黑色屏幕边框由 `appearance.bezel_color_linear` 和 `bezel_roughness` 控制；显示区继续使用黑色反射玻璃，外壳保留源模型材质。

## 桌子与机器人位置

`layout.robot_translation_m` / `robot_yaw_deg` 定义机器人摆放坐标系。每组的 `environment.table_pose_in_robot.translation_m` 是桌体原点在该坐标系下的三维位置；`yaw_deg` 是桌体相对朝向。默认机器人 +X 方向朝向桌子，因此调小相对 X 会让桌子靠近机器人。相对坐标不包含 CAD 根节点原生偏移。

| 示范 | 相对平移 X、Y、Z（m） | 相对 yaw（°） | 对应世界桌体 X、Y（m） |
| --- | --- | --- | --- |
| left | 0.821971、0.021645、0 | -89.0252 | -0.021645、-0.028029 |
| right | 0.854987、0.000480、0 | -92.1743 | -0.000480、0.004987 |

这些值由各自第三视角的近侧桌边拟合，固定台面尺寸 1 × 0.6 m、高度 0.77 m，像素残差约 4–5 px；不是实测外参。`table_alignment` 保留选点与拟合结果，`envs/close_laptop/alignment.py` 提供复算函数。微波炉保留其独立桌体世界坐标配置。改变桌体不会自动重标定盖板或机器人接触点；物体世界位姿仍由 `laptop_translation_m` / `laptop_yaw_deg` 控制。

## 历史几何参考

以下接触修正、视频与模型力描述用于解读 `data/runs/close_laptop/` 的历史文件。动态回放由 PhysX 积分，验收方法见[任务约定](../reference/task_contract.md)。

```bash
./scripts/close_laptop.sh reference --episode left --output data/validation/laptop_reference
./scripts/close_laptop.sh view --reference --episode left --output data/validation/laptop_reference
```

### 接触重建

旧回放独立播放关节与图像估计的盖板角，导致未接触时合盖、夹爪穿过盖板。当前实现从完整可见网格提取每个组件的凸包，包含腕部附件和两根夹爪；排除继承隐藏的几何、guide 和 Collision 网格。盖板是有厚度、有边界的长方体，接触计算包含前缘和侧缘，不能仅检查末端原点或无限平面。

盖板单调下降的初始估计来自夹爪的非穿透包络，再对接触开始、闭合停止做平滑处理，通过有界逆运动学修正实际渲染关节。左右接触区间分别为帧 150–380、166–302；两组的第 180 帧（6 秒）都必须接触。接触间隙目标为 0.3 mm；必要时局部增大到小于 1 mm 以消除帧间插值穿透。进入和退出接触前后平滑过渡 10 帧。原始图像估计角仍保存作对照，没有将重建角度当成编码器测量。

`contact_reconstruction.npz` 保存关节修正量、原始刚体位姿、原角度先验、逐帧接触间隙和盖板上的最近接触点。`contact_geometry.*` 保存验证所用几何，`contact_validation.json` 检查所有可见组件相对盖板、底座的穿透：每两个原始帧之间增加 3 个检查点，共 1997 个时刻。验收接触间隙上限 1 mm、穿透上限 0.5 mm；报告同时给出实际最大值。这是几何约束重建，尚不是机械臂与电脑的 PhysX 接触动力学仿真。

### 视频和对齐

输出位于 `data/runs/close_laptop/left/`、`right/`：

| 文件 | 内容 |
| --- | --- |
| `front.mp4`、`left_wrist.mp4`、`right_wrist.mp4` | 640 × 480 仿真相机 |
| `third_person.mp4` | 1280 × 720 第三视角，不加文字 |
| `front_comparison.mp4`、`left_comparison.mp4`、`right_comparison.mp4` | 左侧原始 RGB、右侧对应仿真，同帧比较 |
| `third_comparison.mp4` | 左侧独立实拍第三视角、右侧仿真，2560 × 720 |
| `recording.npz`、`visual_states.npz` | 原始数组、派生回放关节与刚体变换、接触重建盖板角、原始时间 |
| `contact_reconstruction.npz`、`contact_geometry.*`、`contact_validation.json` | 修正明细、可见组件凸包、完整接触及帧间穿透检查 |
| `report.json`、`render_report.json`、`validation.json` | 生效配置、来源校验、渲染参数及验证结果 |

四台相机均以 2 倍分辨率渲染后缩小，16 个渲染子帧，直接光与反射各 32 样本，H.264 CRF 16。视频无底部文字条。左右腕相机沿用共享内参及安装关系，随派生回放关节移动。front 相机使用每组拟合的机器人坐标系下外参。

外部第三视角并非硬件同步：实拍帧约为 HDF5 帧加 74（left）或 51（right），由运动相关性近似确定；right 原视频先逆时针旋转 90°。right 实拍只覆盖回放的前 458 帧，最后 42 帧比较视频左侧留黑，不重复实拍帧。`third_view_mapping.npz` 逐帧标记有效参考范围。手持相机后续移动未跟踪，不能将整段像素差当作接触误差。

单一第三视角偏移无法保证全程精确对应。判断末端接触位置时优先使用 HDF5 的 front / wrist 同帧比较及三维接触验证；旧图像配准残差仅表示原静态拟合质量。本次接触修正后，原特征点的全量投影 RMS 为 left 6.73 px、right 28.95 px（旧静态拟合分别为 1.85 px、1.11 px）。因此本次解决了几何接触约束，但并不宣称逐像素复现真机；right 的外观对齐误差仍明显，后续应通过重新标定物体/相机/夹爪几何改善，不能再独立改动盖板角破坏接触。接触修正前的 6 秒对比帧保存在 `data/validation/close_laptop/contact_revision/`，修正后的关键帧保存在各运行目录的 `preview/`。

### 力数据与物理范围

`forces/model_force.npz`、`.csv` 及 `force_and_effort.png` 与新回放逐帧对应。模型使用源包的慢速开启 6 N、关闭 2–3 N 先验，标称关闭力 2.5 N、边缘作用臂 0.225 m；等效力方向垂直于盖板，数据包含世界坐标分量及假定边缘作用点。只有已接触且盖板正在下降的时刻才输出模型载荷，停止后不推断保持力。另存几何重建接触点、实际作用臂及假设垂直盖板方向的模型接触力，与等效边缘力区分。

**这些是模型推导值，非末端实测力，也不是 SDK effort 反演或 PhysX 求解的接触力。** 当前原始 HDF5 没有末端力传感器或盖板编码器。曲线受重建角度、导数平滑、接触点和受力方向假设影响。

`data/runs/close_laptop/physics/` 单独保存固定底座铰链的 PhysX 动力学检查、轨迹和力图。该夹具由力矩推动，检查开启、静摩擦和关闭响应，不与 16.67 秒的示范同步，也不代表机械臂接触闭环已验证。来源的质量分配、COM、惯量及摩擦近似限制保存在资产物性文件与夹具报告中。

归档位于 `data/archives/close_laptop/`：当前源码和必要资产一份快照，正式结果保留在上述目录，校验清单关联两者。

## 静态场景预览

`laptop` 使用独立的 [静态场景配置](../../env_cfg/laptop.json)。屏幕边框在场景层设为黑色，保留原始模型。

```bash
# 生成场景并检查模型依赖、桌面支撑及开盖角度
./scripts/laptop.sh scene

# 打开交互查看窗口
./scripts/laptop.sh view

# 渲染第三视角和 front 相机
./scripts/python.sh scripts/preview_scene.py --config env_cfg/laptop.json --views overview camera_f
```

结果在 `data/validation/previews/laptop/`：`scene.usda` 为组合场景，`overview.png` 和 `camera_f.png` 为预览，`validation.json` 为静态验证结果，`scene_config.json` 与 `render_settings.json` 保存配置。

`env_cfg/laptop.json` 中 `layout.laptop_translation_m` 和 `layout.laptop_yaw_deg` 控制摆放，`lid.initial_deg` 控制开盖角度，0° 为合盖。默认底面位于 0.77 m 桌面，初始角度 105°，可配置范围 0–135°。配置的 `overview` 为第三视角；front 相机保持共享机身安装位置及内参，朝向笔记本附近。

当前不推进物理，播放时间轴也不会执行关节控制。静态验证不表示机器人接触、力响应或操作成功率已经验证。源模型物性及来源见 [资产说明](../../assets/tasks/laptop/README.md)。
