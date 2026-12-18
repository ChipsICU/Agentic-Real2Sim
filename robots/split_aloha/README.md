# Split Aloha

独立整机机器人：底盘、升降、双臂与相机属于同一机器人；PiPER 是左右机械臂组件。任务从本目录引用机器人，不在任务资产内保存重复副本。共享机器人运行接口位于 `paths.py`、`cameras.py`、`attachments.py`，PiPER 随动线缆位于 `piper/`。

可整体复制的 Isaac Sim 6.2 仿真包。Piper 模型、材质、运动学代码和配置已内置，不再依赖其他仓库资源。目标机器仍需安装 Isaac Sim 6.2 和相应 GPU 驱动。

## 目录

```text
split_aloha/
├── assets/
│   ├── SplitAloha.usdc              # 整机外观及三路相机
│   ├── SplitAlohaPhysics.usdc       # PhysX articulation
│   ├── SplitAlohaPreview.usda       # 交互预览场景
│   ├── SplitAlohaSim.usda           # 物理仿真场景
│   ├── piper/                      # 内置 Piper USD、网格、材质和许可
│   ├── cad/                        # 整机重建素材
│   ├── surfaces/                   # 最终标签贴图
│   └── upstream/                   # 来源描述及校验资源
├── configs/
│   ├── aloha_config.json           # 整机、关节、升降、三路相机参数
│   ├── piper_config.json           # 内置 Piper 线缆和外观参数
│   ├── piper_preserved.json         # 内置 Piper 资源校验值
│   └── manifest.json               # 交付文件清单与校验值
├── scripts/
│   ├── run.sh                      # 启动入口
│   ├── install_deps.sh             # 安装额外 Python 依赖
│   ├── requirements.txt            # 固定依赖版本
│   ├── split_aloha.py              # 构建、预览、仿真、采集和验证
│   ├── aloha_*.py                  # 装配、外观、场景、物理、相机及 UI
│   └── piper/                      # 内置 Piper 运动学与几何代码
└── README.md
```

`assets/` 中的 JSON 是模型来源及几何元数据；用户运行参数集中在 `configs/`。运行生成的输出在自动创建的 `data/validation/robots/split_aloha/`，不属于交付资源。

## 移植与运行

将整个 `split_aloha/` 复制到目标机器，设置 Isaac 安装位置，然后执行（可在任意工作目录运行）：

```bash
export ISAAC_SIM_PATH=/path/to/isaac-sim
/path/to/split_aloha/scripts/install_deps.sh
/path/to/split_aloha/scripts/run.sh view
```

本仓库内默认使用 `../../.venv-isaac62/runtime/` 和 `../../.venv-isaac62/deps/`，已复制所需 SDK 和额外依赖，不读取外部仓库或用户缓存。单独复制本目录时，需显式设置 `ISAAC_SIM_PATH`，可用 `SPLIT_ALOHA_DEPS` 指定独立依赖目录。安装器保持 Isaac 自带的 NumPy、SciPy、USD 和 Warp 版本。

```bash
./scripts/run.sh view --physics       # PhysX 驱动交互
./scripts/run.sh view --demo          # 双臂、夹爪、升降演示
./scripts/run.sh build                # 使用当前配置重建并验证
./scripts/run.sh verify               # 检查几何、相机和资源引用
./scripts/run.sh capture --frames 30  # 三路 RGB-D 采集
```

上述相对路径命令在 `split_aloha/` 下执行。`view` 不加 `--frames` 时持续运行。

## 当前参数

- 双臂 J1–J6 和夹爪初始值均为 0；lift offset 为 -0.6 m，范围 [-0.6, 0] m。
- 相机杆长 640 mm，CAD RGB 镜头中心距杆底 110 mm。
- 三台 Orbbec Dabai DC1：`camera_l`、`camera_f`、`camera_r`。
- 三台相机 Translation X 均为 **25 mm**；前相机 Rotation X 为 **-10°**。其余位置和角度偏移为 0。
- 彩色 640×480、深度 640×400，六组内参采用用户提供值；频率为 30 fps 仿真时间，墙钟速度取决于渲染性能。

`Dabai DC1 | Camera controls` 支持位姿、内参、裁剪面、视锥调整。`Save settings` 保存到 `configs/aloha_config.json` 和 `assets/SplitAloha.usdc`；`Save RGB + depth` 保存 PNG、深度 NPY 和标定记录到 `data/validation/robots/split_aloha/captures/`。

位姿调整使用相机局部坐标：X 向右、Y 向上、-Z 向前；JSON 平移单位为米，UI 为毫米，旋转为度。调整的是光学坐标，不移动 CAD 外壳。深度为光轴 Z 深度，非有限值表示无返回。未提供畸变系数及 RGB/深度外参，默认零畸变、光学系重合；UI 可调整深度相对位姿。视锥为 UI 叠加，不进入采集图像。

## 坐标与范围

模型使用米、Z 向上、+X 向前、+Y 向左，机器人路径为 `/World/Robot`。直接打开 `assets/SplitAlohaPreview.usda` 可检查外观；直接打开 `assets/SplitAlohaSim.usda` 可使用 PhysX。物理资产采用嵌套刚体及 resetXformStack，改变整机位置时应通过 articulation root pose 处理。

底盘固定，轮子为外观，未接入行走/导航。质量、摩擦和驱动参数未做实机辨识，自碰撞关闭。拖链和线缆为运行器更新的随动外观，不计算柔性动力学。RGB-D 未模拟真实噪声，雷达仅有外观。

CAD 与照片来自用户。Piper 资源及许可位于 `assets/piper/`，其来源数据保持原样，内置代码只调整目录引用；USD 的贴图路径改为包内相对路径。上游来源记录位于 `assets/upstream/manifest.json`。原始 `piper/` 目录未修改。
