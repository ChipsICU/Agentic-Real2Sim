# 任务的物理复现与专家采集约定

适用于 `peg_insertion`、`close_microwave`、`close_laptop`，也是新增任务的验收要求。

## Replay 和 expert 的职责

**Replay 是对一条真实操作的重建和辨识。** 输入 HDF5 同步图像、机械臂关节和已有的电机 effort 数据；估计初始布局和接触条件，在明确的物理模型内拟合，然后从初始状态做完整动力学仿真。HDF5 时序是执行依据，随手拍的第三视角只辅助初始摆放，不要求逐帧一致。仅有静态摆放、物体角度关键帧、几何接触或能播放的视频都不算完成 replay。

原始记录必须保留。视频推断、模型辅助插值、先验参数、关节修正以及拟合结果分别记录来源。每帧修改物体位姿来追随视频不属于动态 replay。默认 `recorded_timing` 协议验收完整源时轴、实际关节跟踪、真实接触、任务完成及给定的力峰值。粗略角度和图像误差保留为诊断，不能当作密集实测真值；只有显式选择 `measured_visual_track` 才把可靠实测轨迹作为硬性门槛。最后到达同一个位置不能替代完整时序检查。

**Expert 是基于当前场景状态的自主控制。** 输入当前物体位姿、目标、机械臂状态及接触反馈，生成关节运动指令，完成任务并撤离。不得读取 replay 的示范关节序列、源帧号或按示范时钟推进。允许复用 replay 已验证的场景、资产和物理参数，不能复用示范动作充当规划。

当前合盖／关门专家读取仿真场景真值，通过 IK 和接触反馈产生动作；尚未实现从 RGB-D 在线估计状态的感知策略。其初始机械臂姿态是 IK 计算的预接触姿态，完整回归必须审计该姿态是否无碰撞。插入专家执行抓取、转移、浅插、松爪、按压、撤离及静置检查。

## 物理模型与适用范围

| 任务 | 公共实现 | 建模内容 | 主要限制 |
| --- | --- | --- | --- |
| 插头插入 | `envs/common/physics/insertion.py` | PhysX 刚体接触，加局部轴向插入阻力；阻力只阻碍插入，上移时停止施加 | 2 mm 横向范围与直立条件是简化；没有独立拟合插孔弹片、线缆或侧向装配力 |
| 合笔记本 | `envs/common/physics/laptop.py`、`hinge.py` | 单自由度铰链、隐式库仑摩擦、有效恒定负载；补偿原生重力以避免重复计入 | 质量分配、惯量和慢速摩擦是先验；恒定有效负载不能保证全角度、高速度条件准确 |
| 关微波炉 | `envs/common/physics/microwave.py`、`engagement.py`、`hinge.py` | 单自由度门铰链、阻尼、弹开弹簧、门钩压入阻力及闭锁状态 | 门钩是等效接触模型；闭锁是状态切换，当前关门任务不验证开锁、磨损或迟滞 |
| 工具盒抽拉 | `envs/common/expert/manipulation_scene.py`、`manipulation_runtime.py` | 保留源滑轨及限位；机器人双指接触驱动，附加被动滑动阻力 | 外壳固定；1.15 N 滑动阻力为先验，未完成独立标定 |
| 电脑电源线插合 | 同上 | 自由插头刚体、原插口碰撞；从桌面抓取至插入，松手后保持 | 无吸附或导向关节；线缆仅随姿态显示，无张力 |

## 公共模型和任务接口

| 位置 | 职责 |
| --- | --- |
| `envs/common/physics/` | 铰链摩擦、门闩弹性、轴向插入阻力、接触几何及组合模型 |
| `envs/common/replay/observations.py` | 视频标注与机器人数据的观测重建、来源和时间同步 |
| `envs/common/replay/identify.py` | 完整前向仿真候选、误差比较、参数导出 |
| `envs/common/expert/hinge.py` | 根据当前状态自主生成关门／合盖动作 |
| `envs/peg_insertion/expert/runtime.py` | 自主插入策略，调用公共插入阻力 |
| 各任务 `config.py` | `EXPERT: ExpertInterface` 和 `load_config()` |
| `scripts/collect_data.py`、`envs/common/expert/collect.py` | 统一配置、采集、失败保留与验收 |

`env_cfg/<task>.json` 的 `physics.model` 选择机构组合，`physics.parameters` 覆盖参数。replay 和 expert 使用同一实现与参数解析；修改仅写入运行实例，不改源资产。报告保留模型指纹和依赖代码哈希，参数或实现改变后必须重新验证。

自动辨识搜索一个有效阻力参数，其他系数保留配置中的先验或明确记录的手动校准值。这是初步模型选择，不是完整系统辨识。所有候选输出几乎相同时，参数不可辨识；不得把这种结果标成已拟合。失败候选导出为 `candidate_config.json`；满足辨识和验收时生成 `fitted_config.json`，仅确认可复现但不足以辨识参数时使用 `replay_config.json`。

## 执行方式与产物

请为每次运行指定新的 `data/validation/<run>` 或 `data/replays/<run>` 目录。`data/runs/` 保留历史参考结果。

```bash
# 完整视频／机器人重建与物理候选搜索；两个 laptop variant 分开运行。
./scripts/python.sh -m envs.common.expert.episode \
  --task close_laptop --variant left --mode replay \
  --output data/validation/laptop_replay_new

# 一个完整动态试验；只有诊断才允许显式 max-steps 截断。
./scripts/python.sh -m envs.common.expert.episode \
  --task close_microwave --mode replay --single-rollout \
  --output data/validation/microwave_rollout_new

# 自主专家：不传 --source。
./scripts/python.sh -m envs.common.expert.episode \
  --task close_laptop --variant left --mode expert \
  --output data/validation/laptop_expert_new

# 统一专家采集，先在诊断目录验证模型／策略。
./collect_data.sh close_laptop default --diagnostic --physics-only \
  --episodes 2 --max-attempts 1 --output data/validation/collection_new
```

动态输出含 `trajectory.npz`、`visual_states.npz`、`scene.usda`、`replay.usda` 和报告；replay 额外保存原始 `recording.npz`、`observations.npz` 和辨识／对齐报告。观测中的夹爪开口是受载实测值；执行夹爪使用原始 `action` 指令，以保留真实抓紧意图。两者分别存储，不能混为一条轨迹。专家的 `recording_consumed=false`、`source=null`，源帧号为 -1。RGB-D 必须由已积分的场景状态渲染；离线关闭物理仅用于避免二次积分。

旧 `reference` 命令仅生成几何参考，不是动态 replay。三个任务的 replay 入口使用公共辨识流程。拟合目录通过 selected_trial 解析到选中的动态输出；拟合失败可查看 diagnostic_trial，但不算通过。

辨识默认并发 2 个独立 Isaac Sim 进程，视觉／接触重建只执行一次并供候选复用。`--workers` 和 `--cpu-threads` 控制并发与线程预算；通过后保存固定布局及物理参数的 replay 专用配置，后续可直接复跑。插入候选还比较用户提供的 41.7 N 峰值。命令与复用方式见[并行 replay](../replay/parallel.md)。

## 验证与现有限制

```bash
# 三任务、左右变体，9 条完整任务流程和所有保存帧的 RGB-D。
./scripts/python.sh scripts/validate_tasks.py

# 先检查完整物理过程，明确不算 RGB-D 验收通过。
./scripts/python.sh scripts/validate_tasks.py --physics-only
```

回归分别报告：是否完成整个任务、是否自主、接触／跟踪／稳定性是否合格、replay 是否匹配观测、RGB-D 是否完整。失败样本保留失败状态。每轮比较 `data/runs` 的路径、SHA-256、大小和修改时间。单种子仅验证对应实例，不代表跨布局成功率。

没有独立力传感器数据不阻碍公共模型、动态 replay 和采集接口的实现。后续可以用独立动作的视频位姿轨迹验证模型预测；它不能证明接触力已经校准。正式采集检查版本绑定的验证材料：动态接触、视觉对齐，以及独立运动验证（`held_out_motion_validation`）或独立受力验证（`held_out_force_validation`）。受力是否验证单独记录，不能把视频验证冒充受力验证。同一段视频每五帧留出仅是时间留出，不是独立动作验证。

稀疏位姿标注和模型辅助估计不能证明逐帧图像一致；插入的释放／按压位姿仍含模型辅助插值，微波炉相机也未独立标定。它们限制了可作出的辨识结论。当前逐项状态、视频和专用配置以 [回放结果](../replay/results.md) 为准；正式采集的独立验证仍按上一段执行。

图像验证使用仿真场景中的实际相机：合盖检查盖板／底座特征，微波炉检查控制面板的注册，插入检查已标注的末端点。后两者不能单独证明物体运动的视觉一致性；还需物体位姿轨迹检查。所有稀疏验证都不等于原视频逐像素或逐帧完全一致。
