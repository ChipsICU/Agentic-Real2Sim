# 并行 replay 与参数复用

Replay 按以下依赖顺序执行：

1. 从现有视频标注恢复物体摆放、初始状态和相机注册。
2. 结合记录的机械臂运动完成接触重建，把布局、观测和重建轨迹保存在 `preparation/`。
3. 固定上述结果，并行运行物理参数候选，比较 HDF5 时间轴、机械臂跟踪、物理完成状态和已提供的力约束。

第三视角为手持录像，不要求逐帧匹配。默认 `replay.validation_protocol: recorded_timing`，外部视频仅辅助初始摆放；旧角度标注、插入后的模型姿态插值以及稀疏图像投影继续输出为诊断，不参与通过判定。HDF5 同步相机画面仍保留在对照视频中。需要可靠、独立的实测物体轨迹时，才可显式启用 `measured_visual_track` 协议。

现有 HDF5 不含时间戳，按配置的 30 Hz 解释帧序。包含时间戳的新文件会先检查与控制频率一致；当前固定频率播放器拒绝不一致的时间戳，不会静默改变播放速度。验收还比较仿真中的实际臂关节与原始 `observations/qpos`，默认最大误差 0.35 rad，并记录 RMSE 和最大误差。夹爪指令继续来自 `action`，实际开口保留用于核查。

前两步有数据依赖，执行一次；第三步的候选互相独立。当前接触重建沿用已有实现，合盖和插入仍可能包含显式记录的关节修正。缓存和并行不会自动解决已有的摆放误差、接触重建失败或物理模型误差，也不保证达到零误差复现。

每个候选使用独立 Isaac Sim 进程、场景、输出目录和日志。默认同时运行 2 个进程，每个进程使用 4 个 CPU 工作线程；`--workers 1` 可恢复串行。`multi_gpu` 是单个仿真器使用多张显卡的选项，并不用于控制这里的独立测试数量。

```bash
# 单个任务：并行物理候选
./scripts/close_microwave.sh replay --workers 2 --cpu-threads 4 \
  --output data/validation/microwave_parallel

# 左右臂共同使用最多 2 个并发名额
./scripts/close_laptop.sh replay --episode both --workers 2 \
  --output data/validation/laptop_parallel

# 插入 replay；额外比较 41.7 N 候选
./scripts/python.sh -m envs.common.expert.episode \
  --task peg_insertion --mode replay --workers 2 \
  --output data/validation/insertion_parallel

# 全任务回归；统一分配任务和候选名额，避免两层并发相乘
./scripts/python.sh scripts/validate_tasks.py --workers 2 --cpu-threads 4 \
  --physics-only --output data/validation/tasks_parallel

# 只测试部分任务；省略 --physics-only 则同时进行完整 RGB-D 渲染审核
./scripts/python.sh scripts/validate_tasks.py --workers 2 \
  --tasks close_laptop close_microwave --modes expert \
  --physics-only --output data/validation/hinge_experts_parallel
```

`identification.json` 保存每个进程的开始/结束时间、退出码和耗时；结果按候选编号稳定排序，选择依据评分，不依赖完成顺序。候选失败仍保留日志和动态轨迹，未完成源时间轴的候选不能参与拟合。

插入任务在 `env_cfg/peg_insertion.json` 的 `replay.force_calibration` 中记录用户提供的峰值 41.7 N、源帧区间 835–1058、世界坐标中的按压方向及 10% 容差。计算的是该区间机器人施加到插头上的轴向接触力峰值，而非全程抓持力或包含插座支撑的合力。默认候选评分为 HDF5 关节跟踪 RMSE / 0.05 rad 加归一化峰值误差，物理完成的候选优先。该标量约束不会被标记为独立力传感器验证。

通过且参数具有观测依据时写入 replay 专用 `fitted_config.json`；没有力或独立物体轨迹依据的通过结果写为 `replay_config.json`，不宣称完成参数辨识。配置包含固定布局、物理参数以及对 `preparation/` 的引用。后续直接执行该配置，跳过重新重建和参数搜索：

```bash
./scripts/python.sh -m envs.common.expert.episode \
  --task close_microwave --mode replay \
  --config data/validation/microwave_parallel/fitted_config.json \
  --output data/validation/microwave_repeat
```

重放配置与同目录下的 `preparation/` 一起保留。源记录、几何配置、重建代码和缓存文件的哈希会被检查；不匹配时须重新拟合。失败时只写 `candidate_config.json`，用于重跑诊断，不代表通过。源配置和资产不会被拟合结果覆盖。

## 诊断与结果

微波炉接触窗口和修正后的参数见[回放结果](results.md)。力计算和可调参数见[校准说明](calibration.md)。

诊断时可用 `replay.robot_command_source: "recorded_action"` 直接重放记录的执行器指令；默认仍是 `"reconstructed_position"`。笔记本的角度驱动接触重建默认关闭，避免粗略视频角度改变机器人指令。实际关节位置和指令是不同观测，原始数据均保存在输出中。仅改变指令来源不会自动通过时序、机械臂跟踪、任务完成和力的检查。
