# Replay 复现结果

以 HDF5 的帧序和配置的 30 Hz 为时间基准；现有源文件不含独立时间戳。手持第三视角只辅助初始布局，不用于强制匹配时序或逐帧画面。HDF5 同步相机画面仍保留在对照视频中。

## 为什么 expert 成功而 replay 会失败

Expert 根据仿真状态调整下一步，能够延长接触或重新靠近；replay 必须在固定的录制时间轴上完成动作。同一套几何与物理参数能支持 expert 完成任务，并不表示它已准确匹配录制时的接触条件。物体位置、手指碰撞几何、控制器响应、摩擦和锁止刚度都会影响 replay。

旧验收还把混有第三视角估计的门角轨迹、插头释放后的模型插值姿态当成硬性真值，造成物理完成的案例仍被判失败。这些现在保留为诊断。新的硬性验收检查源时钟、实际机械臂对 HDF5 关节的跟踪、真实接触、最终关闭／插入并保持，以及指定的峰值力；物体仍完全由 PhysX 积分，运行中不覆盖物体姿态。

## 完整复跑结果

默认关节最大跟踪容差为 0.35 rad，峰值力容差为目标的 ±10%。下表列出实际误差，PASS 表示通过这些验收条件，不表示零误差或唯一辨识出了全部物理参数。

| 数据 | 帧数 | 关节 RMSE / 最大误差（rad） | 接触峰值 | 状态 |
|---|---:|---:|---:|---|
| 微波炉 | 600 | 0.02532 / 0.30225 | 9.416 N / 目标 9.6 N | SUCCESS |
| 笔记本（左臂） | 500 | 0.00997 / 0.05512 | 未提供力目标 | SUCCESS |
| 笔记本（右臂） | 500 | 0.00939 / 0.06794 | 未提供力目标 | SUCCESS |
| 插头插入 | 1500 | 0.00862 / 0.11205 | 41.420 N / 目标 41.7 N | SUCCESS |

## 微波炉物理修正

钩子啮合角为 2.65°，夹爪没有额外指套或垫片。采用的 replay 参数将门质量从估计先验 1 kg 调为 0.5 kg，并按比例缩放惯量；闭合处允许最多 0.5° 弹性行程，已有锁止弹簧的刚度为 500 N m/rad。本次积分的实际最大弹性转角约为 0.114°，门边约 0.70 mm；卸载后的闭合角仍为 0°，闭锁、保持和角度成功阈值未放宽。这些是根据当前单段记录校准的模型假设，并非独立称重或门封条刚度测量。

旧候选只统计 210–364 帧，漏掉第 372 帧约 43.03 N 的锁止后压紧峰值，因此已撤回。当前窗口为 150–400 帧，报告同时保留全程及窗口外峰值。旧文件和旧视频留作历史诊断，以新的结果索引为准。

## 参数与视频

安装[本地回放数据](../../data/README.md)后，打开 `data/replays/index.html` 查看总览与 HDF5 对照视频。左臂合盖保留全长视频，其他三项使用 2 秒高清样片。表中指标来自完整轨迹，详见同目录的 `status.json` 和 `experiments.csv`。可按[渲染说明](../reference/rendering.md)重新导出完整视频。

四份冻结参数分别为：

- `data/replays/close_microwave/replay_config.json`
- `data/replays/close_laptop/left/replay_config.json`
- `data/replays/close_laptop/right/replay_config.json`
- `data/replays/peg_insertion/replay_config.json`

配置引用对应运行目录中的 `preparation.json` 和重建观测；启动时校验源文件、几何配置和缓存哈希，跳过重复拟合。请保留这些目录。没有独立物体轨迹或足够的力数据时，不将参数标记为唯一辨识结果。

```bash
./scripts/python.sh -m envs.common.expert.episode \
  --task close_microwave --mode replay \
  --config data/replays/close_microwave/replay_config.json \
  --output data/replays/microwave_repeat_new
```

笔记本使用 `--task close_laptop --variant left` 或 `right`，插入使用 `--task peg_insertion`，并指定各自配置。并行测试方法见 [并行回放](parallel.md)。
