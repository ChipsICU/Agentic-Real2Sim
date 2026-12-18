# 关闭微波炉门

使用 [Midea 微波炉模型](../../assets/tasks/close_microwave/README.md)和 Split Aloha 左臂。把 600 帧真机示范放到 `data/real/close_microwave/data/episode_0.hdf5`，按 30 Hz 回放 20 秒。

## 动态回放

为每次回放选择新目录。查看和渲染时传入同一个输出目录，由脚本定位选中的物理试验。

```bash
./scripts/close_microwave.sh replay --output data/validation/microwave_dynamic
./scripts/close_microwave.sh view --overview --output data/validation/microwave_dynamic
./scripts/close_microwave.sh render --output data/validation/microwave_dynamic
```

[任务配置](../../env_cfg/close_microwave.json)设置门初始角度 90°，机械限位 0–105°，锁钩在最后 2.65° 啮合。门宽 352 mm、厚 30 mm。锁钩阻力合并为绕铰链的力矩，按门宽换算为门外缘法向力。第 150–400 帧覆盖关门、锁止和继续压紧，目标峰值为 9.6 N。详见[完整回放结果与冻结参数](../replay/results.md)。

## 相机对齐

前相机沿用原位置与内参，任务层将 Adjust 旋转设为 `[-20°, 0°, 0°]`。左腕相机用第 319、349、364 帧的面板文字对应点估计机器人相对微波炉的位置，重投影 RMS 约 4.31 px。对应点保存在[相机对齐记录](../../assets/tasks/close_microwave/metadata/camera_alignment.json)中。

外部手持视频约比 HDF5 多 101 帧前导画面。按左臂运动相关性估算，HDF5 第 0–599 帧对应外部录像第 101–700 帧。该偏移仅用于画面对照。动态回放使用 HDF5 帧序，门角由 PhysX 积分。

## 几何参考与独立夹具

```bash
./scripts/close_microwave.sh reference --output data/validation/microwave_reference
./scripts/close_microwave.sh view --reference --output data/validation/microwave_reference
./scripts/close_microwave.sh physics --output data/validation/microwave_fixture
```

`reference` 使用图像估计的门角关键帧生成运动学动画。`physics` 单独测试铰链限位和锁扣，机器人不参与接触。历史夹具报告中的 10° 和 11.6 N 对应早期模型。机器人回放和正式采集分别按[任务验收约定](../reference/task_contract.md)检查。
