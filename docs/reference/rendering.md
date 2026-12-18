# 渲染与验证

所有任务的共享设置位于 `envs/common/rendering.py`，当前版本为 `native-dlaa-accumulation-v6`。replay、expert RGB-D、历史任务导出、场景预览、机器人检查与相机 UI 均使用这套设置。

## 清晰度设置

| 设置 | 离线视频 / 图片 / RGB-D | 实时窗口 / 相机 UI |
| --- | --- | --- |
| 每帧渲染子帧 | 32，配置可增加到 256 | 相机抓帧 4，视窗连续渲染 |
| RTX 直射光 / 反射采样 | 8 / 8 | 8 / 8 |
| 抗锯齿 | 原生分辨率 DLAA | 原生分辨率 DLAA |
| 路径追踪 | 每步 32 samples，总计至少 256，OptiX 降噪 | 相同，仅显式选择 PathTracing 时生效 |
| 运动模糊 / 插帧 | 关闭 | 关闭 |

Isaac 6.2 的实时光照采样 UI 提供 1、2、4、8；旧任务配置中的 32 已规范成 8，额外采样通过渲染子帧累积。Isaac 6.2 会将 RayTracedLighting 映射为 RealTimePathTracing，报告记录实际运行模式。旧版 RTX 光照采样键保留兼容性，当前实时模式的降噪改善主要来自 DLAA 和子帧积累；离线路径追踪采样参数只影响 PathTracing。保留场景曝光、灯光、相机与材质，不对输出图片添加模糊滤镜。

默认曝光仍为 ACES、ISO 600、f/5、1/50 秒、6500 K。独立机器人检查保留 ISO 200、f/4、1/60 秒。关闭需要较新驱动的 Responsive Denoising，使用稳定的累积预设。`--path-tracing` 仍由启动入口选择，不在抓取帧时切换渲染器。

每次写入保存的 PhysX 位姿后，离线抓帧先发送 `omni.rtx.ForceResetAccumulation`，再用 `delta_time=0` 渲染 32 个子帧，等待完成后读取 RGB。这既防止旧背景造成的重影，也避免用额外物理步换取清晰度。增加采样不改变 HDF5 时间轴。在线 expert 仍由原有物理循环推进时间，渲染通过 RenderingManager 在同一物理时刻积累。

旧 report 中的 1、2、8、16 子帧不会再降低离线默认质量；曝光仍遵守 report。显式 `--subframes` 是快速诊断开关，允许 1–256，低数值会重新出现噪点。报告记录实际子帧与渲染设置。

## 导出与复查

统一 replay 总览改为原生 1280×720；源相机保持 640×480，与 HDF5 分辨率一致。可导出到新目录，保留旧视频：

```bash
./scripts/python.sh -m envs.common.replay.video \
  data/replays/hdf5_timing/microwave_final \
  --output data/replays/microwave_clear
```

`--start 300 --end 360` 可只检查一段，范围为左闭右开，输出仍保持录制帧率；manifest 明确记录范围，片段不冒充完整回放。编码完会用 ffprobe 核验帧数，同时核对画面位姿与保存的物理位姿。渲染更耗 GPU；本机多任务物理测试可并行，高质量视频按单个 GPU 任务依次导出。

固定姿态重复采样测试：

```bash
./scripts/python.sh scripts/verify_render_quality.py \
  data/replays/hdf5_timing/microwave_final --frame 330 \
  --output data/replays/render_quality/microwave_measurement
```

测试在相同曝光、灯光、采样和位姿下比较 2 与 32 子帧，各抓取五次，以逐像素 RGB 标准差衡量随机噪声，并与 128 子帧参考比较。输出原始 PNG、并排图、数值报告；这不是物理真实性或逐像素真实录像复现的证明。

实测微波炉第 330 帧：RGB 噪声标准差 4.13 → 0.88，降低约 79%；与 128 子帧参考的 RMSE 11.34 → 2.35；位姿误差为零。笔记本第 280 帧为 6.07 → 1.10（约 82%），插座第 950 帧为 4.86 → 0.98（约 80%），位姿误差均为零。这是固定姿态重复抓帧的测量，不能直接作为整段视频每帧的降噪百分比。其他任务结果及 720p 动作样片保存在 `data/replays/render_quality/`，微波炉、右臂合盖和插头插入的低采样视频已清理，可从保存的完整物理状态重新渲染。

首次入镜的连续时序检查仍可使用 `scripts/verify_render_settling.py`，其长采样参考保留当前姿态的积累，不推进物理时间。
