# 数据格式

批量采集使用 `compact-v1`。仅物理采集不包含视频和深度；单条采集不加 `--compact` 时另存 PNG/NPY 到 `images/`。

| 文件 | 内容 |
| --- | --- |
| `trajectory.npz` | 240 Hz 实测关节、物体位姿、接触力、环境阻力、控制目标和阶段 |
| `render_states.npz` | 每个 30 Hz 图像帧对应的实际连杆变换，供独立渲染使用 |
| `frames.json` | 图像帧、时间与物理数据行号的对应关系 |
| `videos/*.mp4` | 俯瞰、前方、左右腕四路 30 fps H.264 RGB 视频 |
| `depth.npz` | 三路深度，无损压缩的 float32 NPY；键为 `camera_f_000000` 等 |
| `calibration.jsonl` | 每帧时间及 RGB/深度相机实际外参 |
| `camera_settings.json` | 相机内参和分辨率 |
| `report.json` | 成败、执行手臂、随机任务、验收条件、源码哈希和渲染版本 |
| `scene.usda` | 本条任务初始化的组合场景，以相对路径引用包内资产 |
| `sources/`、`render_sources/` | 采集与重渲染所用代码、配置快照 |

`active_arm` 为本条执行手臂。`target_q` 与 `residual_effort` 为动作；未选手臂的动作目标保持零。`total_active_arm_torque` 为执行手臂的总目标关节扭矩。

关节角为 rad，夹爪行程和空间位置为 m，扭矩为 Nm，力为 N。深度为相机光轴方向的米值。物体四元数为 wxyz；`tcp_link_pose` 为原 link6 的 `[x,y,z,qx,qy,qz,qw]`。相机外参为 `world_from_usd_camera`，沿 USD 相机坐标约定（视线为 -Z，+Y 向上）。

每 8 个物理步采一个图像帧。视频帧 i 的播放时间是 i/30 秒，对应物理时间为 (i+1)/30 秒；以 `frames.json` 的 `physics_row` 和 `time_s` 做准确对齐。

只有 `report.json` 的 `status=SUCCESS` 且 `checks` 全部通过，才是成功专家样本。数据集 `episodes/` 仅发布通过验收的记录，`failed_attempts/` 保存失败诊断，`work/` 保存尚未发布的中间结果。不要将后两者混入训练数据。

重渲染版本见 `render_capture_revision`；新渲染版本为 `history-reset-aces-ceiling-v5`；现有 13 条样本保留 `history-reset-denoised-v4`，没有改写。
