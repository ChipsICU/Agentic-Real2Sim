# 工具盒与电脑电源线专家

两个任务使用原有 Split Aloha、固定升降柱、左臂和原夹爪。`envs/common/expert/interface.py` 注册任务，`manipulation.py` 生成状态反馈策略，`manipulation_scene.py` 组合动态资产，`manipulation_runtime.py` 执行 PhysX 并记录接触、关节、物体位姿与阶段。`computer` 机箱本体没有独立操作定义，其插线操作由 `computer_plug` 承担；已有插头、合盖和关门专家继续保留。

## 执行和可视化

```bash
./scripts/toolbox.sh expert --output data/validation/toolbox_expert
./scripts/computer_plug.sh expert --output data/validation/computer_plug_expert

# 查看完整物理结果；画面来自保存的动力学状态。
./scripts/toolbox.sh replay --output data/validation/toolbox_expert
./scripts/computer_plug.sh replay --output data/validation/computer_plug_expert

# 输出三台 RGB-D 相机、overview 视频及相机标定。
./scripts/toolbox.sh render --output data/validation/toolbox_expert
./scripts/computer_plug.sh render --output data/validation/computer_plug_expert

# 通过现有统一采集入口运行诊断，并保留失败尝试。
./collect_data.sh toolbox default --diagnostic --episodes 2 --physics-only \
  --output data/validation/toolbox_collection
./collect_data.sh computer_plug default --diagnostic --episodes 2 --physics-only \
  --output data/validation/computer_plug_collection
```

省略 `--physics-only` 会自动渲染完整 RGB-D。以上目录必须是新的，已有 `data/runs` 受保护。`view --animate` 仍是原来的展示动画；`expert` 产生的 `replay` 才是机器人物理执行的结果。两个专家都不读取原夹具轨迹或示范动作。

## 动作与验收

工具盒依次接近拉手、双指闭合、拉开至少 70 mm、推回至 2 mm 以内、松手撤离，并静置至少一秒。夹爪从接触时刻重新建立保持目标，避免把接触前累积的伺服目标继续压入物体。

电脑电源线从桌面抓取插头后抬升、对准原插口，推进到源模型的 14 mm 坐标，随后松手、向上撤离并静置至少一秒。抓持点在插头后部，以给插口留出夹爪空间；对准和插入使用实际抓持变换以及有界位姿误差修正。全过程没有磁吸、抓取焊接、导向关节或物体位置指令。

每次执行保存 `trajectory.npz`（240 Hz）、`visual_states.npz`（30 Hz）、动态 `scene.usda`、离线 `replay.usda`、`report.json` 和 `validation.json`。轨迹包括实际双指接触力、物体坐标、速度、关节目标、跟踪误差和阶段。统一验收除检查报告外，还重新从轨迹核对完整行程、双指接触、撤离后的位姿与静止时间；失败不会进入采集成功目录。

## 物理边界

- 工具盒沿用源模型的固定外壳、滑轨与 80 mm 限位。实际部署需固定外壳或由另一只手支撑。质量沿用源规格，1.15 N 滑动阻力是近似先验，未当作实测标定。
- 插头自由运动，插合保持来自原插口接触。机箱和插口固定；电线是根据实际插头姿态更新的显示网格，没有弹性和张力。
- 两项任务为匹配机械臂工作空间调整了物体摆放，并保留在现有工作台范围内。仅在运行组合层写入动力学设置，源模型和机器人资产不被改写。
- 专家读取仿真状态，尚无从 RGB-D 在线估计物体姿态的感知模块。仿真执行成功不代表真机成功；正式数据集仍遵循仓库原有的独立标定门槛。
