# 插头插入

## 真机回放

将 1500 帧示范放到 `data/real/peg_insertion/data/episode_0.hdf5`，用公共回放入口按 30 Hz 运行完整的 50 秒。

```bash
./scripts/python.sh -m envs.common.expert.episode   --task peg_insertion --mode replay --output data/validation/insertion_dynamic
```

第 835–1058 帧的轴向按压力目标为 41.7 N。查看[回放结果与冻结参数](../replay/results.md)或[历史几何重建方法](../replay/insertion_reference.md)。

## 专家诊断

使用 Isaac Sim 6.2，专家控制选定 PiPER 手臂和原夹爪完成抓取、搬运、浅插、松爪、闭爪顶部按压及撤离。任务配置在 [`env_cfg/peg_insertion.json`](../../env_cfg/peg_insertion.json)，机器人相机与线缆参数在 [`robots/split_aloha/configs/`](../../robots/split_aloha/configs/)。

以下命令均从仓库根目录执行；运行环境见 [environment.md](../setup/environment.md)。

```bash
./view.sh
./scripts/peg_insertion.sh --headless --compact --diagnostic --seed 123 --output data/validation/peg_left
./scripts/peg_insertion.sh --headless --compact --arm RightArm --holder-slot 1 --outlet 3 --seed 123 --diagnostic --output data/validation/peg_right
./scripts/peg_insertion.sh --headless --no-cameras --capture-states --diagnostic --fixed-task --seed 123 --output data/validation/peg_insertion/physics
./scripts/python.sh scripts/dataset_status.py
```

诊断运行在指定目录下自动选择未使用的 `episode_XXXX/` 编号。任务默认采用左臂实拍布局，在两个托架孔和四个插槽中随机选取，位置作 ±3 mm 扰动；显式选择右臂时使用其可达布局。`--fixed-task` 使用固定左臂、孔 0、插槽 1。窗口运行结束后保留界面，无窗口运行自动退出。

## 批量采集

正式采集需要[独立物理验证](../reference/task_contract.md)。添加 `--dry-run` 可以预览命令。

```bash
./collect_data.sh peg_insertion default 0 --episodes 100 --output data/datasets/peg_insertion/custom
```

配置模板为 [`env_cfg/collection/peg_insertion/default.yml`](../../env_cfg/collection/peg_insertion/default.yml)。入口读取 `scene_config`、`episode_num`、`seed`、`max_attempts`、`physics_only`、`save_path`，命令行参数可以覆盖数量、种子、尝试次数和输出路径。`--dry-run` 显示实际执行命令而不启动仿真。该入口使用 Isaac Sim，参数为任务、采集方案与 GPU 编号。

同一目录同一时间只允许一个采集进程。采集计划保存后续跑会检查种子、数量、物理模式和场景配置；建议新实验使用新目录。左右臂平衡要求数量为正偶数。失败记录保留在 `failed_attempts/`，成功记录位于 `episodes/`。

## 验证与重渲染

```bash
./scripts/python.sh -m envs.peg_insertion.expert.validate data/datasets/peg_insertion/custom/episodes/episode_0000
./scripts/python.sh -m envs.peg_insertion.expert.audit_dataset data/datasets/peg_insertion/custom
./scripts/python.sh -m envs.peg_insertion.expert.render_episode \
  data/validation/peg_insertion/physics/episode_0000 --output data/validation/peg_insertion/render
```

物理轨迹以 240 Hz 记录，图像以 30 Hz 采集，四路视频包括 overview、camera_f、camera_l、camera_r。见 [数据格式](../reference/data_format.md)。重渲染使用保存的实测位姿，并关闭物理；用 `--end 4` 可先生成四帧检查画面。

插头运行质量统一为 60 g；夹爪每指保持原驱动上限 15 N，`physics.parameters.resistance_n` 默认轴向阻力 35 N；后者未经实测标定。专家不直接设置被操作物体的位姿，不增强夹爪力，未选手臂保持初始控制目标。线缆随动更新，不模拟弹性、张力。成功必须同时通过深度、姿态、接触与撤离稳定性检查，随机任务可能失败，采集器会保留失败诊断并重试。
