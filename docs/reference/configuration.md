# 机器人、环境与任务配置

操作任务统一使用 `physics.model`、`physics.parameters`、`physics.validation_manifest` 和 `expert` 字段。真机 replay 与专家采集的接口及验收要求见[任务约定](task_contract.md)。插入力从 `physics.parameters.resistance_n` 读取，不再使用旧的顶层 `insertion_resistance_n`。

`robots/split_aloha/` 是独立机器人包，包含底盘、升降、相机与左右 PiPER 组件；机器人资源不再复制到插入任务中。机器人描述入口为 `env_cfg/robots/split_aloha.yml`，内部参数在 `robots/split_aloha/configs/`。PiPER 的 MJCF、网格、线缆和构建代码均属于 Split Aloha。

`assets/environments/workbench/` 与 `assets/environments/lab_room/` 为通用资产，可由不同任务复用。插入任务物体在 `assets/tasks/peg_insertion/`。

关闭微波炉门使用独立 `env_cfg/close_microwave.json` 和 `assets/tasks/close_microwave/`。`door.upper_deg=105` 为机械限位，`door.initial_deg=90` 为示范初始角度；`layout.microwave_translation_m` / `microwave_yaw_deg` 控制摆放，`replay.angle_keyframes` 保存图像估计门角。运行入口与限制见[微波炉任务说明](../tasks/close_microwave.md)。两类任务共用 `envs/common/scene.py` 的机器人与环境组合逻辑。

任务参数集中在 `env_cfg/peg_insertion.json`：

| 字段 | 作用 |
| --- | --- |
| `robot` | 选择 `split_aloha` 整机；当前插入专家只支持该机器人 |
| `environment.table` | 相对本配置文件的桌子资产目录 |
| `environment.room` | `lab_room` 或 `null`，后者不添加参考房间 |
| `environment.table_translation_m` / `table_yaw_deg` | 可选桌体位姿，默认保留原始姿态 |
| `environment.table_pose_in_robot` | 可选桌体相对机器人摆放坐标系的 `translation_m` / `yaw_deg`，与世界坐标桌体参数互斥 |
| `rendering` | renderer、iso、f_number、shutter、whitepoint、path_tracing_spp、path_tracing_total_spp、direct_samples、reflection_samples、subframes |
| `lighting` | 当前任务的顶灯/窗光强度、色温、反射参数，覆盖共享房间的默认值 |
| `layout.robot_translation_m` / `robot_yaw_deg` | 整机在任务中的初始位置和朝向 |
| `layout.task.holder_translation_m` / `holder_yaw_deg` | 托架初始位姿 |
| `layout.task.socket_translation_m` / `socket_yaw_deg` | 插排初始位姿 |
| `layout.task.plug_translation_m` / `plug_yaw_deg` | 可选插头初始位姿；未指定位置时位于托架孔 0 |
| `overview` | 任务观察相机矩阵与光学参数 |
| `randomization_jitter_m` | 随机任务围绕基准布局的位置扰动 |

位置以米、旋转以度计。灯光与渲染量是仿真参数，不代表经实测标定的 lux。固定任务使用配置的物体位姿；随机任务会按孔位重新放置插头。当前随机左臂基于配置的托架/插排布局，右臂沿用独立可达布局，不宜只改左臂布局就假设右臂也已适配。大幅改变桌高、物体位置或朝向后，应重新检查 IK 和物理成功条件。

`table_pose_in_robot` 以 `layout.robot_translation_m` / `robot_yaw_deg` 定义的摆放坐标系为基准，不包含导入 CAD 根节点的原生偏移。改变机器人位姿时，采用相对参数的桌子随之移动。笔记本合盖任务在 `episodes.left.environment` 和 `episodes.right.environment` 分别覆盖该参数，先合并示范配置，再计算桌体的世界坐标；微波炉继续使用自己的世界坐标参数。物体位置仍由各自 `layout` 明确指定，调整桌高或大幅位移后需检查支撑和接触对齐。

复制任务配置即可创建不同环境设置，无需修改共享资产：

```bash
cp env_cfg/peg_insertion.json env_cfg/peg_insertion_custom.json
# 编辑 rendering、lighting、layout 等字段
./scripts/python.sh scripts/preview_scene.py --config env_cfg/peg_insertion_custom.json --output data/custom_preview
./scripts/peg_insertion.sh --config env_cfg/peg_insertion_custom.json --fixed-task --headless --no-cameras --diagnostic --output data/validation/custom_task
```

批量采集时复制 `env_cfg/collection/peg_insertion/default.yml`，将 `scene_config` 指向新 JSON，然后执行 `./collect_data.sh peg_insertion <新配置名> 0`。采集报告保存生效配置、源文件与哈希；离线渲染沿用该条轨迹记录的渲染配置。

资产目录统一为 `model/`、`metadata/` 和 `README.md`，见 [目录规范](../README.md)。采集方案默认位于 `env_cfg/collection/peg_insertion/default.yml`，输出为 `data/datasets/peg_insertion/default/`。
