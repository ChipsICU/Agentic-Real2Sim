# Agentic-Real2Sim 文档

第一次运行请先按[环境指南](setup/environment.md)配置 Isaac Sim，在仓库根目录执行 `./view.sh` 预览插入场景。查看[实验动图](../README.md#experiments)和[回放指标](replay/results.md)无需安装 SDK。

## 运行任务

| 目标 | 入口 |
| --- | --- |
| 用真机记录重放操作 | [插头插入](tasks/peg_insertion.md) · [微波炉关门](tasks/close_microwave.md) · [笔记本合盖与静态预览](tasks/close_laptop.md) |
| 复跑或校准 | [冻结参数与结果](replay/results.md) · [并行搜索](replay/parallel.md) · [力与时序校准](replay/calibration.md) |
| 运行专家并采集 | [模型与验收](reference/task_contract.md) · [工具盒与电源线专家](tasks/manipulation_experts.md) · [数据格式](reference/data_format.md) |
| 设置场景与相机 | [任务配置](reference/configuration.md) · [实验室](reference/lab_room.md) · [渲染与验证](reference/rendering.md) |
| 构建和导入资产 | [Object Builder](../object_builder/README.md) · [工具盒、电脑与电源线](tasks/imported_object_tasks.md) |
| 迁移项目 | [服务器打包](setup/server_upload.md) · [数据存放位置](../data/README.md) |

回放需要单独准备 `data/real/` 下的原始录制。复用冻结参数还需要 `data/replays/` 中的对应缓存。历史插入动画的建模方法见[几何重建与力估计](replay/insertion_reference.md)。

## 项目目录

| 路径 | 内容 |
| --- | --- |
| [env_cfg/](../env_cfg/) | 任务 JSON、机器人描述及采集方案 |
| [envs/](../envs/) | 各任务实现，共享物理、回放和专家代码在 `common/` |
| [assets/](../assets/) | 任务与环境资产，每项包含模型、来源元数据和使用说明 |
| [robots/split_aloha/](../robots/split_aloha/) | 整机模型、双臂、相机与构建工具 |
| [scripts/](../scripts/) · [tests/](../tests/) | 命令行入口与回归测试 |
| [data/](../data/) | 原始录制、回放、数据集、诊断和归档，Git 仅收录目录说明 |

任务标识使用动作名，如 `close_laptop`。静态场景使用物体名，如 `laptop`。自有文件和目录使用 `snake_case`，上游模型、CAD 和许可证保留来源名称。
