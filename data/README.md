# 数据保存位置

Git 仅收录本页。下表列出本地目录，实际内容取决于已安装的数据和运行记录。[服务器压缩包](../docs/setup/server_upload.md)额外包含 `real/` 与 `replays/`。运行命令见[文档索引](../docs/README.md)，专家样本字段见[数据格式](../docs/reference/data_format.md)。

| 目录 | 内容 |
| --- | --- |
| `real/peg_insertion/` | 原始插入示范、实拍视频及参考资料 |
| `real/close_microwave/` | 原始 600 帧关门示范与独立第三视角录像 |
| `real/close_laptap/` | 左右臂各 500 帧原始合盖示范；保留采集目录拼写 |
| `datasets/peg_insertion/randomized/` | 保留的 13 条随机采集样本 |
| `datasets/peg_insertion/default/` | 默认批量采集输出 |
| `runs/peg_insertion/` | 历史插入参考、50 秒视频和受力估计 |
| `runs/close_microwave/` | 历史关门参考、20 秒视频和独立物理夹具数据 |
| `runs/close_laptop/` | 历史左右合盖参考、各视角视频、模型力及独立铰链夹具数据 |
| `replays/` | 四组正式 replay、冻结参数、必要缓存和最新画质验证；见 目录说明（本地 `data/replays/README.md`） |
| `archives/replays_20261203_cleanup/` | 已归档的旧调参试验、诊断与过期验收；保留恢复清单和哈希 |
| `real/toolbox/`、`real/computer/`、`real/computer_plug/` | 模型构建使用的原图与输入说明 |
| `archives/object_import/initial_layout/` | 原迁入包、历史交付和源码证据，可恢复但不作为运行依赖 |
| `validation/computer_plug/source_fixture/` | 原插合物理夹具轨迹及报告 |
| `validation/native_integration/` | 本次原生场景集成、回归与预览结果 |
| `validation/` | 环境、机器人、任务物理与渲染验证；真实失败状态保留 |
| `validation/previews/laptop/` | 笔记本电脑初始组合场景、第三视角与 front 预览、配置和静态验证 |
| `archives/close_microwave/` | 当前源码、配置及必要资产的可恢复快照 |
| `archives/close_laptop/` | 合盖任务源码、配置、必要资产及结果校验清单 |
