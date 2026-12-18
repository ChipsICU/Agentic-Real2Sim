# 构建适配器来源

`build.py`、`assemble.py`、`prepare_physics.py` 来自 AgentSim 的 `computer/plug/`，原始文件及哈希保存在 `data/archives/object_import/initial_layout/`。

本地修改：包内相对导入；原图入口改为 `data/real/computer_plug/input.json`；电脑基体改用标准资产 `assets/tasks/computer_plug/model/base/`；其重建几何由 `metadata/base_geometry.json` 提供。原有 Agent/Critic、装配、刚体坐标变换、PhysX 检查和导出流程保留。

新场景实现 `scene.py` 则使用本项目的共享机器人／工作台，只负责准备与显示。其桌面软线路线不用于替换原受力夹具中的已记录坐标。
