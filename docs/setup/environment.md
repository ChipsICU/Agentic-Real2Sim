# 本地运行环境

准备 Linux x86-64、兼容的 NVIDIA GPU 和驱动、FFmpeg 与 ffprobe。已测试 Ubuntu 24.04、RTX 5070 Ti、Isaac Sim `6.2.0-rc.14+release.52805.02189a84.gl` 和 Python 3.12。

## 安装与检查

Git 仓库只提供项目代码、模型和预览。将单独安装的 Isaac Sim 放在 `.venv-isaac62/runtime/`，或复制 [.env.example](../../.env.example) 为 `.env` 并设置 `ISAAC_SIM_PATH`，指向包含 `python.sh` 的目录。

在项目根目录执行以下命令。`scripts/python.sh` 使用 SDK 自带的 Python 并加载 `.venv-isaac62/deps/` 中的额外依赖。

```bash
./scripts/install_deps.sh
./scripts/python.sh -c 'import numpy, scipy, mujoco, h5py, cv2, matplotlib, yaml'
./scripts/python.sh -m unittest discover -s tests
./scripts/python.sh scripts/verify_environment.py
./view.sh
```

安装脚本只安装 [requirements-isaac.txt](../../requirements-isaac.txt) 列出的额外包。[完整版本清单](environment_lock.txt)供比对环境使用。首次启动可能需要编译 GPU 内核并构建着色器缓存。

## 运行与迁移

- [插入任务](../tasks/peg_insertion.md)可先进行固定布局的专家诊断，并用保存的物理状态重新渲染。
- [回放真机示范](../replay/parallel.md)需单独准备原始录制。请按[数据目录说明](../../data/README.md)放置文件。
- [服务器迁移](server_upload.md)可打包源码、资产、原始录制与回放缓存，SDK 在目标机器单独配置。
