# 服务器上传包

代码与模型资产从当前 Git 提交生成，包含代码、配置、文档、测试、
`assets/`、`robots/` 及 `.env.example`；另外加入本机 `data/real/` 和
`data/replays/` 的完整内容，包括原始真机数据、参考资料和回放结果。
解压后只有一层 `Agentic-Real2Sim/` 目录，保留脚本执行权限。

包不包含 Git 历史、本机 `.env`、`.venv-isaac62/`、根目录日志、代码缓存，
以及 `data/datasets/`、`data/runs/`、`data/validation/`、`data/archives/`。
它不是完整的运行环境备份。上述两份数据目录仍由 Git 忽略，仅添加到 ZIP，
不会随 Git push 上传。

## 生成和校验

先提交需要交付的文件，再从仓库根目录运行：

```bash
./scripts/package_repo.sh
# 可指定输出路径；不会覆盖已有文件
./scripts/package_repo.sh ../Agentic-Real2Sim-server.zip
```

默认 ZIP 名称含 Git 提交号，同时生成 `.zip.sha256`。打包脚本要求工作区干净，
确保代码提交和交付内容一致。另需 Python 3 及完整的 `data/real/`、
`data/replays/`；打包期间请停止向这两个目录写入。数据使用 ZIP64 保存大文件，
请使用支持 ZIP64 的解压工具。

把 ZIP 和同名 `.sha256` 上传到服务器后，在它们所在目录执行：

```bash
sha256sum -c Agentic-Real2Sim-server.zip.sha256
unzip Agentic-Real2Sim-server.zip
cd Agentic-Real2Sim
```

若使用默认文件名，请把示例中的 `Agentic-Real2Sim-server.zip` 换成实际文件名。

## 配置服务器

服务器需要兼容的 Linux x86_64、NVIDIA GPU/驱动以及 `ffmpeg`、`ffprobe`。
在服务器上准备与本项目匹配的 Isaac Sim 6.2 SDK（当前版本
`6.2.0-rc.14+release.52805.02189a84.gl`），然后配置它的路径：

```bash
cp .env.example .env
# 编辑 .env，设置 ISAAC_SIM_PATH=/服务器上的/isaac-sim
./scripts/install_deps.sh
./scripts/python.sh -c 'import numpy, scipy, mujoco, h5py, cv2, matplotlib, yaml; print("Dependencies OK")'
./scripts/python.sh scripts/verify_environment.py
```

也可以另行迁移本机 `.venv-isaac62/`，详见[环境说明](environment.md)。
迁移 SDK 可能需要重新建立驱动和着色器缓存；这里的源码打包校验不替代服务器运行验证。

场景模型、真机轨迹、参考视频及 `data/replays/` 结果已随 ZIP 提供，
保持[数据目录结构](../../data/README.md)。`data/datasets/` 中的采集数据集未包含。
插头插入、微波炉关门和笔记本电脑合盖回放分别引用
`data/real/peg_insertion/`、`data/real/close_microwave/`、
`data/real/close_laptap/`（最后一项保留原始目录拼写）。
