# 公司场景与实录回放

在 Isaac Sim 6.2 里打开 [scene.usda](model/scene.usda) 查看公司，或打开 [replay.usdc](model/replay.usdc)，切换到 `/World/Lidar/top` 或 `/World/Lidar/base` 并播放时间轴。回放按雷达扫描结束时间驱动相机。环境不含动态行人，实录保留原画面。重新提取实录需要挂载外置盘。已生成的 USD 和视频可以直接打开。

[来源与摘要](metadata/provenance.json) 记录 AgentSim 的 top01、12 月 11 日优化轨迹与静态图。两段视频、地图、相机投影和实例表的校验值见 [构建记录](metadata/build.json)。米制 Z 向上。建筑从沿墙坐标绕 Z 旋转 +37.75°，地面高度为 −0.39961919 m。地图点、标注和轨迹已在地图坐标内。原 Blender 和 USD 文件保留在 model 内，组合层调整前台五把椅子的中心位置和照明，采用上游 1,339 个代理碰撞盒及地面。静态点云保存在 metadata/semantic_map.npz。

工作台是实验室 INS-002。操作任务可设置 `environment.room` 为 `company`，保留 workbench 的桌面、碰撞和 lab_room 材质。任务以桌子为原点，+Y 朝沙发，+X 朝窗户。关闭重复桌子和原有房间外壳，建筑只作任务背景。既有配置默认继续加载局部实验室。可在仓库根目录运行以下命令。

```bash
./scripts/python.sh scripts/preview_scene.py --company --views camera_f room --output data/validation/company/task
./scripts/python.sh scripts/company.py check
./scripts/python.sh scripts/company.py render --indices 30 810 1950 2350 3150 5100 --output data/validation/company/sample
```

要重建场景与回放层，运行 `./scripts/python.sh scripts/company.py build`。重做整段对照时，使用 Python 3.12、rosbags 0.10.11、Pillow、NumPy，以及系统 Python 的 OpenCV、NumPy 和 ffmpeg。当前机器已有 .venv-replay。

```bash
# 仅首次安装时需要
uv venv --python 3.12 .venv-replay
uv pip install --python .venv-replay/bin/python rosbags==0.10.11 pillow numpy

# BAG 指向 20261211 的完整 full_corrected.bag
.venv-replay/bin/python scripts/company_bag.py "$BAG"
mkdir -p data/validation/company/latest
ln -sfn ../bag data/validation/company/latest/bag
./scripts/python.sh scripts/company.py render --output data/validation/company/latest/sim
python3 scripts/company_compare.py --folder data/validation/company/latest
```

最新对照输出在 `data/validation/company/latest/`。comparison.mp4 上排为顶部相机，下排为底盘相机，左侧实录，右侧 RTX。frames.csv 给出逐帧配对和时差。comparison.jpg 为顶部视角抽样。视频按平均约 10 Hz 编码，精确非均匀采样时间见 USD 和 CSV。

此次实测从 5,485 个扫描中核对建图使用的后 5,484 个结束时刻，采用静态地图同源的回环优化轨迹，覆盖 548.304 秒、145.115 米。顶相机图像时间加 209.662437412 秒，底盘图像使用原时间。每个扫描选最近曝光，超过 50 ms 显示缺帧。两路各有开头三帧缺失，时间差绝对值 P95 分别为 15.86 和 16.81 ms。仿真两路均未检出平均亮度低于 10/255 的帧。

轨迹为离线估计。逐帧的相机矩阵检查不衡量外观一致度。实录中动态人员仅在左列可见。

## 细节复核

最新双相机视频（本地 `data/validation/company/latest/comparison.mp4`） 与 全程抽样图（本地 `data/validation/company/latest/comparison.jpg`） 使用本轮场景。原始迁移的 comparison.mp4 保留在上一级。原始两段手机视频和静态地图均未修改。

[建筑细节](../../../envs/company/details.py) 包含走廊门洞、门槛、窗边护栏、五把椅子的朝向与轮脚、扶手和实验室三组线缆。[材质和陈设](../../../envs/company/finishes.py) 涵盖地砖及前台石纹、玻璃透光、检修门、抽屉、插座、卷帘、茶几和走廊灯光。走廊尽头的茶几按点云中桌面位置和相机经过范围复核。窗外夜景为程序生成的远景。照明、家具和门后空间均有估算。材质和装饰用于视觉回放，碰撞代理沿用原始地图。

五处细节对照（本地 `data/validation/company/latest/details.jpg`） 和 经过这些位置的短片（本地 `data/validation/company/latest/details.mp4`） 依次列出实录、上一版和本版。静态图截取同一相机范围，短片保留整帧。对照片段以约 10 Hz 播放，切换场景时会跳过中间路段。

[消防柜和推车](../../../envs/company/fixtures.py) 按静态图 INS-020、INS-041 和 INS-027 的平面位置放置。水带、阀件、瓶体和柜门分层建模。标贴来自 video1 的第 0 和 360 帧，经透视校正后单独贴在柜门上。手推车台面来自静态图保留的 video2 第 5085 帧，折叠把手朝向按顶部相机第 1300 帧复核。柜体尺寸、内部水路及轮架按可见轮廓估算。

入口四扇玻璃、走廊 27 块隔断和消防柜四块面板使用单层 [薄壁玻璃](model/materials/window_glass.mdl)。入口保留标识带，办公室保留中段磨砂膜。玻璃后方的办公区按可见范围布置，家具及局部补光为估算。手推车附近的走廊比实录亮，玻璃反射、柜体颜色和移动物件位置仍有偏差。

按第 4 帧起每隔 10 个位姿取样，每路 548 帧。将画面缩至 32×24 后计算相对实录的像素平均绝对差，范围 0 至 255。顶相机从上一版 51.22 到本版 51.05，底盘相机从 35.12 到 35.36。统计包含实录行人，受曝光和局部遮挡影响。上一版保存于 data/validation/company/before_fixtures。
