# 实拍参考场景

默认启用 `reference-lab-v3-ceiling`。已保存 [当前前相机](../images/lab_room/camera_f.jpg)、[前墙](../images/lab_room/front_wall.jpg)、[落地窗](../images/lab_room/windows.jpg)、[顶棚](../images/lab_room/ceiling.jpg) 和 [房间全景](../images/lab_room/room.jpg)。在仓库根目录用 `./view.sh` 查看，或生成静态预览：

```bash
./scripts/python.sh scripts/preview_scene.py --path-tracing
./scripts/python.sh scripts/verify_environment.py
```

预览包含前相机、左右腕相机、俯视、房间、前墙、落地窗和顶棚八个视角，不推进物理或采集轨迹。`env_cfg/peg_insertion.json` 的 `layout.reference_room` 控制新场景是否启用此房间。

## 实拍对应关系

| 参考 | 场景实现 |
| --- | --- |
| `data/real/peg_insertion/videos/front_real.png`、视频 0–3 秒 | 前墙浅色涂层、低矮浅木柜、黑色开放格；左侧圆凳、灰色方垫、右上两层橄榄绿长垫的不对称堆放；两张单人扶手椅和双人沙发、黑茶几、浅色布料和散线、搬运小车、哑铃、纸箱、两张白色高脚圆桌 |
| 视频 4–8 秒 | 六跨通高玻璃，从离地 10 cm 延伸至 2.94 m；深色立柱、固定下窗、上部开启扇及横档/把手、金属横向护栏、木色长吧台、细腿高脚凳、盆栽；靠前墙两跨卷帘降低，其他卷帘收起 |
| `data/real/peg_insertion/videos/light.jpg` | 深色裸顶、横梁、两排各四段暖白长灯、发光扩散板、嵌套方形风口、细管线及红色拉绳 |
| 前/左右相机图 | 深绿磨损桌面、浅灰暖色地砖、较暗的前方沙发、来自右侧的较亮反光、两团不规则蓝色地面线缆 |
| 视频其余视角 | 左侧显示器工作台、开放金属货架及周转盒、前墙窄搁板 |

## 灯光和材质

`envs/common/lab_room.py` 在任务组合层创建房间。窗面采用本地 `assets/environments/lab_room/model/materials/window_glass.mdl` 的薄壁介质，折射率 1.50；保留 USD PreviewSurface 后备材质。窗外使用视频 7 秒无遮挡窗格裁出的雾霾城市远景。它位于房间外，作为远景平面，不将室内照片或光影贴在墙上。重建该贴图：

```bash
python3 scripts/build_exterior_texture.py
```

生成的 `exterior_color.png` 已随环境保存，运行无需原始视频。远景采用镜像拼接和平滑天空，属于视点相关的近似，不代表窗外建筑的精确几何。

照明以八块房顶矩形灯为主，窗洞面积光只补充少量侧光。参数集中在 `envs/common/lab_room.py:LIGHTING_DEFAULTS`，可用 `config.json` 中 `layout.lighting` 覆盖。工作台一排为 12000，靠前墙一排为其 0.12 倍，色温 6000 K；窗光为 350 / 遮帘窗 120，环境光为 8。这些是 RTX 外观参数，不是测量的 lux。顶灯 diffuse / specular 为 0.85 / 0.70，窗光为 0.24 / 0.20。低强度窗光保留侧面层次，桌面大面积反光来自房顶灯。顶灯扩散板和实际照明面分开放置，避免相互遮挡。

渲染参考原传送带的曝光约定（相关导出代码已移除）：ACES（tonemap op=4）、ISO 600、白点 6500 K；固定 f/5、1/50 秒并关闭自动曝光。UI 保持 RTX 实时，静态预览追加 `--path-tracing` 使用路径追踪、每批 16 / 总计 64 samples 和 OptiX 降噪。离线轨迹导出 `python -m envs.peg_insertion.expert.render_episode ... --path-tracing` 也支持相同渲染方式。保留原有静止子帧和历史清除机制；不引入传送带视频的固定机位二维校色，以便移动相机时仍由三维光照产生反光。

桌面纹理的线性反照率乘 0.23，粗糙度图乘 0.52（约 0.32–0.36），用于在较亮白色插排旁保持深绿漆面和柔和反射；窗外自发光乘 0.16，避免 ISO 600 下远景全白。原始贴图和任务物体材质不覆盖。

当前 [第三视角](../images/lab_room/overview.jpg) 和 [前相机](../images/lab_room/camera_f.jpg) 包含延长后的插座电源线。预览输出在 `data/validation/previews/peg_insertion/`，其中 `render_settings.json` 保存实际参数；历史试验图和参数已清理。

任务初始化也依据 `data/real/peg_insertion/videos/front_real.png`：左侧托架沿前后方向摆放，插排在其右侧横放，出线口朝右。配置位于 `layout.task`，托架中心为 `[-0.21, -0.03, 0.77]`，插排原点为 `[-0.035, -0.03, 0.802]`（米）。托架比实拍略向内收，以保证前方 RGB 和深度相机完整可见。默认左臂任务只在此布局附近作 ±3 mm 扰动；中间两个插孔通过抓起后转动插头来对齐，不转动插排。显式右臂任务保留其可达布局。插头初始仍在托架内，供机器人完成插入任务。

桌面保留原磨损图案并调低偏青饱和度，配独立粗糙度图；地砖减少大尺度斑驳，保留细节及接缝；木纹和布料由固定种子生成。表面脚本为 `scripts/build_lab_textures.py`。

## 范围与验证

房间尺寸、光度与家具摆放来自照片/视频估算，未进行测量或相机标定，仍是程序化几何近似。机器人、桌面、任务物体及碰撞体保持原样，新增房间布景不参与碰撞。原 USD 资产不覆盖。

RGB 远裁剪面延续此前的 20 米，前相机也延续此前朝向 `[0, 0.13, 0.77]` 的设置；此次没有重新调整传感器内参或任务相机姿态。腕相机随机器人初始姿态运动，不能与实拍运动中的腕图逐像素对应。

`verify_environment.py` 检查资源全部位于本地、相机内参、IK、线缆绑定、15 个光源、六跨通高玻璃和新增布景无碰撞体，并检查两臂 × 两孔位 × 四插槽共 16 种初始化的可见性及可达性。预览另经实际 RTX 渲染检查。

本次布局验证的 16 种组合通过，其中左臂 8 种保持实拍布局。物理抽测（左臂、托架孔 0、插孔 2、seed 42）完成抓取、空中旋转、浅插、按压及撤离；最终角度误差 0.06908 rad 超过原有 0.060 rad 阈值，整条任务仍判失败，其他检查通过。详情保存于 `data/validation/peg_insertion/regression.json`；初始化可达性不等同于整条任务成功。

已有 13 条数据及其场景/视频不改写；新建场景使用 v3。已有数据需要单独重建相应场景后才能更新外观，不能仅改版本标签。

## 第三视角

`overview` 使用从运行中 UI 导出的精确相机矩阵，保存于 `env_cfg/peg_insertion.json` 的 `overview.world_from_usd_camera`（USD 行向量约定）。焦距 30 mm，画幅 36 × 20.25 mm，输出 1280 × 720。新建场景、图片和视频共用该相机；此前保存的数据不自动重渲染。对应实时视口截图见 [第三视角](../images/lab_room/overview.jpg)。

## 插座电源线

`envs/peg_insertion/power_cable.py` 使用与机械臂相同的 C1 平滑路径采样。保留白色护套和原应力消除套，从插座出口经桌面侧边垂至地面；随机布局下长度约 2.1–2.3 米。初始化时根据插座姿态重建，独立于插座包围盒、不添加碰撞或拉力。
