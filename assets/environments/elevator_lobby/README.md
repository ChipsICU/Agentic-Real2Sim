# 电梯厅

在仓库根目录使用 Isaac Sim 6.2 运行。默认渲染全景，可选机位为 wide、elevator、bins、directory、reverse、second_bin、exit、corner。添加 --view 打开交互窗口。

```bash
./scripts/python.sh scripts/elevator_lobby.py gaussian --all-views
./scripts/python.sh scripts/elevator_lobby.py agent --all-views
./scripts/python.sh scripts/elevator_lobby.py agent --view --camera bins
```

实拍重建和实体建模共用机位。对照图左列为高斯版，右列为 Agent 实体版，从上到下依次为全景、电梯、垃圾桶和楼层索引。原尺寸预览在 `data/validation/elevator_lobby/{gaussian,agent}/`。

[门前石材对照](metadata/floor.jpg) 按高斯、调色前、调色后的顺序排列。三处电梯门槛独立采样地面的深灰石带，并补偿门洞遮光。大厅地砖降低了亮度，墙面和高斯参考沿用原值。[原分辨率取样](metadata/floor.json) 给出矩形范围、RGB 中位数和相对高斯图的像素平均绝对差。电梯视角左、右门槛区域分别从 27.00、29.81 降至 9.91、8.40。近景和全景地砖分别从 6.87、13.83 降至 4.59、9.70。近景石粒在 RTX 中仍偏软。

![两版电梯厅对照](metadata/comparison.jpg)

[反向全景、第二只桶、出口与消防柜](metadata/inspection.jpg) 使用额外四个视角。两列均来自 Isaac Sim 路径追踪。门槛使用实景地面边带，门框内侧沿用石材贴图，消防柜正面和垃圾桶嵌板由 GS 近景透视校正得到。调整了出口墙法线和墙面补光，墙角仍有投影残影，柜门、烟灰盘和管道细节为近似。

[同机位误差](metadata/view_errors.json) 将每张图缩至 800×500 后计算三个颜色通道的平均绝对差，范围 0 至 255。previous 为去除桌架后的前一版。四个原有机位均值从 26.62 降至 8.97，新增四个机位为 7.59 至 14.18。贴图与参考来自同一重建，此指标只用于同源外观对照。

- [高斯版](model/gaussian.usda) 保留 1,915,503 个高斯点及原始 PLY。Isaac Sim 通过原生 ParticleField3DGaussianSplat 和 PathTracing 成像。仅地面参与碰撞。
- [Agent 实体版](model/agent.usda) 由高斯重建的六个正交投影生成墙、地、吊顶和三组凹入式电梯门。根据点云和近景补建两只垃圾桶，含黑色石纹嵌板、金属包边、开口、烟灰盘及一只桶中的包装物。黑色石纹来自高斯版近景透视校正。地面和墙上的原垃圾桶投影已清理。实体版已补建消防柜与立管，共 33 个碰撞体，桶采用主体盒近似。门为静态，部分标牌及远景物件保留在贴图中。
- [共享层](model/shared.usdc) 仅包含相机、照明和地面碰撞。两版都已去掉合成白桌、货架和对应碰撞。场景 Z 轴向上，单位米。场景比例 0.3 和地面偏移 0.006 米沿用上游估计，未实测尺寸。

[来源和摘要](metadata/provenance.json) 记录了 DISCOVERSE 原始扫描和相机配置。添加 --rebuild 可从本地 PLY 和贴图重建 USD。见 [scene.py](../../../envs/elevator_lobby/scene.py)、[architecture.py](../../../envs/elevator_lobby/architecture.py) 和 [许可证](model/licenses)。
