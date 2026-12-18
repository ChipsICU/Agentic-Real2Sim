# 笔记本电脑

## 用途

用于共享工作台上的笔记本电脑场景及 `close_laptop` 合盖任务，物体标识为 `laptop`。通用预览初始开盖 105°，显示区为不透光黑色反射表面。

## 文件

- `model/scene.usda`：资产入口，包含质量、粗略碰撞体和铰链定义。
- `model/visual.usda`、`model/textures/`：外观网格及四张实际引用的贴图。
- `metadata/physical_properties.json`：尺寸、质量分配、铰链参数及假设。
- `metadata/measurements.json`：源包的测量说明，保留测量与假设的区别。
- `metadata/provenance.json`：原始压缩包名称、SHA-256 和本地文件校验。

## 使用

配置位于 `env_cfg/laptop.json`。执行 `./scripts/laptop.sh view` 打开组合场景；执行 `./scripts/python.sh scripts/preview_scene.py --config env_cfg/laptop.json --views overview camera_f` 输出静态预览。

## 参数与限制

合盖尺寸约 328 × 225 × 15 mm，总质量 1.44 kg；铰链范围 0–135°，正开盖对应 USD 的负 X 轴旋转。质量分配、惯量和碰撞盒来自源包假设，尚未在本项目重新辨识。源包的开启 6 N、关闭 2–3 N 数据仅作后续建模参考。

通用静态预览和合盖示范回放关闭物理推进；`envs/close_laptop/` 另有独立铰链阻力夹具，不等同于机器人接触验证。单独加载资产的原生重力与铰链不等同于源包的辨识动力学。屏幕反射来自当前环境，光学参数未经实测；键盘与外壳保留照片贴图，黑色屏幕边框由场景配置覆盖。运行不依赖源包原仓库。
