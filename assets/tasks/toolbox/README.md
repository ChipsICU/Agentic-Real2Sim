# toolbox

## 用途

用于共享 Split Aloha、工作台和实验室中的toolbox准备场景。

## 文件

- `model/scene.usda`：唯一运行入口及实际引用的贴图。
- `metadata/physical_properties.json`：物性、来源和限制。
- `metadata/provenance.json`：源文件哈希及当前资产完整清单。

## 使用

`./scripts/toolbox.sh view` 打开组合场景；配置位于 `env_cfg/toolbox.json`。公共静态预览：

```bash
./scripts/python.sh scripts/preview_scene.py --config env_cfg/toolbox.json --views overview camera_f
```

## 参数与限制

外壳尺寸 108 × 161 × 60 mm，质量 0.12 kg；抽屉质量 0.01 kg。抽拉范围为 0–80 mm。原生碰撞和关节定义保留，展示中不推进物理。

已接入本项目的机器人专家与统一诊断采集。运行 `./scripts/toolbox.sh expert`；用 `replay --output <运行目录>` 查看物理轨迹。详见 [专家说明](../../../docs/tasks/manipulation_experts.md)。原图与历史记录分别保存在 `data/real/` 和 `data/archives/object_import/`。
