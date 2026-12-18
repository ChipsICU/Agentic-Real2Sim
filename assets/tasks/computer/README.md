# computer

## 用途

用于共享 Split Aloha、工作台和实验室中的computer准备场景。

## 文件

- `model/scene.usda`：唯一运行入口及实际引用的贴图。
- `metadata/physical_properties.json`：物性、来源和限制。
- `metadata/provenance.json`：源文件哈希及当前资产完整清单。

## 使用

`./scripts/computer.sh view` 打开组合场景；配置位于 `env_cfg/computer.json`。公共静态预览：

```bash
./scripts/python.sh scripts/preview_scene.py --config env_cfg/computer.json --views overview camera_f
```

## 参数与限制

单独电脑采用最新背部修正版 r0002；190 × 325 × 370 mm。质量、摩擦和接口接触参数未知。

当前是准备场景，尚未实现本项目定义的机器人 replay 或专家采集。原图与历史记录分别保存在 `data/real/` 和 `data/archives/object_import/`。
