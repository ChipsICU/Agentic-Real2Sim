# 工作台资产

用途：共享工作台、地面和基础场景。

## 文件

`model/scene.usda` 为组合入口，原始桌面和地面贴图位于 `model/textures/`。 `metadata/provenance.json` 记录本地文件校验值和来源说明。

## 使用

从仓库根目录执行：

```bash
`./scripts/python.sh scripts/preview_scene.py --views overview`
```

## 参数与限制

任务通过组合层设置工作台位置，保留基础几何和贴图。
