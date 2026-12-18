# 插头插入资产

用途：插头、插排、托架和接触材质。

## 文件

`model/scene.usda` 为任务组合入口，`model/textures/` 保存材质贴图。 `metadata/provenance.json` 记录本地文件校验值和来源说明。

## 使用

从仓库根目录执行：

```bash
`./scripts/peg_insertion.sh --view`
```

## 参数与限制

接触力和任务控制在 `envs/peg_insertion/` 实现，物体组合不包含机器人。
