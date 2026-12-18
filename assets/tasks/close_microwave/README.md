# 微波炉关门资产

用途：微波炉及其门、按钮和锁钩。

## 文件

`model/scene.usda` 为物理组合入口，引用 `model/visual.usda`；贴图位于 `model/textures/`。`metadata/` 还包含物性、锁钩几何和相机标定。 `metadata/provenance.json` 记录本地文件校验值和来源说明。

## 使用

从仓库根目录执行：

```bash
`./scripts/close_microwave.sh view --overview`
```

## 参数与限制

门范围 0–105°、初始 90°；锁钩最后约 10° 啮合，门边法向峰值 11.6 N。回放为记录关节动画，独立物理夹具不代表机器人闭环接触验证。
