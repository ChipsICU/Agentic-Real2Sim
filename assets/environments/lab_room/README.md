# 实验室资产

用途：共享实验室的材质、纹理和外观参考。

## 文件

`model/textures/` 与 `model/materials/` 保存运行资源；场景由 `envs/common/lab_room.py` 程序化生成。 `metadata/provenance.json` 记录本地文件校验值和来源说明。

## 使用

从仓库根目录执行：

```bash
`./scripts/python.sh scripts/preview_scene.py --views room windows ceiling`
```

## 参数与限制

布局、灯光和材质由照片估计，不是精密测绘或照度标定；此场景装饰不增加接触碰撞。
