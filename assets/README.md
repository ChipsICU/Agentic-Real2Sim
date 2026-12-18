# 资产目录

任务物体位于 `tasks/<task_id>/`，共享场景位于 `environments/<environment_id>/`。两类资产都使用以下结构：

```text
<asset>/
├── README.md          # 用途、文件说明、运行入口和限制
├── model/             # 运行时 USD、贴图和材质
└── metadata/          # 来源、校验值、几何或标定参数
```

USD 资产统一以 `model/scene.usda` 为入口；程序化实验室的入口为 `envs.common.lab_room.apply`。`metadata/provenance.json` 记录资产标识、入口和文件 SHA-256。目录与项目自有文件使用 `snake_case`，不以修订号、临时名称或展示名称组织目录。

| 目录 | 内容 |
| --- | --- |
| `tasks/peg_insertion` | 插头、插排、托架和接触材质 |
| `tasks/close_microwave` | 微波炉、门关节、锁钩几何及相机标定 |
| `tasks/toolbox` | 工具盒和抽屉，原有命名连杆、碰撞体及关节 |
| `tasks/computer` | 最新背部修正的电脑静态模型 |
| `tasks/computer_plug` | 电脑、电源线与接口组合，保留其原验收版本 |
| `tasks/laptop` | 笔记本电脑、黑色反射屏幕与铰链定义（静态准备场景） |
| `environments/workbench` | 工作台及基础场景 |
| `environments/lab_room` | 共享实验室材质和贴图 |

机器人属于 `robots/split_aloha/`；其中上游模型、许可证和 CAD 原文件保留来源命名，项目运行输出统一写入 `data/`。
