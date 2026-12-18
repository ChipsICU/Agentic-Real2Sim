# 工具盒、电脑与电源线准备场景

这三个场景采用与现有 laptop 场景相同的组织方式：从标准任务资产创建新 USD 层，通过 `envs.common.scene.build_base()` 放入已有的 Split Aloha、工作台和实验室；共用机器人相机、渲染设置及静态预览工具。源模型不会被场景摆放或动画修改。

## 运行

```bash
./scripts/toolbox.sh view --animate
./scripts/computer.sh view
./scripts/computer_plug.sh view --animate

# 创建场景和检查布局，不打开窗口；输出目录须为新目录。
./scripts/toolbox.sh scene --output data/validation/toolbox_scene

# 使用现有公共预览入口，捕获机器人 front 相机和第三视角。
./scripts/python.sh scripts/preview_scene.py \
  --config env_cfg/computer.json \
  --views overview camera_f --output data/validation/computer_preview
```

`--config` 可选择新配置；`--output` 保存到 `data/validation/`。`--gui-seconds 10` 可限制窗口运行时间。旧命令 `./scripts/computer.sh plug` 兼容转入电源线场景。

`--animate` 是明确的运动学展示：工具盒演示 0–80 mm 抽拉，电源线回放原夹具记录中的命名位置列。它们没有执行机器人控制或新的受力仿真，不是本项目定义的 replay。电脑本体保持静态。

## 资产和配置

| 场景 | 运行资产 | 配置 | 当前状态 |
| --- | --- | --- | --- |
| toolbox | `assets/tasks/toolbox/` | `env_cfg/toolbox.json` | r05 外观；保留抽屉关节、质量、碰撞几何 |
| computer | `assets/tasks/computer/` | `env_cfg/computer.json` | 最新背部修正版 r0002；质量与摩擦未知 |
| computer_plug | `assets/tasks/computer_plug/` | `env_cfg/computer_plug.json` | 原电源线 r0007 与原验收电脑副本 |

每项均以 `model/scene.usda` 为入口，照片纹理在 `model/`，规格、物性说明和文件哈希在 `metadata/`。场景代码只写新场景层；配置中的 `layout` 控制物体 XY 位置和朝向，底面按已有桌面高度摆放。验证检查桌面支撑、整体投影、机器人和相机存在，以及静态物理开关。

电源线组合保留原验收电脑副本，未将新版电脑外壳替换进已验收接口几何。为了放在 1 × 0.6 m 的共享工作台上，场景配置调整了视觉软线的自由段路线和远端位置。这一摆放假设与原 PhysX 夹具轨迹分别记录，不改变或重标原验证结果。电脑本体的单独准备场景使用最新版。

## Object Builder 到本项目的接口

`object_builder/` 保持可独立运行的构建与 Agent/Critic 流程。其输出通过本项目适配器安装，不需要复制整个源项目：

```bash
./scripts/object_builder.sh export --run data/validation/my_object_run
./scripts/python.sh scripts/install_object_asset.py \
  --bundle data/validation/my_object_run/delivery-r0001 \
  --asset-id my_object --source-label my_object_run_r0001
```

安装器核对完整交付清单和独立重开记录，只复制 USD 实际引用的依赖；统一文件名和 `model/scene.usda` 入口，保存原始文件哈希及规格，并生成本项目的 `metadata/provenance.json`。已有资产不会被覆盖。之后任务配置的 `task` 指向新资产目录，机器人、相机、布局和控制留在场景层。

电脑电源线的任务构建流程位于 `envs/computer_plug/{build,assemble,prepare_physics}.py`，使用本地 `data/real/computer_plug/input.json`、标准资产中的电脑基体及 Object Builder，保留装配、PhysX 检查、独立重开和打包流程：

```bash
./scripts/computer_plug.sh build --help
# 新生成会调用配置的模型服务，必须使用新目录。
./scripts/computer_plug.sh build --runtime object_builder/runtime.local.json \
  --run data/validation/plug_new --output data/validation/plug_delivery_new
```

构建环境、凭据、SAM3D 依赖及权重仍按 [Object Builder 说明](../../object_builder/README.md) 配置；本次没有调用外部模型 API。构建器不会因安装成功而获得机器人任务验收状态。

## 原图、历史与验证

- 原图与输入：`data/real/{toolbox,computer,computer_plug}/`。
- 原交付、旧模型、源码与历史文档：`data/archives/object_import/initial_layout/`。原来的根目录 `toolbox/` 和 `computer/` 已归档。
- 原插合夹具轨迹：`data/validation/computer_plug/source_fixture/`。
- 原来独立工作室的渲染：`data/validation/object_import/`，只代表当时独立模型检查。
- 本次共享场景和回归证据：`data/validation/native_integration/`。

```bash
./scripts/python.sh -m unittest discover -s tests
./scripts/python.sh -m unittest discover -s object_builder/tests -t .
./scripts/python.sh scripts/validate_object_scenes.py \
  --output data/validation/object_scene_check
```

现有 `peg_insertion`、`close_microwave`、`close_laptop` 继续使用原模型。工具盒与电源线已按[任务约定](../reference/task_contract.md)接入共享专家接口；动作与输出说明见[新增专家任务](manipulation_experts.md)。电脑机箱本体只有静态模型，未定义独立操作目标。

## 本次验证结果

2026-12-03：仓库测试 75 项、Object Builder 测试 83 项通过。三个新组合场景及原 laptop 场景通过布局、相机、静态状态和保存后重载检查；三个新场景均通过公共预览入口生成第三视角与 front 相机图片。原有三项任务的采集 dry-run 通过。

原有运行资产、机器人、旧任务配置和实现经逐文件比对保持不变；旧迁入目录归档后，2,026 个原文件校验仍通过。真实交付包安装、原电源线候选的装配准备和物理规格编译也已检查，未重新调用远程生成服务或执行机器人动力学。汇总见 data/validation/native_integration/summary.json（本地 `data/validation/native_integration/summary.json`）。
