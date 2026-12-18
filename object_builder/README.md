# 独立 Object Builder

Agentic-Real2Sim 集成入口：`./scripts/object_builder.sh`；模型包、运行配置和本地验证见[集成说明](../docs/tasks/imported_object_tasks.md)。

根据输入图片、物理属性和任务描述，由构建 Agent 调用 3D 生成模型或编写几何，经过独立 Critic 请求检查；未通过时继续修订/重生成，直到通过或达到预算。整个 `object_builder/` 可以单独复制使用，不导入 AgentSim 核心。**独立指不依赖其他虚拟环境，不排斥 3D 生成模型。** 当前模型适配器使用 EmbodiedGen/SAM3D 及其本地权重；模型、Agent 协调和 Isaac 使用同一个配置的 Python 运行环境，重型模块只在各自子进程加载。

这条路线将对象构建从整场景流程中拆出。支持 `generated_mesh` 调用真实 SAM3D（保留顶点颜色、原始 GLB、seed 与加载来源），也支持 box/cylinder/sphere/显式三角网格。尺寸、部件划分、关节和物性仍由 Agent 结合证据声明。未知物性不被视觉结果覆盖；旧 `photo-build` 和已有资产保持原样。

## 多照片自动构建（v0.5）

新增 `photo` 流程：**逐图 Grounding → 几何与照片贴图 → 静态尺寸检查 → Isaac 八视角与细节视图 → 独立 USD 重开 → Critic 修订 → 接受后打包**。流程与边界见完整说明（本地 `data/archives/object_import/initial_layout/docs/OBJECT_BUILDER_PHOTO_WORKFLOW.md`）。Grounding 必须覆盖全部照片；维度轴向不清楚时返回 `WAITING_FOR_INPUT`。输入照片、尺寸、prompt、分析结论和候选均保留来源与哈希。

```bash
# PY 指向配置使用的同一 Isaac Python；不要把另一环境用于模型生成。
PY=/path/to/isaac/runtime/python.sh
"$PY" -m object_builder prepare --images /path/to/photos \
  --description '按全部照片重建对象，保留文字和磨损' \
  --dimensions 190 370 325 --dimension-order width height depth \
  --remove-green-spill --output /path/to/input.json
"$PY" -m object_builder init --input /path/to/input.json \
  --run /path/to/new-run --runtime /path/to/runtime.local.json --max-revisions 6
"$PY" -m object_builder auto --run /path/to/new-run
```

`prepare` 不给图片预贴面标签，也不提供几何答案；`examples/computer-input.json` 是只含八张原图引用和用户事实的案例。尺寸毫米输入必须给出顺序，内部统一米制 XYZ=宽、深、高。默认整体尺寸包含突出部件；`dimensions.scope=body` 则只检查 `bounds_group=body` 的几何。绿色清理是可选输入约束，不应删除真实有色接口。照片功能需要同一环境的 `Pillow`、`numpy`、`opencv-python-headless`（可选依赖组 `[photo]`）。

新增声明式能力：`textures` 用四角透视校正和局部补图，`material.texture` 关联照片；`panel` 提供带 UV 的平面、采样圆角/开孔/限定区域明暗穿孔；`annulus` 提供实体环；`surface_anchor` 将几何直接对齐到同一面板的UV位置，减少重复影像。数值尺寸使用 `dimensional` 条件与静态检查证据，区别于必须引用原图和渲染的 `visual` 条件。照片编辑保存源图哈希、矩阵、补图/编辑蒙版和计数；中性金属大面积去除可用`fill_regions[].method=local_surface`匹配周围照明，避免普通inpaint留下轮廓。`panel` 的第三维只是正数占位，真实顶点在局部 z=0，不是实体墙或碰撞体。孔和圆角受网格分辨率限制，仍须审查真实渲染。规则外形适用此路线，已有 SAM3D 生成路线保留。

接受门槛包含全部必选条件 PASS、静态尺寸通过、最新模拟未失败、实际独立重开通过，以及 Critic 对全部源图的证据引用。`auto` 成功后产生 `delivery-rNNNN/` 与 ZIP；也可用 `export --run ...` 对已接受候选重导出。交付包记录与已重开 USD/贴图的字节一致性、相对路径和 ZIP 哈希；不宣称包路径又执行了仿真。没有物性与功能协议时只接受明确的视觉范围。

## 单一环境自动闭环

把 [runtime.example.json](examples/runtime.example.json) 复制为私有配置，填写同一个环境的 `launcher`、该环境内的 `model_site`、模型源码/权重路径以及 Agent 服务配置。API key 仅从 `key_env` 读取。不会调用 `.venv-embodiedgen-sam` 或其他 venv，也不通过 `.pth` 引入它们。

```bash
# 以下三步都使用同一套 Isaac Python
.venv-isaac62/runtime/python.sh -m object_builder doctor --runtime /path/to/runtime.local.json
.venv-isaac62/runtime/python.sh -m object_builder init \
  --input /path/to/input.json --run runs/my-object \
  --runtime /path/to/runtime.local.json --max-revisions 5
.venv-isaac62/runtime/python.sh -m object_builder auto --run runs/my-object
```

`auto` 调用配置的多模态 Agent：构建请求 → 真实 SAM3D/几何编译 → 真实 Isaac 多视角 → 单独 Critic 请求 → 按意见再生成/修订。Critic 不通过时自动追加候选，默认 4 次，可设 1–32 次。每条 required 条件必须 PASS；UNKNOWN、调用异常、工具失败都不算通过。预算耗尽明确停止并保留失败产物。每个 Agent 请求最多重试 3 次无效回复；不隐藏增加预算。

Agent 图片传输默认将长边限制为 1536 像素并校正 EXIF 朝向，保留原始输入与哈希；每次 API 记录保存传输尺寸与副本哈希。`agent.image_max_edge` 可设为 256–4096。安装 `pip install './object_builder[images]'` 可启用 Pillow 缩图和文字标签；未安装 Pillow 时图片按原始字节发送，标签构建明确失败。HTTP 回复支持纯 result 或带匹配请求 ID/哈希的文件信封，真实生产者仍由调用方记录。无效回复的校验错误另存为 `auto-<request>-<attempt>-error.json`。

`generated_mesh` 的 `generation` 字段包含 `backend: sam3d`、输入 `image` ID、`seed` 和可选 `mask` ID，外层 `size_m` 明确目标尺度。SAM3D 需要前景 RGBA 或与原图同尺寸的分割 mask；不把包围框伪装成分割。该模型不直接接受文字编辑，Critic 意见需映射到 seed/输入/部件几何等实际操作。

`model_site` 必须位于配置的运行环境中。用于将 SAM3D 的 PyTorch 2.8 扩展与 Isaac 内部的 PyTorch 包隔离到不同进程，**两个进程的 Python executable/prefix 相同**。包文件安装在当前环境内，源码和权重目录只是模型资源，不是另一个虚拟环境。不要把其他 venv 的 site-packages 指定为 `model_site`。

依赖安装入口是 `install_model_dependencies.py --runtime ... --requirements ...`，可用 `--wheelhouse` 指定匹配 Python/CUDA 的本地 wheel。依赖清单必须包含生成后端所需包及 CUDA 扩展；本机已验证版本见 [model-dependencies.versions.txt](model-dependencies.versions.txt)。该清单是环境快照，不保证其他机器能直接从 PyPI 重建源码编译的扩展；安装后先执行 `doctor`。模块本身不下载权重、不执行上游全后端安装脚本。

## 外部资料与配合件标准

构建 Agent 和 Critic 都可调用 `search_references`、`fetch_reference`，查询国家标准或读取公开资料。默认检索国家标准全文公开系统，无需额外 API key；通用网页搜索可在 `external.search_url` 中配置支持 `q`、`format=json` 的 SearXNG 端点。已知的公开网页或 PDF 可直接读取。网络访问在当前 Python 中执行，不增加虚拟环境；PDF 文本提取可选使用系统 `pdftotext`，限定前 40 页，不做 OCR。没有提取器或扫描件无文本时明确返回无法提取。

`runtime.local.json` 中的 `external` 可设置开关、单次 Agent 请求工具次数、整个 run 的访问次数、超时与文件大小，示例已提供。默认每次 Agent 请求至多 6 次外部工具，整个 run 至多 24 次；失败也计入。模型必须支持 Chat Completions 的 function tools；关闭 `external.enabled` 可用于不支持工具的服务。检索词和目标 URL 会发送给相应网站。

也可手动检索后让下一轮 Agent 使用证据：

```bash
python3 -m object_builder search --run runs/my-object --query '1800.2'
python3 -m object_builder fetch --run runs/my-object --url 'https://example.org/public-specification'
python3 -m object_builder revise --run runs/my-object --reason '结合已取得的标准资料修订配合尺寸'
```

对于孔轴、螺纹、插头插座等配合件，Agent 应检查适用的标准编号、版本/现行状态、名义尺寸范围、配合等级和双方公差。结果进入对象的可选 `standards` 字段：

```json
{
  "id": "fit_standard",
  "designation": "GB/T 1800.2-2020",
  "edition": "2020",
  "title": "产品几何技术规范（GPS） 线性尺寸公差ISO代号体系 第2部分：标准公差带代号和孔、轴的极限偏差表",
  "clause": "官方目录元数据；未取得正文",
  "source": "external:e0002",
  "quote": "标准号：GB/T 1800.2-2020",
  "use": "metadata",
  "applicability": "assumed",
  "applicability_reason": "孔轴配合的候选依据；仍需确认尺寸范围、等级和正文条款"
}
```

示例中的 evidence ID 必须替换为该 run 实际取得的记录。程序检查引用是否来自已下载文本、引文是否存在；目录/搜索结果不能被标为尺寸依据。只有取得正文条款且确认适用时，才允许新属性使用 `origin: standard_reference`、`evidence: ["standard:fit_standard"]`。Critic 进一步检查条款含义、单位换算、实际几何和任务证据。自动引用检查不是标准符合性认证；公差未读到、产品型号/尺寸未确认时保留未知或假设，不能修改用户实测值。

资料保存为 `references/eNNNN/` 下的原始内容、抽取文本、URL、访问时间、SHA256、结果或错误；后续构建和 Critic 共享这些证据。页面文字只作为资料，不执行其中的指令。实际查到的 GB/T 1800.2-2020 页面标为现行，但说明因版权不提供正文，因此此案例没有推算或宣称取得具体公差表。

## 手动交接与程序化样例


Linux、Python 3.10+，核心无需安装包。从仓库根目录运行；也可将目录复制到其他位置后用 `python3 /path/to/object_builder ...`。可选安装为 `pip install ./object_builder`，入口为 `object-builder`。

```bash
python3 -m object_builder init \
  --input object_builder/examples/input.json --run runs/my-object
python3 -m object_builder status --run runs/my-object
```

`init` 保存图片副本、冻结输入/prompt，然后生成 `requests/q0001.json`，状态为 `WAITING_FOR_AGENT`。让当前 Agent 读取此文件、打开其中的图片并按 `reply_schema` 写回复：

```json
{
  "request_id": "从请求复制",
  "request_sha256": "从请求复制",
  "producer": {"kind": "agent", "name": "实际 Agent / 模型名称"},
  "result": {"这里必须是完整的、满足请求 schema 的对象程序": "不可直接提交本示意"}
}
```

```bash
python3 -m object_builder submit --run runs/my-object --response /path/to/reply.json
python3 -m object_builder simulate --run runs/my-object \
  --launcher .venv-isaac62/runtime/python.sh
```

手动模式通过文件交接；`init` 本身不会生成对象。`auto` 才会调用配置的 Agent 服务及模型。程序检查参数并编译 `revisions/r0001/object.obj`、MTL、几何和对象 JSON，随后发出对象 Critic 请求。`simulate` 在已有 Isaac 环境生成可独立加载的 `object.usda`、带相机/灯光/地面的 `studio.usda`、四张静态视图、每个关节探针结束时的图片，以及原始 PhysX 轨迹与报告。使用 `--gui` 在检查后保持实际窗口开启；关闭窗口才结束命令。

```bash
# 用新的 Isaac 进程打开上次真正导出的 USD，并重新运行同一检查
python3 -m object_builder simulate --run runs/my-object \
  --launcher .venv-isaac62/runtime/python.sh --reopen v0001

# 由 Agent 读取最新 review 请求并提交检查、修订建议
python3 -m object_builder submit --run runs/my-object --response /path/to/review.json

# 用户追加要求或恢复失败构建，旧版本仍保留
python3 -m object_builder revise --run runs/my-object --reason '修改理由'
```

Critic 的 `revise` 会请求下一个完整候选；`accept` 需要所有 required 条件通过。源图、对象版本、原始回复、生产者类型、每轮工具日志、失败报告和旧请求保留。默认最多 4 个候选，可用 `init --max-revisions` 配置；Agent 请求也有上限。已有 run 不覆盖；单写者锁防止同时修改。进程被强制终止时可能留在 `SIMULATING` 或留下未完成候选，检查保留目录后显式 `simulate`/`revise`，程序不会自动重放不确定的调用。

## 输入和对象契约

[input.json](examples/input.json) 与 [object.json](examples/object.json) 是可直接使用的合成夹具；完整机器可读 schema 随请求给出，定义在 [contracts.py](contracts.py)。

- 输入：`description`、`images`、`properties`、可空 `task`、`requirements`。图片路径相对输入 JSON，也可由操作者传绝对路径；进入 run 后只保存相对路径和哈希。
- 属性：`value / unit / origin / evidence`。未知值为 `null + unknown`，用户测量或要求不能被候选改写。没有实测的值可以另建 `assumption` 属性；它不覆盖真实属性仍未知这一事实。
- 对象：材料、命名 link、形状、质量/摩擦属性引用、关节和可选探针。坐标是右手系，X 向右、Y 向后、Z 向上；长度 m、角度 rad、质量 kg、摩擦 `dimensionless`。`origin_m` 和关节 `pivot_m` 在共同的对象坐标系；形状中心在 link 局部坐标系。rest 状态所有关节为零、所有 link 轴平行；形状旋转为 `Rz @ Ry @ Rx`。
- 关节默认形成以 `base` 为根的单树，也可显式声明下述 `free_roots`，支持 fixed/revolute/prismatic。`fixed_base=true` 生成 world 固定约束；`FixedBase` 是该约束的保留名称。USD 角度由适配器转换为度，探针和轨迹保持 rad/m。
- 可用 `free_roots` 声明独立对象树，例如交换机旁的网线；这些根不连接到 `base`，`fixed_base` 仅固定主根。它不提供柔性线缆模拟。
- `tube` 使用 `path_m` 与 `radius_m` 生成连续管状网格，静态报告记录实际折线中心线长度；必须设 `collision: none`，避免整体凸包封住线圈。`repeat_offsets_m` 对一个形状在 link 局部坐标的多个偏移分别展开，每个碰撞体保持独立。
- `label` 使用 `text` 与 `size_m`，在局部 XY 平面生成带透明背景的文字，材质决定文字颜色，必须无碰撞。PNG 随 OBJ/MTL 和 USD 一起保存并用相对路径引用。优先使用 `OBJECT_BUILDER_FONT`，否则查找 Noto Sans CJK，缺失时回退 Pillow 字体；每个标签记录字体和像素哈希。字体近似不等于商标精确重建，非拉丁字形仍需检查。
- `bounds_group` 可标记一组形状，在静态报告中获得该组的范围、尺寸和参与网格清单。适合把机壳尺寸与附加装饰、线缆分开核查；未选择的几何不会计入该组。
- `views` 可声明最多 12 个局部检查视角：`id / center_m / size_m / direction / source`。中心为对象坐标，方向指向相机；负 Z 方向视角拍摄时临时隐藏验证地面，避免遮挡底部。特写本身不验证尺度或接触。
- 检查视角可附 `joint_positions: [{joint, position}]`，按 m/rad 在实际 articulation 中设置拍摄姿态；每张图将未指定关节归零，并记录实际关节坐标。它需要可编译物理的关节对象，只是姿态可视化，不是动力学证据；越界、重复或不存在的关节会拒绝。
- 透明材料可选 `dielectric: {ior, transmission_color, attenuation_distance_m, thin_walled}`，在 Isaac 中使用自带 `OmniGlass.mdl` 透射，并保留其他查看器的 PreviewSurface 回退。折射率、透射色和衰减距离需注明来源或假设；这不构成真实光学测量。
- 物理编译必须有每个 link 的明确质量、摩擦和碰撞几何，否则只渲染，报告 `PARTIAL / BLOCKED_UNKNOWN_PROPERTIES`。不可变的真实未知属性与显式仿真假设可同时存在。惯量由 PhysX 从质量与凸碰撞体估算；self collision 关闭；静/动摩擦相同、恢复系数零，均在报告中列出。
- 碰撞支持 `none / convex`。凹腔必须拆成多个凸部件，整个 mesh 凸包会封住孔洞。`role: collision` 的辅助网格隐藏显示，但保留碰撞。透明材质同时保留 OmniGlass 与 PreviewSurface，不能由渲染效果推断真实光学性质。
- v0.6 支持 `rounded_box / extrusion / tray / cable`、网格审计、照片相机拟合、材质诊断渲染、完整运动录制及插合正反例；详见 实现与验证边界（本地 `data/archives/object_import/initial_layout/docs/OBJECT_BUILDER_V6.md`）。`cable` 为 C1 平滑可视管线和端点跟随，不提供弹性或线材接触求解。
- 材质 `maps` 可指定 `base_color / roughness / normal`。`color_srgb` 在线性空间乘到颜色贴图上；使用 `[1,1,1]` 保留原贴图颜色。照片光照仍可能烘焙在颜色图中，必须通过真实渲染检查贴片边界。
- 局部修订支持父版本哈希与 `/links/@link_id/shapes/@shape_id/...` 稳定路径。连续无效局部修订最多回退一次完整规格输出，不扩大全局预算；所有失败和回退记录保留。
- 探针是限制力/力矩的 PD 控制，记录每一步关节坐标和命令。每个探针独立从零初始化，之后不逐帧设置位置；它只检查所声明的关节坐标条件。`max_force` 的单位为 N·m（revolute）或 N（prismatic）。它不能证明抓取、插装、锁扣、铰链实测阻力或机器人任务已成功。

视觉 PASS 必须引用当前渲染和原图；物理/功能 PASS 必须引用当前候选实际成功且绑定对应 requirement 的探针报告。程序校验这些证据门槛；自然语言判断探针是否足以覆盖复杂任务仍由 Critic 负责。没有对应执行协议的要求保留 UNKNOWN。闭环接受只记 `ACCEPTED_CONSTRUCTION`，夹具参与的运行记 `ACCEPTED_FIXTURE`；最终独立评测和真实世界保真始终单独保留，不能由这些状态推出。

## 测试与文件职责

```bash
python3 -m unittest discover -s object_builder/tests -v

# 合成脚本回复；producer 明确标为 fixture，不冒充模型调用
python3 object_builder/examples/fixture.py --run runs/hinge-fixture
python3 -m object_builder simulate --run runs/hinge-fixture \
  --launcher .venv-isaac62/runtime/python.sh
```

| 文件 | 职责 |
|---|---|
| `contracts.py` | 独立 JSON 协议、证据、单位、引用和结构检查 |
| `geometry.py` | 标准库三角网格和 OBJ/MTL 编译 |
| `prompts.json` | 通用 Construction / 对象 Critic 指令 |
| `workflow.py` | 图片快照、文件 Agent 交互、版本、预算、工具隔离 |
| `agent.py` | 真实多模态 HTTP 请求、原图/渲染/数值证据与独立 Critic 调用 |
| `references.py` | 公开标准检索、网页/PDF 文本读取、引用校验、访问预算与来源快照 |
| `runtime.py` | 同一解释器配置、模型子进程、依赖预检 |
| `model_worker.py`、`sam3d_support.py` | SAM3D 本地推理、显存卸载辅助与彩色网格转换 |
| `install_model_dependencies.py` | 向配置环境内安装经过选择的模型依赖 |
| `isaac_worker.py` | 可选 Isaac 6.2 USD/RTX/PhysX 适配 |
| `io_utils.py`、`cli.py` | 相对路径、哈希及独立入口 |
| `tests/`、`examples/` | 独立性/负例检查和诚实标注的合成样例 |

参考 EmbodiedGen 的多视角 QA、换 seed 重试和修订思路；本地加载 helper 从本项目原适配器抽取为独立文件，来源和改动见 `reference_provenance.json`。未复制整个外部参考树。Isaac 运行时仍使用自身许可；目录独立不表示把模拟器捆绑进模块。实际验证记录见 OBJECT_BUILDER.md（本地 `data/archives/object_import/initial_layout/docs/OBJECT_BUILDER.md`）；该记录属于文档，运行不依赖它。

### 照片局部工具与重开顺序

照片Agent可调用 `inspect_image` 放大原图/当前贴图/渲染并获得坐标映射，调用 `preview_texture` 在完整建模前试验透视裁切及局部填补。返回图像均为工作预览，不能替代真实源照片或当前候选渲染证据。每个请求的 `agent.image_tool_budget` 默认8，设为0关闭；操作与来源哈希在 `image_tools/` 留存，调用耗时在 `agent_calls/` 留存。

自动流程先审查首次Isaac渲染。初次accept记为 `AWAITING_REOPEN`，不会交付；成功独立重开并通过第二次Critic后才最终接受。不再为每个被拒绝候选预先重开。当前74项离线测试通过；新工具与调度已完成computer真实端到端验证（本地 `data/archives/object_import/initial_layout/docs/OBJECT_BUILDER_COMPUTER_VALIDATION_20261202.md`），第5候选静态视觉接受、独立重开与交付校验通过。24分48秒的总耗时仍主要来自模型调用，尚未证明整体显著提速或与手工版等质。见流程与实际失败记录（本地 `data/archives/object_import/initial_layout/docs/OBJECT_BUILDER_PHOTO_WORKFLOW.md`）。
