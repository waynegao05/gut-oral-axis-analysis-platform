# Phase 16 双入口研究平台使用说明

## 先看哪个入口

| 场景 | 从哪里开始 | 可以看到什么 |
| --- | --- | --- |
| 只有完整口腔面板，没有临床病理资料 | 左侧「口腔—肠道轴结直肠风险研究」 | 25 折投票、标准化切点距离、各模型对照、面板覆盖和公共属丰度 |
| 有 Y 口腔全表及同人实测粪便 | 左侧，提交 Y 配对输入 | 在口腔结果旁增加 M 和 Moff，以及相对差异 |
| 已确诊结直肠癌，需要评估预后或核对当前用药 | 右侧「已确诊结直肠癌 PFS 预后与用药安全核对」 | 沿用病理表单、JSON 导入、V8 的 36/60 月 PFS 与独立药学核对 |

**公开版体验：** 选「02」→「标准示例」→「仅核对用药」，不需要模型。已配置 V8 时按钮为「运行分析」。原始临床 JSON 需另点「导入并回填表单」。

**已配置研究包：** 在入口 01 点「PAIR-Y」查看合成样本的 O、M 和 Moff。「导出 JSON 报告」只保存本批结果，不写入临床报告和患者库。切换入口不会把一侧数据填入另一侧。

## 启动与部署

- Windows 公开版：安装或完整解压，从开始菜单或 `GutOralAxis.Desktop.exe` 启动。见 [0.5.0 使用说明和模型卡](PLATFORM_0.5.0.md)。
- 浏览器：在项目根目录、已安装本项目依赖的 Python 环境里运行 `python -B enhanced_app.py`，访问终端打印的地址，默认是 <http://127.0.0.1:8765>。不需要再开 FastAPI 或 Node。
- 源码模式查找项目的 `outputs/phase15_outer_final/deploy_bundle` 和 `config/releases/ac_icam_real_outcome_pfs_v8.json`。口腔模型在首次有效请求时加载，进程关闭后释放。
- 公开桌面版附 CPU 运行时和药学资源，**不含任一模型**。仅在持有授权文件时将完整的 `deploy_bundle` 目录和/或 `ac_icam_real_outcome_pfs_v8.json` 放到程序旁的 `Models` 子目录并重启。缺少研究包时入口 01 显示「本地研究推理包未就绪」。
- `npm run build:desktop-web` 只更新 Web 资源。公开构建使用 `scripts/build_windows_desktop.ps1 -ExternalModels -RunSmoke`，详见[分发指南](WINDOWS_GUI_DISTRIBUTION.md)。不要分发配置了模型的测试目录。

## 面板准备

每批最多 32 份同类样本，请求编码后不超过 16 MiB。只提交去标识样本编号。下载 JSON 模板可查看完整特征 ID；替换示例时务必替换全部测量值和编号，移除 `synthetic` 及 `example_id`。字段名、局部列序与 ID 取自本机冻结包的 `axes.json`。

| 类型 | 必需字段 | 要点 |
| --- | --- | --- |
| STAT 口腔 | `genus` 1,777 列，`fine` 3,827 列 | 可选 `site` 和 `local`，须同时提交。局部计数宽度 C 8,413 / U 13,751 / X 10,987 / Y 25,128 |
| 原生拭子 | `strict140` 140 列、`native` 和 `available` 各 4,287 列 | 前 2,181 列 Z，后 2,106 列 W。按实际平台完整标记一段为真。已测为零仍为真，未测槽位须为零且为假。相同 OTU 名称用 Z: 或 W: 区分 |
| 配对输入 | 上述 Y 口腔全表含 local，另加 `stool_genus` 1,777、`stool_local` 25,128 | 确认同人同行。JSON 设 `same_subject: true` 或提供与口腔编号逐行一致的 `stool_sample_ids`；表格选择 Y 并勾选同人确认 |

- **JSON**：单样本可用特征编号到值的字典，或按冻结轴排列的一维数组。多样本用行矩阵和 `sample_ids`。相对丰度用小数，整轴总和大于 0 且不超过 1。原始整数计数请用 `units: "count"` 或按轴声明；局部计数保持整数。公共属计数除以完整对应面板的总量，不能把 140 个属单独归一。
- **CSV / TSV**：UTF-8。按特征行提供 `feature_id,abundance`、`taxon,count` 等两列表，或首列为特征 ID、后面各列为样本。也可每行一份样本，表头如 `sample_id,genus:6,fine:9,…`。省略号仅用于说明，上传必须含全表。分表使用字段名作文件名，例如 `genus.csv`、`fine.tsv`，一次选中所需全部表；各表样本 ID 和顺序必须相同。
- **五项标志菌**：右侧表单五菌值不能补零当作测序数据。缺少全表时先体验合成示例，再向测序方索取完整面板及分类注释。

## 如何读结果

主线 O 的 25 个成员分别使用自己的切点，13 票及以上为研究阳性。标准化切点距离取各成员与各自切点的差除以各自训练标准差后再平均，正负代表平均位置，不代替多数票。Oeq、Oraw 与 O 同分数但切点不同。A1 是口腔基线；S 仅在有配对支持的 Y 局部测量及放行折上启用，否则沿用 O。M 加入实测粪便，Moff 保留粪便主效应但关闭跨侧消息；M − O 和 M − Moff 回答的是不同问题。

Phase 15 是横断面研究。新输入的 25 票用于研究排序，不是个体患癌概率、临床筛查结论或历史队列的留折验证结果。多部位同管混合口腔拭子仍需独立临床验证。左路不生成处方或改药建议，右路 V8 不使用左路评分。

## 接口与联调

| 动作 | Flask | 本地引擎 |
| --- | --- | --- |
| GET 就绪状态 | `/research/oral-axis/schema` | `/api/v1/oral-axis/schema` |
| GET 合成样例 | `/research/oral-axis/examples` | `/api/v1/oral-axis/examples` |
| POST 研究推理 | `/research/oral-axis/analyze` | `/api/v1/oral-axis/analyze` |

本地引擎由桌面宿主管理，仅回环访问，沿用 `X-GOA-Engine-Token`。两端成功响应都从 `oral_axis_result.samples` 读取结果。请求可以直接使用合成示例的 `payload`，或 `{"files":[{"name":"genus.csv","content":"…"},{"name":"fine.tsv","content":"…"}]}`。客户端例见 [TypeScript SDK](../../packages/client/README.md)。临床端点 `/standardize` 和 `/analyze` 保持原契约。
