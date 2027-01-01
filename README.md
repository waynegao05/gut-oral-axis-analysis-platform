# Gut-Oral Axis Analysis Platform | 肠口轴分析平台

**微谱智药 · Platform 0.5.0**　[下载 Windows 版](https://github.com/waynegao05/gut-oral-axis-analysis-platform/releases/tag/platform-0.5.0) · [安装与模型配置](docs/desktop/PLATFORM_0.5.0.md) · [测序面板与 API](docs/desktop/PHASE16_DUAL_ENTRY.md)

平台研究两个不同的问题：**口腔菌群能否区分结直肠癌病例与普通对照？确诊后，病理资料能否帮助估计无进展生存期？** 两个入口使用不同的模型和评价指标，结果不相加，也不互相替代。

| 从哪里开始 | 你手里的资料 | 能看到什么 |
| --- | --- | --- |
| [01 口腔与肠道菌群研究](#01-口腔与肠道菌群研究) | 完整口腔测序面板，可追加同人粪便；不要求癌症诊断或病理资料 | Phase 15 口腔图模型的 25 折投票、距切点的距离，以及实测粪便带来的变化 |
| [02 确诊预后与用药核对](#02-确诊预后与用药核对) | 确诊后的临床病理资料，或只提供用药核对信息 | AC-ICAM V8 的 36、60 月无进展生存（PFS）估计，或独立用药核对报告 |

**先看验证结果：** [01 早癌与全队列](#01-外层验证结果) · [02 确诊后随访](#02-预后验证结果)。入口 01 研究横断面排序，不预测未来发病时间；入口 02 不用于未确诊人群筛查。

## 快速启动

**Windows 用户**：安装 EXE，或完整解压 `CTM-Desktop-0.5.0-win-x64-*.zip` 后双击 `GutOralAxis.Desktop.exe`。无需另装 Python 或 Node.js。

**源码用户**：在项目根目录执行以下 PowerShell 命令。打开终端显示的地址，默认是 <http://127.0.0.1:8765>。

```powershell
python -m pip install -r requirements.txt
$env:GOA_PORT = "8765"
python -B enhanced_app.py
```

公开版提供工作台、输入校验、推理接口和药学库，不附带预测权重。两套模型可单独配置，无需同时安装。

| 本地已有的授权文件 | Windows 版（与程序同级的 `Models` 目录） | 源码版（相对项目根目录） |
| --- | --- | --- |
| 01 完整口腔研究包 | `Models/deploy_bundle/` | `outputs/phase15_outer_final/deploy_bundle/` |
| 02 V8 参数 | `Models/ac_icam_real_outcome_pfs_v8.json` | `config/releases/ac_icam_real_outcome_pfs_v8.json` |

放好文件后重启。入口 01 显示「本地研究推理包未就绪」时，示例、模板和预测均不可用，这不代表风险低。没有任何模型也可以打开 **02 → 标准示例 → 仅核对用药**，预后栏保留为 `--`。

## 01 口腔与肠道菌群研究

选择界面上的 **01 口腔—肠道轴风险初筛**。研究以口腔菌群为起点，先看单口腔模型能区分多少病例，再用同一个人的粪便测量检验肠道信息能否带来额外帮助。只交口腔样本时，系统不会把推断信号当成实测粪便结果。

### 从示例或自己的面板开始

1. **看单口腔结果**：点 `STAT-L` 或 `STAT-H` 对比两份合成面板；点 `OTU-ZW` 查看带测量掩码的拭子示例。
2. **看口肠配对结果**：点 `PAIR-Y`。同一份合成样本同时显示只用口腔、加入粪便、关闭跨侧消息三种结果。
3. **换成自己的数据**：点「下载模板」核对列名，替换全部示例值与编号，移除 `synthetic` 和 `example_id`。拖入 JSON、CSV 或 TSV，选好面板与单位后点「执行 25 折集成推理」。每批最多 32 份同类型样本，请求上限 16 MiB。
4. **保存结果**：点「导出 JSON 报告」。报告只含本批研究结果，不自动写入入口 02 的患者记录、预后或用药建议。

| 测量模式 | 完整输入 | 如何避免误读 |
| --- | --- | --- |
| STAT 单口腔 | `genus` 1,777 列 + `fine` 3,827 列 | 可追加 C、U、X 或 Y 局部表，`site` 与 `local` 一起给出 |
| 原生拭子 OTU | `strict140` 140 列 + `native` 4,287 列 + 等长 `available` 掩码 | 掩码表示是否测过；测过但未检出与没有测量不同 |
| Y 口腔和同人粪便 | Y 口腔全表含 `local`，另加 `stool_genus` 1,777 列、`stool_local` 25,128 列 | 两侧逐行对应；用 `same_subject: true` 确认同人，或提供逐行匹配的 `stool_sample_ids` |

**手工填写的五项菌值不能补零代替测序全表。** 请用去标识编号，按冻结面板的特征 ID 和顺序提交。计数与相对丰度的写法、多个文件如何命名见[面板准备](docs/desktop/PHASE16_DUAL_ENTRY.md#面板准备)。

### 模型和结果怎么看

主线 `O` 在口腔基线 `A1` 上加入纯口腔菌群图神经网络（GNN）和四步 CTM，由预校准的有序比例风险头学习疾病分期顺序。这里的“四步”是图上的计算步骤，不是四次随访。

| 报告中的模型 | 用来回答什么问题 |
| --- | --- |
| `A1` 与 `O` | 在同一份口腔测量上，图模型相对精细菌群基线有多少变化？ |
| `Oeq`、`O`、`Oraw` | 同一口腔分数，改用等预算、主线或原预算切点，哪些样本会过线？ |
| `S` | 训练时学习同人配对信息，预测时只用口腔，能否保留额外信号？无 Y 局部测量或所在折不支持迁移时沿用 `O`。 |
| `M`、`Moff` | 仅配对输入提供。`M` 与 `O` 比较加入实测粪便的影响；`Moff` 保留粪便本身，只关闭口肠跨侧消息，用来判断交互是否另有贡献。 |

先看 `coverage` 中的实测和检出数量，再看 `models.O.positive_votes`。新样本由 25 个冻结成员分别判定，**至少 13 票表示超过研究切点，不是 52% 的患癌概率**。`mean_margin_sd` 是按各折训练标准差换算后到切点的平均距离，不替代投票；`top_genera` 列出检出的高丰度公共菌属，不是致病性排名。

### 01 外层验证结果

早癌组来自有明确分期的 X、Y 两个来源，共 **47 例 I/II 期病例（20 例 I 期、27 例 II 期）和 155 名普通对照**。全队列为 **593 例各期病例和 882 名普通对照**。早癌组包含在全队列中，不能把两行人数相加。

| 评价人群 | 单口腔模型 | AUC（95% 区间） | 低误报区 pAUC | 灵敏度 | 假阳性率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 早癌 | A1 基线 | 0.8647（0.8179–0.9052） | 0.6391 | 34.89% | 5.29% |
| 早癌 | **O 主线** | **0.8658（0.8196–0.9062）** | 0.6334 | **35.32%** | **5.94%** |
| 早癌 | S 迁移 | 0.8677（0.8222–0.9077） | 0.6314 | 36.60% | 6.06% |
| 全队列 | A1 基线 | 0.8994（0.8869–0.9111） | 0.6305 | 54.70% | 7.26% |
| 全队列 | **O 主线** | **0.9017（0.8900–0.9130）** | 0.6303 | **47.89%** | **5.87%** |
| 全队列 | S 迁移 | 0.9018（0.8901–0.9131） | 0.6302 | 47.99% | 5.90% |

**高 AUC 不等于高检出率。** 在主线切点下，O 的早癌灵敏度只有 35.32%；相对 A1 的早癌 AUC 差为 +0.0011（95% 区间 −0.0103 至 +0.0122），不能据此认定有稳定提升。全队列中，O 的误报更少，但灵敏度也更低。

**同人粪便带来了什么？** 在 Y 组全分期比较中，O 的 AUC 为 0.8185，加入实测粪便的 M 为 0.8414，保留粪便但关闭跨侧消息的 Moff 为 0.8423。结果支持继续研究实测粪便的贡献，尚不能把增益归因于跨侧消息，也未证明单口腔 S 已稳定学到同等增益。

这是 Phase 15 的受试者级重复五折验证，不是独立临床验证。每人每个种子只由未见本人的外层模型评分，五次结果按人汇总，**不是拿部署时的 25 票回测训练人群**。95% 区间来自 5,000 次按来源、诊断和分期分层的整人重抽。标准化 pAUC 只积分到假阳性率 4.71%，该上限不等于实际切点的假阳性率。多部位同管混合口腔拭子仍需独立验证。

### 01 接口示例

在已启动的 Flask 服务上先检查研究包。以下示例从服务获取完整合成配对面板，不需要手写数万列，也不读取患者数据。

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8765/research/oral-axis"
with urlopen(base + "/schema") as response:
    schema = json.load(response)
if not schema["available"]:
    print(schema["message"])
else:
    with urlopen(base + "/examples") as response:
        examples = json.load(response)["examples"]
    sample = next(item["payload"] for item in examples if item["id"] == "paired")
    request = Request(base + "/analyze", data=json.dumps(sample).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with urlopen(request) as response:
        result = json.load(response)["oral_axis_result"]["samples"][0]
    for name in ("O", "M", "Moff"):
        print(name, result["models"][name])
```

在 0.5.0 的合成 `PAIR-Y` 示例中，O 为 9/25 票，M 与 Moff 均为 21/25 票。加入粪便后判定变了，但关闭跨侧消息后票数没有变化。两者的标准化距离仍略有不同。这只是帮助读懂对照的示例，不计入上方验证结果。

桌面引擎对应前缀为 `/api/v1/oral-axis`，由宿主管理本机端口和令牌。详见[两端接口对照](docs/desktop/PHASE16_DUAL_ENTRY.md#接口与联调)。

## 02 确诊预后与用药核对

选择 **02 确诊预后与用药核对 (V8)**。载入「标准示例」或导入临床 JSON 后核对表单。这个入口不读取入口 01 的投票；未确诊或资料不完整时，仍可独立核对用药，不生成替代预后分数。

| 项目 | AC-ICAM V8 |
| --- | --- |
| 任务 | 已确诊结直肠癌患者的无进展生存（PFS），使用真实随访时间和删失状态 |
| 队列 | 246 名患者，71 个 PFS 事件；有配对肿瘤及正常组织 16S 测量 |
| 模型 | 五成员岭惩罚 Cox 模型；默认临床核心，提供肿瘤 RNA 实测 ICR 时使用扩展模型 |
| 输出 | 同队列参考风险百分位、36/60 月 PFS 估计及可靠性提示 |
| 版本 | `ac_icam_real_outcome_pfs_v8`，后端 `ac_icam_real_outcome_clinical_pfs`，药学模块 `pharmacy_assistance_v3` |

### 02 临床表单与 JSON

`POST /standardize` 负责标准化，`POST /analyze` 负责分析。只核对用药时在 `metadata` 中设置 `"task": "pharmacy"`。以下示例仅用于已确诊且已配置 V8 的情形，其中的五项手工菌值不参与 PFS 计算。

<details>
<summary>展开临床 JSON 示例与输入规则</summary>

```json
{
  "microbes": {
    "Fusobacterium": 0.18,
    "Porphyromonas": 0.14,
    "Prevotella": 0.10,
    "Streptococcus": 0.22,
    "Lactobacillus": 0.08
  },
  "clinical": {
    "age": 57,
    "sex": "Female",
    "stage": 3,
    "path_t": 3,
    "path_n": 1,
    "path_m": 0,
    "tumor_location": "Colon Sigmoideum",
    "tumor_morphology": "Adenocarcinoma",
    "bmi": 24.8,
    "smoking": 0,
    "family_history": 1
  },
  "metabolites": {
    "bile_acids": 0.74,
    "scfa": 0.35,
    "tryptophan_metabolism": 0.68
  },
  "metadata": {
    "diagnosis_status": "confirmed_crc",
    "current_medications": [],
    "drug_allergies": [],
    "recent_antibiotics": 0,
    "recent_probiotics": 0,
    "renal_impairment": 0,
    "hepatic_impairment": 0,
    "pregnancy": 0,
    "suspected_condition": "colorectal_cancer_followup"
  }
}
```

上述示例只适用于已确认结直肠癌的研究输入，不得为了获得分数虚填确诊状态。输入校验会直接提示非法值：

- 菌群信息不改变 V8 PFS。合成研究指数默认关闭；只有显式设置 `GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX=1` 并满足输入和任务条件时才允许研究用途输出
- 入口 02 的基础表单只强制要求 `age` 和 `sex`；`age` 必须位于 `[18, 75]`
- AJCC 分期、病理 T/N/M、肿瘤部位和形态学均可留空，适用于没有癌症诊断或病理资料的人群
- 只有明确提供 `metadata.diagnosis_status=confirmed_crc`、肿瘤病理字段完整且通过模型适用范围检查时才提供可用 V8 PFS；未填诊断状态按 `unknown` 处理，不能凭完整病理自动假定确诊
- V8 训练年龄范围为 25–88 岁；标准 Web/API 接收 18–75 岁，因此仅就年龄而言可提供预测的交集为 25–75 岁。18–24 岁会明确返回预测不可用；其他输入条件仍需同时满足
- `icr_score` 只接受肿瘤 RNA 实测值；病理资料完整时，提供该值会自动使用 ICR 扩展模型
- `bmi` 必须位于 `[5, 100]`
- `smoking` 与 `family_history` 只能为 `0` 或 `1`
- 药学背景的状态字段只能为 `0` 或 `1`，用药和过敏史必须为字符串列表
- 未知药学背景应省略；明确无用药或无过敏时提交空列表
- `NaN`、`Infinity`、负丰度和非数字字符串会被拒绝

</details>

### 02 模型与结果

1. **基础输入契约**：年龄与性别必填，年龄限制为 18–75 岁；其余资料按实际情况选填。
2. **PFS 可计算性判断**：要求 `metadata.diagnosis_status=confirmed_crc`，且 AJCC 分期、病理 T/N/M、肿瘤部位、形态学完整并通过适用范围检查；否则明确返回 PFS 不可用。
3. **合成研究指数开关**：默认关闭。仅显式设置 `GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX=1` 且满足任务和完整五菌条件时，保留的时间拓扑路径才可输出研究参考分位；缺失菌不按 0 处理。
4. **模型选择**：病理完整时默认使用临床核心模型；只有提供肿瘤 RNA 实测 `icr_score` 时才切换到 ICR 扩展模型。
5. **五成员 Cox 推理**：每个成员在完整 AC-ICAM PFS 队列上拟合，正则化强度由对应种子的交叉验证选择。
6. **OOF 风险校准**：将部署风险映射到严格五种子 OOF 参考分布，形成队列相对风险百分位。
7. **PFS 概率**：使用每个成员的 Breslow 基线累积风险估计 36/60 月 PFS 概率。
8. **药学辅助**：菌群与用药背景进入独立药学模块，不改变 V8 PFS 风险分数；没有病理资料时该模块仍可运行。

源码版从 `config/releases/ac_icam_real_outcome_pfs_v8.json` 读取指定版本的 V8 参数。公开桌面版使用程序旁的 `Models` 目录。运行时验证工件摘要，自行重训的文件不能直接替代当前版本。

V8 PFS 模型用于已经确诊的 AJCC I-IV 期结直肠癌患者，不是一般人群筛查模型。36/60 月概率是队列模型估计，不是个体预后保证。显式开启合成研究功能后，符合条件时返回的可用 `general_risk_result` 来自 synthetic/noisy augmented `topology_v6` 研究参考队列，只表示相对位置，不是患癌概率、筛查结果或诊断。

入口 02 中可用的 V8 `risk_score` 与 `risk_percentile` 是相对于 AC-ICAM 五种子 OOF PFS 风险分布的百分位，不是一般人群发病概率。主要字段包括：

- `risk_score`, `risk_level`, `risk_percentile`, `raw_model_risk`
- `pfs_probability.36`, `pfs_probability.60`, `prediction_reliability`
- `prediction_available`, `not_available_reason`, `missing_oncology_fields`
- `backend`, `model_release`, `model_variant`, `ensemble_size`
- 输入范围提示、模型适用人群、建议与结构化报告
- `pharmacy_assessment`：质量状态、用药背景、建议摘要、证据和禁止操作

历史响应格式示例见 [docs/api/API_RESPONSE_EXAMPLE.md](docs/api/API_RESPONSE_EXAMPLE.md)。

### 02 预后验证结果

此处的 AUC 是指定随访时点的时间依赖 AUC，不能与入口 01 的病例对照 AUC 比高低。V8 使用种子 `7, 21, 42, 123, 2026` 的重复外层五折评估。预处理、特征变换和正则化选择都在训练折内完成。

| V8 model | PFS C-index | Bootstrap 95% CI | AUC 36 | AUC 60 |
|---|---:|---:|---:|---:|
| Clinical core | **0.7756** | 0.7214-0.8251 | 0.8185 | 0.8013 |
| Clinical + measured ICR | **0.7845** | 0.7328-0.8323 | **0.8294** | **0.8133** |
| Clinical + microbiome safe blend | 0.7740 | 0.7197-0.8237 | 0.8177 | 0.7984 |

微生物融合并未提高 V8 的 PFS C-index，因此入口 02 默认采用临床核心模型。ICR 扩展成绩只适用于提供肿瘤 RNA 实测 ICR 的输入。

### 02 药学安全核对

药学库共收录 208 个可检索条目，其中 128 个有本地标签摘录，80 个为 DailyMed 产品索引。索引不是离线说明书。标签版本和来源差异见[证据库说明](data/pharmacy_knowledge/README.md)。

网页和 `clinical_workflow.py` 共用 `src/pharmacy_engine.py`，主要功能包括：

- `standard / limited / withheld` 三级质量门控；
- 缺失菌不按零处理，完整五菌面板才允许菌群阈值复核；
- 当前用药、药物过敏、近期抗生素/益生菌、肝肾功能和妊娠背景校验；
- 当前 v2 本地标签快照覆盖 128 个药物（首批 46 个，新增 82 个），提供 RxNorm 标准化与产品特异性 openFDA / DailyMed 标签证据；
- 在 v2 基础上增加 39 条具名配对规则，合计 82 条，启用 81 条；并非全量相互作用筛查；
- 精确成分过敏命中，以及 AGA 特定适应证下的菌株级益生菌候选；
- 面向网页首屏的通俗行动摘要，并把建议分成“现在先做什么”和“后续核对”；
- 每条建议明确列出下一步准备材料、联系对象和不能自行执行的用药动作；
- 每条卡片的触发值、阈值、理由、证据等级和来源链接；
- 知识库版本、复核日期和 SHA-256 摘要；
- 明确禁止根据输出自动启停药、换药或调剂量；菌株候选也必须由临床人员核对适应证、产品、剂量和疗程。

`interaction_screening_performed` 只表示是否完成最小高危子集的成对筛查；`comprehensive_interaction_screening_performed` 仍为 `false`。说明书中的用法用量可以作为证据展示，但 `patient_specific_dose_selected` 与 `treatment_duration_selected` 固定为 `false`。完整字段契约和边界见 [docs/clinical/PHARMACY_ASSISTANCE.md](docs/clinical/PHARMACY_ASSISTANCE.md)。

网页默认只展示通俗行动和原因；规则编号、证据等级、RxCUI、SPL SET ID、模型指标与完整 JSON 收入折叠的研究/审计详情，不占据主要阅读区域。

药学背景可以省略，但只有七项均明确提供且模型可靠性通过时，状态才可能为 `standard`；缺失信息会降级为 `limited`，旧后端等无法提供可验证可靠性状态的场景会暂缓菌群阈值卡片。

## npm Client Package | npm 客户端包

The typed API client is published through GitHub Packages as
`@waynegao05/gut-oral-axis-client`.

```ini
@waynegao05:registry=https://npm.pkg.github.com
```

```bash
npm install @waynegao05/gut-oral-axis-client
```

GitHub Packages requires an authenticated token with `read:packages` for
installation. Package source and usage examples are in
[`packages/client`](packages/client).

## 其他研究与历史版本

### 历史口腔腺瘤研究接口

以下 381 菌属研究与入口 01 的结直肠癌图模型是两个不同的实验，不能互换数据或成绩。

独立的 `oral_adenoma_internal_v3` 接口默认关闭，需 `GOA_ENABLE_INTERNAL_ORAL_ADENOMA=1` 才启用。当前 API、命令行及网页仅支持与训练来源一致的**双侧颊黏膜拭子**，且需完整 381 菌属百分比。`oral`、`oral_swab` 仅保留为该采样方式的兼容名称，不能用于唾液或其他取样部位。

冻结历史工件和来源 bundle 中的旧 `allowed_sample_types` 包含唾液，仅供溯源，不再决定现行许可；以 API schema 的 `accepted_sample_types` / `validated_specimen` 为准。后续导出器也使用收紧后的范围，并单列历史来源声明。唾液尚未验证，会在模型计算前被拒绝。

92 人内部 OOF 的 AUC 为 0.9219，假阳性率 3/58（5.17%），总体腺瘤灵敏度 22/34（64.71%）。这些结果来自内部研究，**不是 ≤5 mm 微小腺瘤灵敏度**；目前缺少逐例尺寸标签。编辑、导入或重跑会使上一次网页结果失效，卡片同时展示内部指标的置信区间。

### Archived temporal-topology evidence | 旧后端比较

旧 `temporal_topology_aft_cross_split_consensus_v1` 的两 split 平均 held-out C-index 为 `0.757056`。
它使用 synthetic/noisy augmented `topology_v6`，与 V8 的真实 AC-ICAM PFS 队列不是同一数据和终点协议，不能直接解释为同一测试集上的替换增益。

### Superseded exploratory result | 已被复跑否定的旧探索成绩

早期旧协议曾出现 `0.8967`，暴露复跑后降至约 `0.6905`，未通过当前固定划分、无 test 选权和跨 split 共识标准。该值仅保留作问题追溯，不能称为已证实的方法潜力或性能上限。因此：

- `0.8967` 只能标注为未通过正式复跑的旧协议探索值；
- 不能把它写作当前正式测试成绩；
- 当前 V8 可复现的正式 PFS 主结果是临床核心 `0.7756`，实测 ICR 扩展 `0.7845`。

### Archived topology reconstruction boundary | 旧拓扑推断边界

网页拓扑 Ridge 在各自 held-out 数据上的重建表现：

| Split | Function MAE | Function R2 | Edge MAE | Edge R2 |
|---:|---:|---:|---:|---:|
| 42 | 0.127786 | 0.339600 | 0.154402 | 0.312421 |
| 43 | 0.128280 | 0.337292 | 0.152709 | 0.325750 |

这些指标衡量“由网页字段重建研究表拓扑”的能力，不代表真实生物学边权测量精度。

## Research Workflow | 历史研究流程

以下是此前公开的研究工具，非 0.5.0 安装步骤，也不是重建 Phase 15 冻结模型的训练配方。

基础 GNN + Cox 主干仍保留为 reference：

```powershell
python -m research.train_v2 --config config/research/research_config_v2.yaml --split-seed 42 --device cuda
python -m research.repeat_runs_v2 --config config/research/research_config_v2.yaml --seeds 7 21 42 123 2026 --split-seed 42 --device cuda
python -m research.graph_structure_tests_v2 --config config/research/research_config_v2.yaml --seeds 7 21 42 123 2026 --split-seed 42 --device cuda
```

时间拓扑 AFT 独立实验入口：

```powershell
python -m experiments.temporal_independent_v3.seed_sweep `
  --config config/research/research_config_v2.yaml `
  --mainline-predictions <split-specific-mainline-predictions.npz> `
  --split-seed 42 `
  --seeds 7 21 42 123 2026
```

历史共识汇总（本地路径）：

```text
outputs/current_mainline_v2/temporal_independent_v3/cross_split_consensus/cross_split_consensus_summary.json
```

详细实验说明见 `experiments/temporal_independent_v3/README.md`。

## Repository Structure | 仓库结构

```text
archive/                              旧后端、旧配置和历史文档
config/                               网页运行配置与发布指标
config/research/                      GNN 与生存分析研究配置
ctm_fusion_experiment/                历史 CTM 实验依赖，不是当前网页主线
docs/                                 API、架构、桌面端、研究与发布文档
experiments/ac_icam_real_outcome_v8/  当前真实结局评估与部署工件生成
experiments/temporal_independent_v3/  历史时间拓扑 AFT 实验与共识工具
research/                             GNN、Cox、基线与正式研究流水线
data/pharmacy_rules_v3.json           当前版本化药学规则与证据登记表
data/pharmacy_knowledge/              RxNorm/FDA 标签、有限 DDI 与益生菌指南数据
research/build_drug_knowledge_v1.py   官方药品数据重建工具
src/oral_axis_phase15_bridge.py       入口 01 研究包、合成示例与结果汇总
src/oral_axis_tables.py               入口 01 测序面板解析与字段校验
src/ac_icam_v8_bridge.py              入口 02 预后推理
src/pharmacy_engine.py                入口 02 独立用药核对
ai_engine/                            本地服务与 API
desktop/                              Windows 宿主与安装包配置
frontend/                             双入口 WebUI 与桌面共用交互
static/                               前端静态资源
templates/                            Flask 页面
tests/                                单元与接口测试
enhanced_app.py                       当前网页入口
cli_analysis.py                       命令行分析入口
clinical_workflow.py                  临床工作流入口
docs/desktop/PHASE16_DUAL_ENTRY.md    双入口部署与输入说明
```

`outputs/` 保存本地模型和实验结果，但不提交到 GitHub。归档分类和兼容状态见 `archive/README.md`。

## Reproducibility Rules | 可复现性约束

- 两项研究使用固定种子 `7, 21, 42, 123, 2026`，同一受试者不跨同一次划分的训练折和测试折。
- 入口 01 按来源和分期检查病例对照排序、灵敏度及假阳性率；单口腔和实测配对结果分别报告。
- 入口 02 将外层评估与内层正则化选择分开，报告 C-index 及 36/60 月时间依赖 AUC，部署风险百分位使用五种子折外预测作为参考。
- 公开源码可核对接口及展示逻辑，不包含完整训练资料与冻结权重。合成示例只能验证程序流程，不用于估计模型表现。
- 真实人群结果与人工生成时间的 V7、旧 topology_v6 方法学实验分开陈述。

## Scope and Limitations | 适用边界

- **01**：票数是模型对横断面样本的研究判定，不能用于确诊、排除癌症或推算未来发病概率。疾病挑战样本不混入普通对照分母。
- **02**：PFS 是确诊后研究终点，不能用于人群筛查。用药核对不涵盖所有相互作用、剂量或禁忌证，不用于自行启停药、换药或调整剂量。
- 受试者留折验证不等于在新医院、新样本类型或独立临床队列中验证。

## License | 许可证

本仓库公开的软件代码按 [MIT License](LICENSE) 提供。第三方数据与组件遵循各自的来源条款。本次发布不分发模型权重，也不提供模型下载服务。

## Funding Support | 基金支持

本研究受沈阳药科大学本科生拔尖创新人才培养计划支持，项目编号 XH2025-06。

## Clinical Disclaimer | 临床声明

本仓库仅用于研究与演示，不是经过临床验证的决策系统。任何医学结论都需要真实队列、外部验证和临床审核。
