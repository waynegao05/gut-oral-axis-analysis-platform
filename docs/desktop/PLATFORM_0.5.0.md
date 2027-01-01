# Platform 0.5.0 | Windows 使用说明与模型卡

**下载后不需要安装 Python、Node.js 或 .NET。公开版能直接核对用药，不附带预测模型。**
没有模型时显示“未就绪”或“仅核对用药”是预期行为，不表示风险低，也不表示安装失败。

## 下载与启动

在 [Platform 0.5.0 下载页](https://github.com/waynegao05/gut-oral-axis-analysis-platform/releases/tag/platform-0.5.0) 选择一种：

| 文件 | 如何打开 |
| --- | --- |
| `GutOralAxis-Desktop-Setup-0.5.0-win-x64.exe` | 安装后从开始菜单打开 **Gut-Oral Axis Desktop**。 |
| `CTM-Desktop-0.5.0-win-x64-*.zip` | 解压到独立目录，双击 **GutOralAxis.Desktop.exe**。不要只复制 EXE，也不要从压缩包内直接运行。 |

系统为 Windows 10 x64（内部版本 19041 或以上）或 Windows 11 x64。需要 Microsoft Edge WebView2 Runtime。安装版在运行时缺失时联网获取；便携版请先检查 [WebView2 官方下载页](https://developer.microsoft.com/microsoft-edge/webview2/)。
GitHub 自动提供的 Source code 是源码，不是桌面便携包。

本版未做代码签名。请从上述项目页下载并对照同页的 `SHA256SUMS-0.5.0.txt`。核对文件可在 PowerShell 中运行 `Get-FileHash -Algorithm SHA256 文件名`。校验不一致时不要运行；单位管理的电脑请遵循本单位软件安装政策。

## 第一次体验：不需要权重

1. 打开 **02 确诊预后与用药核对 (V8)**，点 **标准示例**，表单会自动填好。也可以选择 **原始临床示例**，再点 **导入并回填表单**。
2. 在 **用药背景** 查看当前用药、过敏史等字段。未知与明确没有是两种不同状态。
3. 点 **仅核对用药**，查看核对清单、说明书来源和需要确认的信息。预后栏显示 `--`，不会生成代替分数。
4. 切换样本前点 **清空并新建记录**。临床分析报告与数据库默认保存在本机 `%LOCALAPPDATA%\GutOralAxis\Desktop\`。口腔研究结果单独导出，不会自动写入临床报告。

## 本地模型：仅适用于已有授权文件的用户

程序不下载模型。本版不提供权重下载或在线申请入口。关闭应用，在 **GutOralAxis.Desktop.exe 同级**创建 `Models`，按已有文件选择配置一项或两项，完成后重启：

```text
GutOralAxis.Desktop.exe
Models/
  ac_icam_real_outcome_pfs_v8.json
  deploy_bundle/
    SHA256SUMS
    axes.json
    ...原包中的全部程序、参数与模型文件
```

请使用来源可信、版本匹配的完整原包，不要把它放进 WebUI、Runtime 或 Git 仓库。若未就绪，先检查文件是否多嵌套了一层目录、下载是否完整、版本是否匹配。请勿修改校验值来强行加载。旧版内置参数不会被公开版自动沿用。

## 两个研究任务的区别

| | 01 口腔—肠道轴研究 | 02 已确诊后预后研究 |
| --- | --- | --- |
| 模型 | Phase 15 冻结的 25 折图模型 | AC-ICAM V8，5 个 Cox 模型 |
| 研究问题 | 当前测序特征在横断面队列中的相对排序 | 已确诊结直肠癌人群的无进展生存（PFS） |
| 所需输入 | 完整 STAT 口腔面板或带掩码的原生拭子 OTU 表；Y 面板可追加同人粪便 | 明确确诊状态、年龄、性别及完整病理资料；肿瘤 RNA 实测 ICR 可选 |
| 如何读结果 | 主模型 O 的票数与标准化切点距离；有同人粪便时可比较 M 与关闭跨侧消息的 Moff | 队列参考风险分位与 36、60 月 PFS 估计；不使用口腔结果改变分数 |

模型齐备时，可在入口 01 点击 **PAIR-Y** 试用合成配对数据，或在入口 02 载入标准示例后点 **运行分析**。入口 02 的五项手工菌值不能替代入口 01 的完整测序表。接口字段和文件示例见[双入口说明](https://github.com/waynegao05/gut-oral-axis-analysis-platform/blob/platform-0.5.0/docs/desktop/PHASE16_DUAL_ENTRY.md)。

**解释范围**：13/25 票表示多数成员越过各自的研究切点，不是 52% 的患癌概率。该模型不能据此判断是否患癌，多部位同管混合拭子仍需独立验证。PFS 不用于未确诊人群筛查。药学模块仅核对已收录的条目，未命中不代表用药安全；请勿据此自行启停药、换药或调整剂量。只使用获准的去标识数据，不要将真实记录、报告或模型上传到公开问题区。

## 本次公开了什么

提供平台源代码、Windows 客户端、输入校验、推理接口、药学规则与证据索引、示例入口及配套测试文档。未随本版发布训练权重、完整推理包、个人级数据、新增独立训练实验和内部审阅材料。公开代码的许可见 [LICENSE](https://github.com/waynegao05/gut-oral-axis-analysis-platform/blob/platform-0.5.0/LICENSE)，第三方资源遵循各自条款。
