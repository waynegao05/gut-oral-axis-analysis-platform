import { getJson, postJson } from "./api";
import { isDesktopHost, openJsonFile } from "./desktop-host";
import { errorMessage, requiredButton, requiredElement, requiredInput, requiredTextArea, setText } from "./dom";
import { downloadResearchJson } from "./research-json";
import type { ApiEnvelope } from "./types";

interface PairedResult {
  model_release: string;
  research_only: true;
  paired_score: number;
  base_score: number;
  gnn_delta: number;
  active_graphs: number;
  members: Array<{ seed: number; epoch: number; latent_edge_weights: number[][] }>;
  validation: { people: number; auc: number; base_auc: number; delta_auc_ci95: [number, number] };
  claim_boundary: string;
}

let revision = 0;
let result: PairedResult | undefined;

function status(message: string, variant = ""): void {
  const node = requiredElement("paired-gnn-status");
  node.className = variant ? "status-box status-" + variant : "status-box";
  node.textContent = message;
}

function invalidate(message: string): number {
  result = undefined;
  requiredElement("paired-gnn-result").hidden = true;
  requiredButton("run-paired-gnn").disabled = false;
  for (const field of ["score", "delta", "base", "evidence", "boundary"]) setText("paired-gnn-" + field, "");
  status(message);
  return ++revision;
}

export function resetPairedGnn(): void {
  if (!document.getElementById("paired-gnn-panel")) return;
  requiredTextArea("paired-gnn-json").value = "";
  requiredInput("paired-gnn-file").value = "";
  invalidate("请载入本次记录对应的两份配对样本。");
}

function parse(text: string): object {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error("无法读取配对 JSON。请检查文件是否完整、标点是否正确。");
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("请按配对模板填写。");
  return data;
}

async function importSample(read: () => Promise<string>): Promise<void> {
  const current = invalidate("正在读取配对样本…");
  const input = requiredTextArea("paired-gnn-json");
  input.value = "";
  try {
    const text = await read();
    if (current !== revision) return;
    parse(text);
    input.value = text;
    status("配对数据已载入，请核对样本编号、类型和单位后运行。", "success");
  } catch (error) {
    if (current === revision) status(errorMessage(error), "error");
  }
}

function render(data: PairedResult): void {
  const v = data.validation;
  const [lo, hi] = v.delta_auc_ci95;
  setText("paired-gnn-score", data.paired_score.toFixed(5));
  setText("paired-gnn-delta", (data.gnn_delta > 0 ? "+" : "") + data.gnn_delta.toFixed(5));
  setText("paired-gnn-base", `基线 ${data.base_score.toFixed(5)}；${data.active_graphs}/${data.members.length} 个模型启用了图校正。`);
  setText("paired-gnn-evidence", `内部验证（${v.people} 人）：AUC 从基线 ${v.base_auc.toFixed(4)} 变为 ${v.auc.toFixed(4)}，`
    + `差值的 95% 区间为 ${lo.toFixed(4)} 至 ${hi.toFixed(4)}。导出的图权重表示模型内部连接，不是菌种间的因果关系。`);
  setText("paired-gnn-boundary", data.claim_boundary);
  requiredElement("paired-gnn-result").hidden = false;
  result = data;
}

async function analyze(): Promise<void> {
  const current = invalidate("正在核对配对样本并运行 GNN…");
  const button = requiredButton("run-paired-gnn");
  button.disabled = true;
  try {
    const sample = parse(requiredTextArea("paired-gnn-json").value);
    const response = await postJson<ApiEnvelope & { paired_gnn_result: PairedResult }>("pairedGnn.analyze", sample);
    if (current !== revision) return;
    render(response.paired_gnn_result);
    status("配对研究分析已完成。", "success");
  } catch (error) {
    if (current === revision) status(errorMessage(error), "error");
  } finally {
    if (current === revision) button.disabled = false;
  }
}

async function download(template: boolean): Promise<void> {
  const current = revision;
  try {
    if (template) {
      const data = await getJson<ApiEnvelope & { template: object }>("pairedGnn.schema");
      if (current === revision) await downloadResearchJson("paired_gnn_template.json", data.template);
    } else if (result) {
      await downloadResearchJson("paired_gnn_result.json", result);
    }
  } catch (error) {
    if (current === revision) status(errorMessage(error), "error");
  }
}

export function initializePairedGnn(): void {
  if (!document.getElementById("paired-gnn-panel")) return;
  requiredTextArea("paired-gnn-json").addEventListener("input", () => invalidate("配对样本已变更，请重新运行。"));
  requiredButton("download-paired-template").addEventListener("click", () => void download(true));
  requiredButton("download-paired-result").addEventListener("click", () => void download(false));
  requiredButton("run-paired-gnn").addEventListener("click", () => void analyze());
  requiredButton("clear-paired-gnn").addEventListener("click", resetPairedGnn);
  const file = requiredInput("paired-gnn-file");
  if (isDesktopHost()) {
    file.addEventListener("click", (event) => {
      event.preventDefault();
      void importSample(async () => (await openJsonFile()).content);
    });
  } else {
    file.addEventListener("change", () => {
      const selected = file.files?.[0];
      if (!selected) return;
      file.value = "";
      void importSample(() => selected.text());
    });
  }
}
