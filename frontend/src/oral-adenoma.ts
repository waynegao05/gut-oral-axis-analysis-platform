import { getJson, postJson } from "./api";
import { downloadResearchJson } from "./research-json";
import { errorMessage, formatPercent, requiredElement, setText } from "./dom";
import type {
  NumericMap,
  OralAdenomaAnalysisResponse,
  OralAdenomaRequest,
  OralAdenomaResult,
  OralAdenomaSchemaResponse,
} from "./types";


let schemaPromise: Promise<OralAdenomaSchemaResponse> | undefined;
// Changes, imports and requests share a revision so late work cannot restore old results.
let inputRevision = 0;

function getSchema(): Promise<OralAdenomaSchemaResponse> {
  schemaPromise ??= getJson<OralAdenomaSchemaResponse>(
    "oralAdenoma.schema",
  ).catch((error: unknown) => {
    schemaPromise = undefined;
    throw error;
  });
  return schemaPromise;
}

function setStatus(message: string, variant = ""): void {
  const node = requiredElement<HTMLDivElement>("oral-adenoma-status");
  node.textContent = message;
  node.className = "status-box";
  if (variant) {
    node.classList.add(`status-${variant}`);
  }
}

function invalidateResult(message = "输入已变更，原结果已失效；请重新运行分析。"): number {
  inputRevision += 1;
  const card = requiredElement<HTMLElement>("oral-adenoma-result");
  card.hidden = true;
  card.classList.remove("screen-positive", "screen-negative");
  for (const id of [
    "oral-adenoma-decision", "oral-adenoma-probability", "oral-adenoma-threshold",
    "oral-adenoma-sensitivity", "oral-adenoma-fpr", "oral-adenoma-auc", "oral-adenoma-boundary",
  ]) setText(id, "--");
  setText("oral-adenoma-robustness", "");
  requiredElement<HTMLButtonElement>("run-oral-adenoma").disabled = false;
  setStatus(message);
  return inputRevision;
}

export function resetOralPanel(): void {
  if (!document.getElementById("oral-adenoma-panel")) return;
  requiredElement<HTMLTextAreaElement>("oral-adenoma-json").value = "";
  requiredElement<HTMLInputElement>("oral-adenoma-file").value = "";
  invalidateResult("请载入本次记录对应的口腔菌群数据。");
}

function intervalText(interval: [number, number] | undefined, percent: boolean): string {
  if (!Array.isArray(interval) || interval.length !== 2
    || !interval.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
    || interval[0] > interval[1]) return "";
  const format = (value: number): string => percent ? formatPercent(value) : value.toFixed(4);
  return `；95% 区间 ${format(interval[0])}–${format(interval[1])}`;
}

function parseAbundanceJson(text: string): NumericMap {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error(`口腔菌群 JSON 解析失败：${errorMessage(error)}`);
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new Error("口腔菌群数据必须是“菌属名称: 百分比”的 JSON 对象。");
  }

  const output: NumericMap = {};
  for (const [name, rawValue] of Object.entries(parsed)) {
    if (typeof rawValue !== "number" || !Number.isFinite(rawValue)) {
      throw new Error(`${name} 必须是有限数字。`);
    }
    if (rawValue < 0 || rawValue > 100) {
      throw new Error(`${name} 必须是 0 到 100 之间的百分比。`);
    }
    output[name] = rawValue;
  }
  return output;
}

function renderResult(result: OralAdenomaResult): void {
  setText("oral-adenoma-decision", result.result_label);
  setText("oral-adenoma-probability", result.adenoma_probability.toFixed(4));
  setText(
    "oral-adenoma-threshold",
    result.operating_threshold.toFixed(4),
  );
  setText(
    "oral-adenoma-sensitivity",
    `${formatPercent(result.formal_internal_metrics.adenoma_sensitivity.value)} `
      + `(${result.formal_internal_metrics.adenoma_sensitivity.numerator}/`
      + `${result.formal_internal_metrics.adenoma_sensitivity.denominator})`
      + intervalText(result.formal_internal_metrics.adenoma_sensitivity.ci95_wilson, true),
  );
  setText(
    "oral-adenoma-fpr",
    `${formatPercent(result.formal_internal_metrics.false_positive_rate.value)} `
      + `(${result.formal_internal_metrics.false_positive_rate.numerator}/`
      + `${result.formal_internal_metrics.false_positive_rate.denominator})`
      + intervalText(result.formal_internal_metrics.false_positive_rate.ci95_wilson, true),
  );
  setText(
    "oral-adenoma-auc",
    result.formal_internal_metrics.roc_auc.value.toFixed(4)
      + intervalText(result.formal_internal_metrics.roc_auc.ci95_stratified_bootstrap, false),
  );
  const audit = result.source_robustness;
  if (audit) {
    const rows = audit.prefix_holdouts.map((r) =>
      r.held_out_prefix + " 组 " + r.roc_auc.toFixed(4) + "（" + r.adenoma_n + " 例腺瘤 / " + r.test_n + " 人）",
    );
    setText("oral-adenoma-robustness", "每次留出一组，单独计算 AUC：" + rows.join("；") + "。");
  }
  setText("oral-adenoma-boundary", audit?.scope ?? result.claim_boundary);

  const card = requiredElement<HTMLElement>("oral-adenoma-result");
  card.classList.remove("screen-positive", "screen-negative");
  card.classList.add(result.screen_positive ? "screen-positive" : "screen-negative");
  card.hidden = false;
}

async function downloadTemplate(schema: OralAdenomaSchemaResponse): Promise<void> {
  await downloadResearchJson(
    "oral_adenoma_381_genus_template.json",
    Object.fromEntries(schema.taxonomies.map((taxonomy) => [taxonomy, null])),
  );
}

function applyImportedText(text: string): void {
  parseAbundanceJson(text);
  requiredElement<HTMLTextAreaElement>("oral-adenoma-json").value = text;
  setStatus("口腔菌群 JSON 已载入，请确认样本类型后运行。", "success");
}

export function importOralAdenomaJsonText(text: string): void {
  invalidateResult();
  try {
    applyImportedText(text);
  } catch (error) {
    setStatus(errorMessage(error), "error");
    throw error;
  }
}

async function runAnalysis(): Promise<void> {
  const revision = invalidateResult();
  const inputText = requiredElement<HTMLTextAreaElement>("oral-adenoma-json").value;
  const sampleType = requiredElement<HTMLSelectElement>(
    "oral-adenoma-sample-type",
  ).value as OralAdenomaRequest["sample_type"];
  const button = requiredElement<HTMLButtonElement>("run-oral-adenoma");
  button.disabled = true;
  setStatus("正在校验完整口腔菌群并运行内部模型……");
  try {
    const schema = await getSchema();
    if (revision !== inputRevision) return;
    const abundances = parseAbundanceJson(inputText);
    if (!schema.accepted_sample_types.includes(sampleType)) {
      throw new Error("当前模型只支持经过验证的颊黏膜拭子输入，不能使用唾液或其他样本代替。");
    }
    if (Object.keys(abundances).length !== schema.feature_count) {
      throw new Error(
        `模型要求完整的 ${schema.feature_count} 个口腔菌属，`
          + `当前提供 ${Object.keys(abundances).length} 个。`,
      );
    }
    const payload: OralAdenomaRequest = {
      sample_type: sampleType,
      oral_abundances: abundances,
    };
    const response = await postJson<OralAdenomaAnalysisResponse>(
      "oralAdenoma.analyze",
      payload,
    );
    if (revision !== inputRevision) return;
    renderResult(response.oral_adenoma_result);
    setStatus("内部口腔腺瘤研究结果已生成。", "success");
  } catch (error) {
    if (revision === inputRevision) setStatus(errorMessage(error), "error");
  } finally {
    if (revision === inputRevision) button.disabled = false;
  }
}

export async function importOralFile(read: () => Promise<string>): Promise<void> {
  const revision = invalidateResult("正在读取新文件，原结果已失效……");
  try {
    const text = await read();
    if (revision !== inputRevision) return;
    applyImportedText(text);
  } catch (error) {
    if (revision === inputRevision) setStatus(errorMessage(error), "error");
  }
}

export function initializeOralAdenomaPanel(): void {
  if (!document.getElementById("oral-adenoma-panel")) {
    return;
  }

  requiredElement<HTMLTextAreaElement>("oral-adenoma-json").addEventListener(
    "input", () => { invalidateResult(); },
  );
  requiredElement<HTMLSelectElement>("oral-adenoma-sample-type").addEventListener(
    "change", () => { invalidateResult(); },
  );

  requiredElement<HTMLButtonElement>("download-oral-template").addEventListener(
    "click",
    () => {
      void getSchema()
        .then(downloadTemplate)
        .catch((error: unknown) => setStatus(errorMessage(error), "error"));
    },
  );
  requiredElement<HTMLInputElement>("oral-adenoma-file").addEventListener(
    "change",
    (event) => {
      const input = event.currentTarget as HTMLInputElement;
      const file = input.files?.[0];
      if (file) {
        input.value = "";
        void importOralFile(() => file.text());
      }
    },
  );
  requiredElement<HTMLButtonElement>("run-oral-adenoma").addEventListener(
    "click",
    () => void runAnalysis(),
  );

  const initialRevision = inputRevision;
  void getSchema()
    .then((schema) => {
      setText("oral-adenoma-feature-count", String(schema.feature_count));
      setText("oral-adenoma-release", schema.model_release);
      if (initialRevision === inputRevision) {
        setStatus(`模型已就绪。请上传完整的 ${schema.feature_count} 菌属百分比 JSON。`
          + (schema.sample_type_note ? ` ${schema.sample_type_note}` : ""), "success");
      }
    })
    .catch((error: unknown) => {
      if (initialRevision === inputRevision) setStatus(errorMessage(error), "error");
    });
}
