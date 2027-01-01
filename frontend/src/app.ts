/**
 * 主分析面板的编排层：事件绑定、导入/分析流程、启动引导。
 *
 * 这里保留了原 legacy-app.js 的注册时机：模块求值时就注册 DOMContentLoaded，
 * 因此仍然早于 main.ts 内的初始化逻辑执行。
 */

import { postJson, requestBridgeJson } from "./api";
import { isDesktopHost, saveStructuredReport } from "./desktop-host";
import { errorMessage, prettyJson, requiredButton, requiredElement, requiredInput, requiredTextArea, setText } from "./dom";
import { CANONICAL_EXAMPLE, RAW_CLINICAL_EXAMPLE } from "./examples";
import { createExtraMicrobeRow, populateForm } from "./form/fill";
import { initializeFormNavigation, revealFirstInvalidFormField } from "./form/navigation";
import { buildCanonicalPayloadFromForm } from "./form/read";
import { renderResult } from "./render/result";
import { captureReport, discardReport, initializeReportSession } from "./render/report-session";
import { resetOralPanel } from "./oral-adenoma";
import { resetPairedGnn } from "./paired-gnn";
import { renderStandardizedPreview, setImportStatus } from "./render/status";
import type { ApiEnvelope, MainAnalysisResponse, StandardizeResponse } from "./types";

let revision = 0;
let unimportedJson = false;
let pharmacyOnly = false;

async function showModelAvailability(): Promise<void> {
  if (isDesktopHost()) {
    setText("axis-location", "程序目录下的 Models/deploy_bundle");
    setText("pfs-location", "程序目录下的 Models");
    try {
      const info = await requestBridgeJson<ApiEnvelope & { pfs_available?: boolean }>("app.getVersion");
      pharmacyOnly = info.pfs_available === false;
    } catch {
      // Older hosts can still serve the original analysis request.
      return;
    }
  } else {
    pharmacyOnly = document.body.dataset["noV8"] === "true";
  }
  if (pharmacyOnly) {
    requiredElement("pfs-unavailable").hidden = false;
    setText("pfs-engine", "PHARMACY · V8 未加载");
    setText("analyze-form", "仅核对用药");
  }
}

function invalidate(): number {
  discardReport();
  setText("standardized-preview", "");
  requiredButton("analyze-form").disabled = false;
  return ++revision;
}

function newRecord(): void {
  invalidate();
  unimportedJson = false;
  requiredTextArea("json-payload").value = "";
  requiredInput("json-file-input").value = "";
  populateForm({});
  resetOralPanel();
  resetPairedGnn();
  setImportStatus("请填写本次记录，或导入 JSON。");
}

function loadJsonIntoTextarea(payload: unknown): void {
  requiredTextArea("json-payload").value = prettyJson(payload);
}

async function standardizeFromTextarea(): Promise<void> {
  const current = invalidate();
  unimportedJson = true;
  const textarea = requiredTextArea("json-payload");
  let payload: unknown;
  try {
    payload = JSON.parse(textarea.value);
  } catch (error: unknown) {
    setImportStatus(`JSON 解析失败：${errorMessage(error)}`, "error");
    return;
  }

  try {
    const data = await postJson<StandardizeResponse>("standardize", payload);
    if (current !== revision) return;
    populateForm(data.standardized_payload);
    resetOralPanel();
    resetPairedGnn();
    unimportedJson = false;
    renderStandardizedPreview(data.standardized_payload, data.source_format);
    setImportStatus("JSON 已成功标准化并回填到表单。", "success");
  } catch (error: unknown) {
    if (current !== revision) return;
    setImportStatus(errorMessage(error), "error");
  }
}

export async function importMainFile(read: () => Promise<string>): Promise<void> {
  const current = invalidate();
  setImportStatus("正在读取文件…");
  try {
    const text = await read();
    if (current !== revision) return;
    requiredTextArea("json-payload").value = text;
    await standardizeFromTextarea();
  } catch (error: unknown) {
    if (current === revision) setImportStatus(`文件读取未完成：${errorMessage(error)}`, "error");
  }
}

async function analyzeFromForm(): Promise<void> {
  const current = invalidate();
  if (unimportedJson) {
    setImportStatus("JSON 尚未成功导入。请先导入并回填表单，或清空 JSON 后使用当前表单。", "error");
    return;
  }
  const button = requiredButton("analyze-form");
  button.disabled = true;
  try {
    const payload = buildCanonicalPayloadFromForm();
    if (pharmacyOnly) payload.metadata = { ...payload.metadata, task: "pharmacy" };
    renderStandardizedPreview(payload, "form_manual");
    setImportStatus("正在分析本次记录…");
    const data = await postJson<MainAnalysisResponse>("analyze", payload);
    if (current !== revision) return;
    if (!data.report?.analysis_id || !data.report.input_snapshot) {
      throw new Error("分析结果缺少记录编号或输入快照，请检查引擎版本。");
    }

    let warning = "";
    if (isDesktopHost()) {
      try {
        const stored = await saveStructuredReport(
          data.report,
          `gut-oral-axis-report-${data.report.analysis_id}.json`,
        );
        data.saved_to = stored.display_location;
      } catch (saveError: unknown) {
        warning = `分析完成，但本地报告保存失败：${errorMessage(saveError)}`;
      }
    }

    if (current !== revision) return;
    renderResult(data);
    captureReport(data.report);
    setImportStatus(warning || "分析完成，结果区已更新。", warning ? "error" : "success");
  } catch (error: unknown) {
    if (current !== revision) return;
    discardReport(true);
    revealFirstInvalidFormField();
    setImportStatus(errorMessage(error), "error");
  } finally {
    if (current === revision) button.disabled = false;
  }
}

function bindEvents(): void {
  const workspace = requiredElement("analysis-form-workspace");
  const changed = () => {
    invalidate();
    setImportStatus("表单已修改，请重新运行分析。");
  };
  workspace.addEventListener("input", changed);
  workspace.addEventListener("change", changed);
  workspace.addEventListener("click", (event) => {
    if (event.target instanceof Element && event.target.closest(".remove-row-button")) changed();
  }, true);
  requiredTextArea("json-payload").addEventListener("input", () => {
    invalidate();
    unimportedJson = requiredTextArea("json-payload").value.trim() !== "";
    setImportStatus(unimportedJson ? "请点击“导入并回填表单”使用新 JSON。" : "JSON 已清空。");
  });
  requiredButton("new-record").addEventListener("click", newRecord);
  const loadExample = () => {
    newRecord();
    loadJsonIntoTextarea(CANONICAL_EXAMPLE);
    populateForm(CANONICAL_EXAMPLE);
    renderStandardizedPreview(CANONICAL_EXAMPLE, "canonical_example");
    setImportStatus("已载入标准示例。录入实际数据请先新建记录。", "success");
  };
  requiredButton("load-canonical-example").addEventListener("click", loadExample);
  requiredButton("reset-form").addEventListener("click", loadExample);

  requiredButton("load-raw-example").addEventListener("click", () => {
    newRecord();
    unimportedJson = true;
    loadJsonIntoTextarea(RAW_CLINICAL_EXAMPLE);
    requiredTextArea("json-payload").closest("details")?.setAttribute("open", "");
    setImportStatus("已载入原始临床示例，点击“导入并回填表单”完成标准化。");
  });

  requiredButton("clear-json").addEventListener("click", () => {
    invalidate();
    unimportedJson = false;
    requiredTextArea("json-payload").value = "";
    setText("standardized-preview", "");
    setImportStatus("JSON 已清空。");
  });

  requiredButton("standardize-json").addEventListener("click", () => {
    void standardizeFromTextarea();
  });

  requiredButton("analyze-form").addEventListener("click", () => {
    void analyzeFromForm();
  });

  requiredButton("add-microbe-row").addEventListener("click", () => {
    changed();
    createExtraMicrobeRow();
  });

  requiredInput("json-file-input").addEventListener("change", (event: Event) => {
    const target = event.target;
    if (!(target instanceof HTMLInputElement)) {
      return;
    }
    const file = target.files?.[0];
    if (!file) {
      return;
    }

    target.value = "";
    void importMainFile(() => file.text());
  });
}

window.addEventListener("DOMContentLoaded", () => {
  initializeFormNavigation();
  initializeReportSession();
  bindEvents();
  newRecord();
  void showModelAvailability();
  setText("result-json", prettyJson({ message: "等待分析。" }));
});
