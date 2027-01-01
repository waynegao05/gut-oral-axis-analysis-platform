import { requiredButton, requiredElement, setText } from "../dom";
import type { AnalysisReport } from "../types";
import { isDesktopHost } from "../desktop-host";

let blankPanel: HTMLElement;
let printable: HTMLElement | null = null;
let printing = false;

function enableActions(enabled: boolean): void {
  requiredButton("desktop-export-pdf").disabled = !enabled;
  requiredButton("desktop-print").disabled = !enabled;
}

export function initializeReportSession(): void {
  const panel = document.querySelector<HTMLElement>(".panel-result");
  if (!panel) throw new Error("页面缺少结果区域。");
  requiredElement("desktop-report-actions").hidden = !isDesktopHost();
  enableActions(false);
  blankPanel = panel.cloneNode(true) as HTMLElement;
}

export function discardReport(force = false): void {
  if (!printable && !force) return;
  printable?.remove();
  printable = null;
  // Use the pristine markup so that ALL result fields, including expanded details,
  // go away together. The host actions are delegated on the parent document.
  document.querySelector(".panel-result")?.replaceWith(blankPanel.cloneNode(true));
  setText("result-json", "");
}

export function captureReport(report: AnalysisReport): void {
  const panel = document.querySelector<HTMLElement>(".panel-result");
  if (!panel || !report.analysis_id || !report.input_snapshot) {
    throw new Error("缺少分析快照，不能生成报告。请检查分析引擎版本。");
  }
  const snapshot = panel.cloneNode(true) as HTMLElement;
  snapshot.className = "analysis-print";
  snapshot.querySelector(".technical-record-panel")?.remove();
  snapshot.querySelectorAll("[id]").forEach((el) => el.removeAttribute("id"));
  const header = document.createElement("p");
  const { clinical, metadata } = report.input_snapshot;
  const sample = metadata?.["sample_id"];
  const sex = clinical?.["sex"];
  header.textContent = [
    `分析编号：${report.analysis_id}`,
    new Date(report.analyzed_at).toLocaleString("zh-CN"),
    sample && sample !== "unknown" ? `样本：${sample}` : "",
    `年龄：${clinical?.["age"] ?? "未提供"}`,
    `性别：${sex === "Female" ? "女" : sex === "Male" ? "男" : sex ?? "未提供"}`,
  ].filter(Boolean).join(" · ");
  snapshot.prepend(header);
  snapshot.querySelectorAll("details").forEach((item) => { item.open = false; });
  document.body.append(snapshot);
  printable = snapshot;
  enableActions(!printing);
}

export async function printReport(operation: () => Promise<unknown>): Promise<void> {
  if (!printable || printing) return;
  printing = true;
  enableActions(false);
  const shell = document.querySelector<HTMLElement>(".page-shell");
  if (shell) shell.inert = true;
  try {
    await operation();
  } finally {
    printing = false;
    if (shell) shell.inert = false;
    enableActions(printable !== null);
  }
}
