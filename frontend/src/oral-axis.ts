import { getJson, postJson } from "./api";
import { isDesktopHost, saveJsonFile } from "./desktop-host";
import { errorMessage, requiredButton, requiredElement, requiredInput, requiredSelect, setText } from "./dom";
import { getNextFormTabIndex } from "./form/navigation";
import { showOralAxisResult, type OralAxisResult } from "./render/oral-axis";
import { MAX_ORAL_AXIS_BYTES } from "./transport";
import type { ApiEnvelope } from "./types";

interface Schema extends ApiEnvelope {
  available: boolean;
  boundary: string;
}

interface Example {
  id: string;
  label: string;
  payload: Record<string, unknown>;
}

interface Examples extends ApiEnvelope {
  examples: Example[];
  feature_ids: Record<string, (number | string)[]>;
}

export function templateWithIds(payload: Example["payload"], ids: Examples["feature_ids"]): Example["payload"] {
  const named = { ...payload };
  for (const [field, values] of Object.entries(payload)) {
    if (!Array.isArray(values)) continue;
    const axis = field === "available" ? "native" : field.replace(/^stool_/, "");
    const names = ids[axis];
    if (!names || names.length !== values.length) throw new Error("模板与特征编号不匹配。");
    named[field] = Object.fromEntries(names.map((name, i) => [name, values[i]]));
  }
  return named;
}

async function saveJson(filename: string, data: unknown): Promise<void> {
  if (isDesktopHost()) {
    await saveJsonFile(filename, data);
    return;
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function installSwitch() {
  const tabs = [requiredButton("task-axis"), requiredButton("task-pfs")];
  let chosen = false;
  const change = (research: boolean) => {
    for (const [i, tab] of tabs.entries()) {
      const selected = (i === 0) === research;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    requiredElement("axis-workspace").hidden = !research;
    requiredElement("pfs-workspace").hidden = research;
    requiredElement("pfs-intro").hidden = research;
    requiredElement("pfs-engine").hidden = research;
    requiredElement("axis-engine").hidden = !research;
    document.body.classList.toggle("view-oral-axis", research);
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => {
      chosen = true;
      change(i === 0);
    });
    tab.addEventListener("keydown", (event) => {
      const next = getNextFormTabIndex(i, event.key, tabs.length);
      if (next === null) return;
      event.preventDefault();
      tabs[next]?.click();
      tabs[next]?.focus();
    });
  });
  change(true);
  return () => { if (!chosen) change(false); };
}

export function initializeOralAxis(): void {
  if (!document.getElementById("axis-workspace")) return;
  const fallback = installSwitch();
  const controls = requiredElement<HTMLFieldSetElement>("axis-controls");
  const grid = requiredElement("axis-grid");
  const picker = requiredInput("axis-files");
  const zone = requiredElement("axis-dropzone");
  const site = requiredSelect("axis-site");
  const units = requiredSelect("axis-units");
  const paired = requiredInput("axis-matched");
  const run = requiredButton("axis-run");
  const template = requiredSelect("axis-template");
  const exportButton = requiredButton("axis-export");
  const demos = Array.from(controls.querySelectorAll<HTMLButtonElement>("[data-example]"));
  let files: File[] = [];
  let examples: Examples | undefined;
  let selected: Example | undefined;
  let report: OralAxisResult | undefined;

  function feedback(text = "", error = false): void {
    const node = requiredElement("axis-feedback");
    node.hidden = !text;
    node.classList.toggle("is-error", error);
    node.textContent = text;
  }

  function resetResult(): void {
    report = undefined;
    exportButton.disabled = true;
    requiredElement("axis-result").hidden = true;
    const samples = requiredSelect("axis-sample");
    samples.onchange = null;
    samples.replaceChildren();
    requiredElement("axis-empty").hidden = false;
    setText("axis-empty-title", "等待测序面板");
    setText("axis-empty-hint", "上传完整面板，或选择合成示例查看 25 折投票和模型对照。");
    feedback();
  }

  function syncInput(): void {
    resetResult();
    const names = files.map(f => f.name).join("、");
    const tables = files.some(f => /\.(csv|tsv)$/i.test(f.name));
    requiredElement("axis-table-options").hidden = !tables;
    requiredElement("axis-match-option").hidden = !tables || site.value !== "Y";
    run.disabled = !selected && !files.length;
    for (const button of demos) {
      button.setAttribute("aria-pressed", String(button.dataset["example"] === selected?.id));
    }
    setText("axis-file-title", selected?.label || names || "选择或拖入测序文件");
    setText("axis-file-meta", selected ? "合成示例 · 可点击更换文件" : files.length
      ? files.length + " 个文件 · 可点击重新选择" : "JSON / CSV / TSV · 每批最多 32 份样本");
  }

  function chooseFiles(input: File[]): void {
    if (controls.disabled) return;
    files = [];
    selected = undefined;
    site.value = "";
    units.value = "auto";
    paired.checked = false;
    syncInput();
    if (!input.length) return;
    if (input.some(f => !/\.(json|csv|tsv)$/i.test(f.name))
        || (input.length > 1 && input.some(f => /\.json$/i.test(f.name)))) {
      feedback("请选择一份 JSON 或同一批次的 CSV / TSV 表格。", true);
      return;
    }
    if (input.reduce((n, f) => n + f.size, 0) > MAX_ORAL_AXIS_BYTES) {
      feedback("文件总大小超过 16 MiB，请分批上传。", true);
      return;
    }
    files = input;
    syncInput();
    feedback("已选择文件，请确认测量模式后运行分析。");
  }

  async function getExample(id: string): Promise<Example> {
    examples ??= await getJson<Examples>("oralAxis.examples");
    const entry = examples.examples.find(e => e.id === id);
    if (!entry) throw new Error("本地引擎未提供该合成示例。");
    return entry;
  }

  async function readFiles(): Promise<unknown> {
    const uploaded = await Promise.all(files.map(async file => ({
      name: file.name, content: await file.text(),
    })));
    return {
      files: uploaded,
      ...(site.value ? { site: site.value } : {}),
      ...(paired.checked ? { same_subject: true } : {}),
      units: units.value,
    };
  }

  async function analyze(demoId?: string): Promise<void> {
    if (controls.disabled) return;
    controls.disabled = true;
    grid.setAttribute("aria-busy", "true");
    resetResult();
    try {
      if (demoId) {
        files = [];
        selected = undefined;
        syncInput();
        selected = await getExample(demoId);
        template.value = demoId;
        syncInput();
      }
      setText("axis-empty-title", "正在分析测序面板…");
      setText("axis-empty-hint", "首次使用需加载 25 折图模型，后续分析将直接复用。");
      const payload = selected?.payload ?? await readFiles();
      if (new TextEncoder().encode(JSON.stringify(payload)).length > MAX_ORAL_AXIS_BYTES) {
        throw new Error("编码后请求超过 16 MiB，请减少本次样本数。");
      }
      const response = await postJson<ApiEnvelope & { oral_axis_result: OralAxisResult }>("oralAxis.analyze", payload);
      const result = response.oral_axis_result;
      if (!result?.samples?.length) throw new Error("未收到有效研究结果，请检查本地引擎。");
      showOralAxisResult(result);
      report = result;
      exportButton.disabled = false;
      feedback("已完成 " + result.samples.length + " 份样本的分析" + (result.synthetic ? "（合成演示）。" : "。"));
      if (!requiredElement("axis-workspace").hidden && matchMedia("(max-width: 860px)").matches) {
        requiredElement("axis-title").scrollIntoView({ block: "start" });
      }
    } catch (error: unknown) {
      resetResult();
      setText("axis-empty-title", "未生成研究结果");
      setText("axis-empty-hint", "请根据提示核对面板后重试。");
      feedback(errorMessage(error), true);
    } finally {
      grid.removeAttribute("aria-busy");
      controls.disabled = false;
    }
  }

  async function inspect(): Promise<void> {
    const retry = requiredButton("axis-retry");
    retry.disabled = true;
    let ready = false;
    try {
      const info = await getJson<Schema>("oralAxis.schema");
      ready = info.available;
      if (!ready && info.message) setText("axis-unavailable-reason", info.message);
      if (info.boundary) setText("axis-boundary", info.boundary);
    } catch {
      ready = false;
    }
    requiredElement("axis-unavailable").hidden = ready;
    grid.hidden = !ready;
    retry.disabled = false;
    controls.disabled = !ready;
    setText("axis-task-status", ready ? "口腔测序面板 · 可选同人粪便" : "本地研究推理包未就绪");
    setText("axis-ready", ready ? "本地推理" : "未就绪");
    setText("axis-engine", ready ? "25-FOLD GNN+CTM" : "PHASE 15 · 未加载");
    if (!ready) fallback();
  }

  picker.addEventListener("change", () => {
    if (picker.files?.length) chooseFiles(Array.from(picker.files));
    picker.value = "";
  });
  for (const event of ["dragover", "dragleave", "drop"] as const) {
    zone.addEventListener(event, (e) => {
      e.preventDefault();
      zone.classList.toggle("dragging", event === "dragover" && !controls.disabled);
      if (event === "drop" && e.dataTransfer?.files.length) chooseFiles(Array.from(e.dataTransfer.files));
    });
  }
  site.addEventListener("change", () => { paired.checked = false; syncInput(); });
  units.addEventListener("change", syncInput);
  paired.addEventListener("change", resetResult);
  run.addEventListener("click", () => void analyze());
  requiredButton("axis-clear").addEventListener("click", () => chooseFiles([]));
  requiredButton("axis-retry").addEventListener("click", () => void inspect());
  demos.forEach(button => button.addEventListener("click", () => void analyze(button.dataset["example"])));
  requiredButton("axis-export-template").addEventListener("click", async () => {
    try {
      const example = await getExample(template.value);
      if (!examples) return;
      await saveJson("phase15-" + example.id + "-template.json", templateWithIds(example.payload, examples.feature_ids));
    } catch (error: unknown) { feedback(errorMessage(error), true); }
  });
  exportButton.addEventListener("click", async () => {
    if (!report) return;
    try {
      await saveJson("phase15-" + report.mode + "-report.json", { oral_axis_result: report });
    } catch (error: unknown) { feedback(errorMessage(error), true); }
  });
  void inspect();
}
