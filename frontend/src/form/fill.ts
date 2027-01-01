/** payload → 表单：回填、自定义菌种行的增删。 */

import { requiredElement, requiredInput, requiredSelect, requiredTextArea } from "../dom";
import type { FormControl } from "../dom";
import { BINARY_METADATA_FIELDS, PRESET_MICROBES } from "../examples";
import type { StandardizedPayload } from "../types";
import { beginFormFill, rememberRouting } from "./routing";

const CLINICAL_NUMBERS = ["age", "icr_score", "bmi"];
const CLINICAL_SELECTS = [
  "sex", "stage", "path_t", "path_n", "path_m", "tumor_location", "tumor_morphology",
  "smoking", "family_history",
];
const METABOLITE_INPUTS = {
  bile_acids: "metabolite-bile-acids",
  scfa: "metabolite-scfa",
  tryptophan_metabolism: "metabolite-tryptophan",
};

function extraMicrobeContainer(): HTMLElement {
  return requiredElement("extra-microbe-rows");
}

function extraMicrobeRow(name: string, value: string): HTMLElement {
  const wrapper = document.createElement("div");
  wrapper.className = "microbe-row";

  const nameInput = document.createElement("input");
  nameInput.type = "text";
  nameInput.className = "microbe-name";
  nameInput.placeholder = "自定义菌种名称";
  nameInput.value = name;

  const valueInput = document.createElement("input");
  valueInput.type = "number";
  valueInput.className = "microbe-value";
  valueInput.step = "0.0001";
  valueInput.min = "0";
  valueInput.max = "1";
  valueInput.placeholder = "丰度值";
  valueInput.value = value;

  const removeButton = document.createElement("button");
  removeButton.type = "button";
  removeButton.className = "remove-row-button";
  removeButton.textContent = "删";
  removeButton.addEventListener("click", () => {
    wrapper.remove();
  });

  wrapper.appendChild(nameInput);
  wrapper.appendChild(valueInput);
  wrapper.appendChild(removeButton);
  return wrapper;
}

export function createExtraMicrobeRow(name = "", value: string | number = ""): void {
  extraMicrobeContainer().appendChild(extraMicrobeRow(name, String(value)));
}

function unsupported(field: string): never {
  throw new Error(`${field} 无法在表单中表示，未完成回填。请核对 JSON 后重新导入。`);
}

function numberValue(raw: unknown, field: string): string {
  if (raw == null) return "";
  if (typeof raw !== "number" && typeof raw !== "string") unsupported(field);
  const text = String(raw).trim();
  if (!text) return "";
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text) || !Number.isFinite(Number(text))) {
    unsupported(field);
  }
  return String(Number(text));
}

function binaryValue(raw: unknown): unknown {
  if (typeof raw === "boolean") return Number(raw);
  if (typeof raw !== "string") return raw;
  const token = raw.trim().toLowerCase();
  if (["yes", "true", "positive", "present", "是"].includes(token)) return 1;
  if (["no", "false", "negative", "absent", "否"].includes(token)) return 0;
  return raw;
}

/** 浏览器会把不存在的选项静默置空；先核对实际选项及其声明的别名。 */
function selectValue(select: HTMLSelectElement, raw: unknown, field: string): string {
  if (raw == null) return "";
  if (typeof raw !== "number" && typeof raw !== "string") unsupported(field);
  const text = String(raw).trim();
  const token = /^\d+\.0+$/.test(text) ? String(Number(text)) : text.toLowerCase();
  for (const option of select.options) {
    if (option.value === raw) return option.value;
    if (field === "metadata.diagnosis_status") continue;
    if (option.value.toLowerCase() === token || option.dataset.aliases?.split("|").includes(token)) {
      return option.value;
    }
  }
  unsupported(field);
}

/**
 * 未提供该键 → 空串（表单留空）；
 * 提供了但为空数组 → 「无」（明确没有用药/过敏）。
 * 这个区分会一路传到后端的 medication_context，不能简化。
 */
function formatOptionalList(metadata: Record<string, unknown>, key: string): string {
  const raw = metadata[key];
  if (raw == null) return "";
  if (typeof raw === "string") return raw;
  if (!Array.isArray(raw) || raw.some((item) => typeof item !== "string")) {
    unsupported(`metadata.${key}`);
  }
  return raw.length ? raw.join("\n") : "无";
}

export function populateForm(payload: StandardizedPayload): void {
  beginFormFill();
  const microbes: Record<string, unknown> = payload.microbes ?? {};
  const clinical: Record<string, unknown> = payload.clinical ?? {};
  const metabolites: Record<string, unknown> = payload.metabolites ?? {};
  const metadata: Record<string, unknown> = payload.metadata ?? {};

  // 先解析整份记录，在校验通过前不改动已有控件或菌种行。
  const fields = new Map<FormControl, string>();
  function addSelect(id: string, raw: unknown, field: string): void {
    const control = requiredSelect(id);
    fields.set(control, selectValue(control, raw, field));
  }

  for (const name of PRESET_MICROBES) {
    fields.set(requiredInput(`microbe-${name}`), numberValue(microbes[name], `microbes.${name}`));
  }
  const container = extraMicrobeContainer();
  const rows: HTMLElement[] = [];
  for (const [name, value] of Object.entries(microbes)) {
    if (PRESET_MICROBES.some((preset) => preset === name)) continue;
    rows.push(extraMicrobeRow(name, numberValue(value, `microbes.${name}`)));
  }

  for (const key of Object.keys(clinical)) {
    if (!CLINICAL_NUMBERS.includes(key) && !CLINICAL_SELECTS.includes(key)) {
      unsupported(`clinical.${key}`);
    }
  }
  for (const key of CLINICAL_NUMBERS) {
    const input = requiredInput(`clinical-${key.replace("_", "-")}`);
    fields.set(input, numberValue(clinical[key], `clinical.${key}`));
  }
  for (const key of CLINICAL_SELECTS) {
    const raw = clinical[key];
    const value = key === "smoking" || key === "family_history" ? binaryValue(raw) : raw;
    addSelect(`clinical-${key.replace("_", "-")}`, value, `clinical.${key}`);
  }

  for (const key of Object.keys(metabolites)) {
    if (!Object.prototype.hasOwnProperty.call(METABOLITE_INPUTS, key)) unsupported(`metabolites.${key}`);
  }
  for (const [key, id] of Object.entries(METABOLITE_INPUTS)) {
    fields.set(requiredInput(id), numberValue(metabolites[key], `metabolites.${key}`));
  }

  for (const key of ["current_medications", "drug_allergies"]) {
    fields.set(requiredTextArea(`metadata-${key.replace("_", "-")}`), formatOptionalList(metadata, key));
  }
  for (const key of ["diagnosis_status", "suspected_condition"]) {
    addSelect(`metadata-${key.replace("_", "-")}`, metadata[key], `metadata.${key}`);
  }
  for (const { id, key } of BINARY_METADATA_FIELDS) {
    addSelect(`metadata-${id}`, binaryValue(metadata[key]), `metadata.${key}`);
  }

  for (const [control, value] of fields) control.value = value;
  container.replaceChildren(...rows);
  rememberRouting(metadata);
}
