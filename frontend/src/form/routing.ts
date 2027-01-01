import { requiredSelect } from "../dom";
import { readOptionalSelect } from "./fields";

/** 只保留没有独立控件的原记录信息。诊断和用药场景始终分别从当前表单读取。 */
const records = new WeakMap<HTMLSelectElement, {
  metadata: Record<string, unknown>;
  initialSex: string;
}>();

export function beginFormFill(): void {
  // 回填中断时不能把仍显示的上一位患者作为新记录提交。
  records.delete(requiredSelect("metadata-diagnosis-status"));
}

export function rememberRouting(metadata: Record<string, unknown>): void {
  const retained: Record<string, unknown> = {};
  for (const key of ["task", "sample_id", "chief_complaint", "sex"]) {
    if (Object.prototype.hasOwnProperty.call(metadata, key)) retained[key] = metadata[key];
  }
  records.set(requiredSelect("metadata-diagnosis-status"), {
    metadata: retained,
    initialSex: requiredSelect("clinical-sex").value,
  });
}

export function readRouting(): Record<string, unknown> {
  const diagnosis = requiredSelect("metadata-diagnosis-status");
  const record = records.get(diagnosis);
  if (!record) {
    throw new Error("表单未完成回填，请重新导入、载入标准示例或清空并新建记录后再分析。");
  }
  const metadata = { ...record.metadata };
  const sex = requiredSelect("clinical-sex").value;
  if ("sex" in metadata && sex !== record.initialSex) metadata["sex"] = sex;
  const status = readOptionalSelect(diagnosis, "结直肠癌诊断状态");
  const condition = readOptionalSelect(requiredSelect("metadata-suspected-condition"), "用药场景");
  if (status !== null) metadata["diagnosis_status"] = status;
  if (condition !== null) metadata["suspected_condition"] = condition;
  return metadata;
}
