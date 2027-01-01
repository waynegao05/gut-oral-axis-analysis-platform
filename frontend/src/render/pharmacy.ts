/** 用药评估相关渲染：白话摘要、可用性状态、药名核对摘要、说明书证据。 */

import { requiredElement, setText } from "../dom";
import type {
  DrugKnowledgeReview, InteractionMatch, KnowledgeLoadProvenance, LabelLookup,
  LabelRecord, PharmacyAssessmentView,
} from "../types";

function fallbackNote(provenance?: KnowledgeLoadProvenance): string {
  if (provenance?.fallback_used !== true) return "";
  return `资料已降级到 ${provenance.loaded_version || "备用版本"}，覆盖减少，未命中不能排除风险。`;
}

function knowledgeNotice(knowledge: DrugKnowledgeReview): string {
  const labelFallback = fallbackNote(knowledge.database?.load_provenance);
  const ddiFallback = fallbackNote(knowledge.database?.ddi_load_provenance);
  const notices: string[] = [];
  if (labelFallback) notices.push(`说明书${labelFallback}`);
  if (ddiFallback) notices.push(`相互作用${ddiFallback}`);
  if (!notices.length && (knowledge.status === "degraded_knowledge_coverage"
    || knowledge.database?.degraded === true)) {
    notices.push("药品资料或相互作用规则已降级，覆盖减少，未命中不能排除风险。");
  }
  return notices.join(" ");
}

function evidenceDate(value?: string | null): string {
  if (!value) return "未记录";
  if (/^\d{8}$/.test(value)) return `${value.slice(0, 4)}-${value.slice(4, 6)}-${value.slice(6, 8)}`;
  return value.slice(0, 10);
}

export function renderPlainLanguageSummary(assessment: PharmacyAssessmentView): void {
  const summary = assessment.plain_language_summary ?? {};
  const actionList = requiredElement("pharmacy-now-list");
  const actions = summary.what_to_do_now ?? [];

  setText("pharmacy-headline", summary.headline || "结果已生成，请按优先级逐项核对");

  actionList.innerHTML = "";
  if (!actions.length) {
    const item = document.createElement("li");
    item.textContent = "当前没有可展示的行动项，请查看输入完整性或稍后重新分析。";
    actionList.appendChild(item);
  } else {
    for (const action of actions) {
      const item = document.createElement("li");
      item.textContent = action;
      actionList.appendChild(item);
    }
  }

  setText(
    "pharmacy-safety-note",
    summary.safety_note || "这是给医生或药师复核的辅助清单，不是诊断或处方。",
  );
}

export function renderPharmacyStatus(assessment: PharmacyAssessmentView): void {
  const card = requiredElement("pharmacy-status-card");
  const status = assessment.status ?? "withheld";
  const reasons = assessment.quality?.status_reasons ?? [];

  if (!assessment.engine_version) {
    setText("pharmacy-status", "药学结果暂时不可用");
    setText("pharmacy-status-reason", "请重新分析；如仍失败，改由医生或药师人工核对。");
  } else if (status === "standard") {
    setText("pharmacy-status", assessment.status_label || "信息较完整，可供医生或药师参考");
    setText(
      "pharmacy-status-reason",
      "当前输入未触发可靠性限制，但结果仍不能替代病历、检查和人工判断。",
    );
  } else {
    setText("pharmacy-status", assessment.status_label || "信息不完整，请先补充或核对");
    const readableReasons = reasons
      .map((reason) => reason.message)
      .filter(Boolean)
      .slice(0, 3);
    setText(
      "pharmacy-status-reason",
      readableReasons.length
        ? `先处理：${readableReasons.join("；")}`
        : "先按优先行动补全信息或修正异常值，然后重新分析。",
    );
  }

  card.className = `summary-card pharmacy-status-card status-${status}`;
}

function isIndexOnly(record: LabelRecord): boolean {
  if (record.index_only === true || record.source?.source_id === "DAILYMED_INDEX_V3") return true;
  const url = record.source?.dailymed_url || record.source?.url;
  return Boolean(url?.startsWith("https://dailymed.nlm.nih.gov/") && !record.source?.openfda_query_url
    && !Object.values(record.sections ?? {}).some((section) => section?.excerpt));
}

function labelCounts(lookup: LabelLookup = {}): string {
  const records = lookup.records ?? [];
  const total = lookup.record_count ?? records.length;
  const counts = [`药品资料 ${total} 条`];
  // Older responses may contain records, counts only, or no provenance.
  const offline = lookup.offline_excerpt_count ?? records.filter((record) =>
    !isIndexOnly(record) && Object.values(record.sections ?? {}).some((section) => section?.excerpt)).length;
  const indexed = lookup.index_only_count ?? records.filter(isIndexOnly).length;
  if (offline) counts.push(`离线说明书摘录 ${offline} 条`);
  if (indexed) counts.push(`仅 DailyMed 索引 ${indexed} 条`);
  return counts.join("，") + "。";
}

const interactionLabels: Record<string, string> = {
  monitoring_required: "需要监测",
  avoid_combination: "说明书建议避免联用",
  context_dependent_review: "需结合治疗情境复核",
  historical_consensus_review: "ONC 历史共识复核",
  contraindicated: "需核对说明书禁忌条件",
};

function interactionHeading(matches: readonly InteractionMatch[], count: number): string {
  if (matches.length !== count) return `有 ${count} 条用药组合提示`;
  const categories = new Map<string, number>();
  for (const match of matches) {
    const label = interactionLabels[match.clinical_category ?? ""] ?? "用药组合需复核";
    categories.set(label, (categories.get(label) ?? 0) + 1);
  }
  return Array.from(categories, ([label, n]) => `${label} ${n} 条`).join("、");
}

export function renderDrugKnowledgeSummary(assessment: PharmacyAssessmentView): void {
  const knowledge = assessment.drug_knowledge ?? {};
  const medicationContext = assessment.medication_context ?? {};
  const normalization = knowledge.normalization ?? {};
  const interaction = knowledge.interaction_screening ?? {};

  if (!knowledge.available) {
    setText("drug-knowledge-coverage", "药品资料暂时无法读取");
    setText("drug-knowledge-detail", "请把完整用药和过敏清单交给医生或药师人工核对。");
    return;
  }

  const inputCount = normalization.input_count ?? normalization.medication_names?.input_count ?? 0;
  const matchedCount = normalization.matched_count ?? normalization.medication_names?.matched_count ?? 0;
  const matches = assessment.summary?.interaction_reviews ?? interaction.matches ?? [];
  const matchCount = interaction.match_count ?? matches.length;
  const coverage = assessment.quality?.interaction_coverage;
  const duplicateCount = assessment.quality?.possible_duplicate_ingredients?.length
    ?? assessment.summary?.possible_duplicate_ingredient_count ?? 0;
  let heading: string;
  const detail: string[] = [];
  if (!inputCount) {
    const none = medicationContext.medication_list_available === true
      || normalization.medication_names?.status === "explicit_none";
    heading = none ? "当前记录：没有在用药物" : "尚未填写当前用药";
    detail.push(none ? "没有用药组合，未进行相互作用核对。"
      : "填写药盒或处方上的通用名、剂型、给药途径和每天用法后再核对。");
  } else {
    const status = coverage?.status ?? interaction.screening_status;
    if (matchCount > 0) heading = interactionHeading(matches, matchCount);
    else if (status === "ddi_database_unavailable") heading = "相互作用规则暂时无法读取";
    else if (matchedCount < inputCount) heading = "用药名称尚未核对完整";
    else if (duplicateCount && !coverage?.pair_count) heading = "可能重复登记待核对";
    else if (inputCount < 2) heading = "仅登记一项用药，没有可核对的组合";
    else if (status === "incomplete_route_coverage") heading = "给药途径超出规则适用范围";
    else if (status === "incomplete_drug_coverage") heading = "部分药品未收录相互作用规则";
    else if (interaction.pairs_with_applicable_rule_count === 0 || status === "no_applicable_pair_rule")
      heading = "当前组合没有适用规则";
    else heading = "尚未确认用药组合的规则覆盖情况";

    detail.push(`${matchedCount}/${inputCount} 项药名已识别，${labelCounts(knowledge.label_lookup)}`);
    if (duplicateCount) detail.push(`${duplicateCount} 种成分可能重复登记待核对。`);
    if (coverage) {
      if (coverage.pair_summary) detail.push(coverage.pair_summary);
      detail.push(...coverage.limitations);
    } else {
      // Raw V2 responses only: a successful lookup is not a negative finding.
      if (interaction.requires_route_confirmation || matches.some((match) => match.requires_route_confirmation)) {
        detail.push("给药途径待确认，需核实规则是否适用。");
      }
      if (interaction.route_excluded_matches?.length) detail.push("有规则因给药途径不符而排除。");
      if (interaction.drugs_without_ddi_rules?.length) {
        detail.push(`未能匹配相互作用规则的记录：${interaction.drugs_without_ddi_rules.join("、")}。`);
      }
      if (knowledge.label_lookup?.route_mismatch_inputs?.length) detail.push("有给药途径与产品说明书不符。");
    }
    if (matches.some((match) => match.evidence?.source_id === "DAILYMED_INDEX_V3")) {
      detail.push("含 DailyMed 索引规则，请打开对应产品标签核实。");
    }
    if (inputCount >= 2) detail.push("未命中有限规则不代表安全。");
  }
  const allergy = knowledge.allergy_screening;
  if (allergy) {
    const count = Number(allergy.match_count ?? 0);
    const partial = allergy.screening_status === "partial" || allergy.screening_status === "unresolved";
    if (count > 0 || partial) {
      detail.unshift(partial ? "有名称未能确认，请核对用药和过敏记录。" : "请交由医生或药师核实。", heading + "。");
      heading = count > 0 ? `有 ${count} 项用药与过敏记录相符` : "过敏记录尚未核对完整";
    } else if (allergy.screening_status === "missing_history") {
      detail.push("缺少用药清单或过敏史，药物过敏核对未完成。");
    }
  }
  const notice = knowledgeNotice(knowledge);
  if (notice) detail.push(notice);
  setText("drug-knowledge-coverage", heading);
  setText("drug-knowledge-detail", detail.join(" "));
}

function buildLabelEvidenceItem(record: LabelRecord, provenance?: KnowledgeLoadProvenance): HTMLElement {
  const article = document.createElement("article");
  article.className = "label-evidence-item";
  const indexOnly = isIndexOnly(record);

  const heading = document.createElement("strong");
  heading.textContent = `当前用药：${record.input || record.display_name || record.drug_id}`;
  article.appendChild(heading);

  const matchedName = document.createElement("p");
  matchedName.className = "label-matched-name";
  matchedName.textContent = `系统识别为：${record.display_name || record.drug_id}`;
  article.appendChild(matchedName);

  const prompt = document.createElement("p");
  prompt.className = "label-review-prompt";
  const reviewNotes: string[] = [];
  if (indexOnly) reviewNotes.push("仅提供 DailyMed 产品索引，未收录离线说明书原文。");
  if (record.route_applicability === "outside_reviewed_routes") {
    reviewNotes.push("给药途径与收录产品不符，不能直接套用该产品资料。");
  } else if (record.route_applicability === "requires_route_confirmation") {
    reviewNotes.push("给药途径待确认，请先核对实际使用途径。");
  }
  reviewNotes.push(record.review_prompt || "先核对实际药名、剂型、规格和每天用法是否与该产品一致。");
  prompt.textContent = reviewNotes.join(" ");
  article.appendChild(prompt);

  const freshness = record.source_freshness;
  const sourceNotes: string[] = [];
  const fallback = fallbackNote(provenance);
  if (fallback && !indexOnly) sourceNotes.push(`说明书${fallback}`);
  if (freshness?.dailymed_unavailable) {
    sourceNotes.push("未能核实该产品的当前说明书。下方为历史资料，请按药盒核对厂家和剂型。");
  } else if (freshness?.dailymed_version_differs === true) {
    sourceNotes.push("本地记录与已核对的 DailyMed 版本不一致，需复核当前官方说明书。"
      + ` DailyMed 标签生效日期：${evidenceDate(freshness.dailymed_effective_time)}。`);
  } else if (freshness?.refresh_due === true || freshness?.expired === true) {
    sourceNotes.push("本地资料需复核，请查看当前官方标签；此提示仅针对资料复核日期。");
  }
  if (freshness?.retrieved_at) {
    sourceNotes.push(`本地来源采集日期：${evidenceDate(freshness.retrieved_at)}。`);
  }
  if (sourceNotes.length) {
    const note = document.createElement("p");
    note.className = "label-source-status";
    note.textContent = sourceNotes.join(" ");
    article.appendChild(note);
  }

  const identity = record.label_identity ?? {};
  const source = record.source ?? {};
  const links = document.createElement("div");
  links.className = "label-source-links";
  const linkTargets: ReadonlyArray<readonly [string, string | null | undefined]> = [
    [indexOnly ? "打开 DailyMed 官方产品页面" : "查看 DailyMed 官方说明书",
      source.dailymed_url || (source.url?.startsWith("https://dailymed.nlm.nih.gov/") ? source.url : null)],
    ["查看 openFDA 记录", indexOnly ? null : source.openfda_query_url],
    ["按成分查找 DailyMed 产品", source.dailymed_search_url],
  ];
  for (const [label, href] of linkTargets) {
    if (!href) {
      continue;
    }
    const link = document.createElement("a");
    link.textContent = label;
    link.className = "evidence-link-button";
    link.href = href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    links.appendChild(link);
  }
  if (links.childNodes.length) {
    article.appendChild(links);
  }

  for (const [sectionName, section] of Object.entries(record.sections ?? {})) {
    if (indexOnly || !section?.excerpt) {
      continue;
    }
    const details = document.createElement("details");
    details.className = "label-section";
    const summary = document.createElement("summary");
    summary.textContent = `查看英文说明书原文：${section.label_zh || sectionName}`;
    const text = document.createElement("p");
    text.textContent = section.excerpt || "";
    details.appendChild(summary);
    details.appendChild(text);
    article.appendChild(details);
  }

  const technical = document.createElement("details");
  technical.className = "label-section label-technical-details";
  const technicalSummary = document.createElement("summary");
  technicalSummary.textContent = "技术信息";
  const meta = document.createElement("p");
  meta.textContent = [
    `RxCUI: ${record.rxcui || "-"}`,
    `标签日期: ${identity.effective_time || "-"}`,
    `给药途径: ${(identity.routes ?? []).join(", ") || "-"}`,
    `SPL SET ID: ${identity.spl_set_id || "-"}`,
  ].join(" | ");
  technical.appendChild(technicalSummary);
  technical.appendChild(meta);
  article.appendChild(technical);

  const boundary = document.createElement("p");
  boundary.className = "safety-boundary-note";
  boundary.textContent = indexOnly
    ? "索引用于查找产品，请由医生或药师核对官方标签，不要据此自行改药。"
    : "说明书中的一般用法不是当前患者的具体剂量或疗程，不要据此自行改药。";
  article.appendChild(boundary);

  return article;
}

export function renderMedicationLabelEvidence(assessment: PharmacyAssessmentView): void {
  const container = requiredElement("medication-label-list");
  const records = assessment.drug_knowledge?.label_lookup?.records ?? [];
  container.innerHTML = "";

  if (!records.length) {
    const empty = document.createElement("p");
    empty.className = "empty-evidence-note";
    empty.textContent = "暂无可展示的药品资料。如有在用药物，请核对通用名、剂型、规格和给药途径。";
    container.appendChild(empty);
    return;
  }

  for (const record of records) {
    container.appendChild(buildLabelEvidenceItem(
      record, assessment.drug_knowledge?.database?.load_provenance,
    ));
  }
}
