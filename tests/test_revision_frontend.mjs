import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { beforeEach, test } from "node:test";
import { runInThisContext } from "node:vm";
import { build } from "esbuild";

const bundle = await build({
  stdin: {
    contents: `export * from "./frontend/src/oral-adenoma.ts";
      export * from "./frontend/src/paired-gnn.ts";
      export * from "./frontend/src/render/pharmacy.ts";
      export * from "./frontend/src/render/guidance.ts";
      export { setTransportForTesting } from "./frontend/src/api.ts";`,
    resolveDir: process.cwd(),
    loader: "ts",
  },
  bundle: true, write: false, platform: "node", format: "cjs",
});

class Element {
  tagName = "DIV";
  value = "";
  hidden = false;
  disabled = false;
  className = "";
  ownText = "";
  children = [];
  listeners = new Map();
  style = {};
  classList = { add() {}, remove() {}, toggle() {} };
  get textContent() { return this.ownText + this.children.map((x) => x.textContent).join(" "); }
  set textContent(value) { this.ownText = value; this.children = []; }
  set innerHTML(_value) { this.ownText = ""; this.children = []; }
  get childNodes() { return this.children; }
  appendChild(child) { this.children.push(child); return child; }
  setAttribute() {}
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(callback);
  }
  emit(type) {
    for (const listener of this.listeners.get(type) ?? []) listener({ target: this, currentTarget: this });
  }
}

let api;
let elements;
let requests;
const element = (id) => {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
};
const flush = () => new Promise((resolve) => setImmediate(resolve));

test("late paired analysis and delayed import cannot repopulate a new record", async () => {
  api.initializePairedGnn();
  const input = element("paired-gnn-json");
  input.value = '{"oral":{},"gut":{}}';
  element("run-paired-gnn").emit("click");
  await flush();
  api.resetPairedGnn();
  requests.at(-1).resolve({status: 200, payload: {ok: true, paired_gnn_result: {
    paired_score: .72, gnn_delta: .05, base_score: .67, members: [], active_graphs: 0,
    validation: {auc: .65, base_auc: .66, delta_auc_ci95: [-.05, .04]}, claim_boundary: "old record",
  }}});
  await flush();
  assert.equal(element("paired-gnn-result").hidden, true);
  assert.equal(element("paired-gnn-score").textContent, "");
  const pending = deferred();
  const file = element("paired-gnn-file");
  file.files = [{text: () => pending.promise}];
  file.emit("change");
  api.resetPairedGnn();
  pending.resolve('{"old":true}');
  await flush();
  assert.equal(input.value, "");
});
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
};
const rate = { value: 0.6470588235, numerator: 22, denominator: 34, ci95_wilson: [0.47913963, 0.78512079] };
function response(label = "内部研究筛查阳性", withIntervals = true) {
  const result = {
    prediction_available: true, result_label: label, adenoma_probability: 0.8,
    operating_threshold: 0.72716, screen_positive: true, claim_boundary: "非 ≤5 mm 验证；仅供内部研究。",
    formal_internal_metrics: {
      adenoma_sensitivity: { ...rate }, false_positive_rate: { ...rate, value: 3 / 58,
        numerator: 3, denominator: 58, ci95_wilson: [0.01774613, 0.14139401] },
      roc_auc: { value: 0.9219, ci95_stratified_bootstrap: [0.860535, 0.970081] },
    },
  };
  if (!withIntervals) {
    delete result.formal_internal_metrics.adenoma_sensitivity.ci95_wilson;
    delete result.formal_internal_metrics.false_positive_rate.ci95_wilson;
    delete result.formal_internal_metrics.roc_auc.ci95_stratified_bootstrap;
  }
  return { status: 200, payload: { ok: true, oral_adenoma_result: result } };
}

beforeEach(async () => {
  elements = new Map(); requests = [];
  globalThis.HTMLElement = Element;
  globalThis.HTMLInputElement = Element;
  globalThis.HTMLButtonElement = Element;
  globalThis.HTMLTextAreaElement = Element;
  globalThis.document = { getElementById: element, createTextNode: (textContent) => ({ textContent }), createElement: (tag) => {
    const node = new Element(); node.tagName = tag.toUpperCase(); return node;
  } };
  const compiled = { exports: {} };
  runInThisContext(`(function(module, exports) { ${bundle.outputFiles[0].text}\n})`)(compiled, compiled.exports);
  api = compiled.exports;
  api.setTransportForTesting({ request(operation, payload) {
    if (operation === "oralAdenoma.schema") return Promise.resolve({ status: 200, payload: {
      ok: true, feature_count: 1, taxonomies: ["TestGenus"], accepted_sample_types: ["oral_swab", "buccal_swab"],
      model_release: "test-only", input_unit: "percent",
    } });
    const pending = deferred(); requests.push({ ...pending, payload }); return pending.promise;
  } });
  element("oral-adenoma-json").value = '{"TestGenus":100}';
  element("oral-adenoma-sample-type").value = "buccal_swab";
  element("oral-adenoma-result").hidden = true;
  api.initializeOralAdenomaPanel();
  await flush();
});

async function runAndResolve(label, withIntervals) {
  element("run-oral-adenoma").emit("click"); await flush();
  requests.at(-1).resolve(response(label, withIntervals)); await flush();
  assert.equal(element("oral-adenoma-result").hidden, false);
}

test("editing oral input immediately invalidates the previous participant result", async () => {
  await runAndResolve("样本 A 的结果");
  element("oral-adenoma-json").value = '{"TestGenus":99}';
  element("oral-adenoma-json").emit("input");
  assert.equal(element("oral-adenoma-result").hidden, true);
  assert.doesNotMatch(element("oral-adenoma-decision").textContent, /样本 A/);
});

test("importing valid or invalid JSON invalidates old oral results", async () => {
  await runAndResolve();
  api.importOralAdenomaJsonText('{"TestGenus":100}');
  assert.equal(element("oral-adenoma-result").hidden, true);
  await runAndResolve();
  assert.throws(() => api.importOralAdenomaJsonText("invalid JSON"));
  assert.equal(element("oral-adenoma-result").hidden, true);
});

test("sample-type changes invalidate results and a completed stale request cannot restore them", async () => {
  element("run-oral-adenoma").emit("click"); await flush();
  element("oral-adenoma-sample-type").value = "oral_swab";
  element("oral-adenoma-sample-type").emit("change");
  requests[0].resolve(response("旧样本结果")); await flush();
  assert.equal(element("oral-adenoma-result").hidden, true);
  assert.doesNotMatch(element("oral-adenoma-status").textContent, /结果已生成/);
});

test("new request and failed request do not leave an old result visible", async () => {
  await runAndResolve();
  element("run-oral-adenoma").emit("click");
  assert.equal(element("oral-adenoma-result").hidden, true);
  await flush(); requests.at(-1).reject(new Error("测试服务暂不可用")); await flush();
  assert.equal(element("oral-adenoma-result").hidden, true);
  assert.match(element("oral-adenoma-status").textContent, /测试服务暂不可用/);
});

test("out-of-order requests cannot replace the newer result", async () => {
  element("run-oral-adenoma").emit("click"); await flush();
  element("oral-adenoma-json").value = '{"TestGenus":100.0}';
  element("oral-adenoma-json").emit("input");
  element("run-oral-adenoma").emit("click"); await flush();
  requests[1].resolve(response("新样本 B")); await flush();
  requests[0].resolve(response("旧样本 A")); await flush();
  assert.equal(element("oral-adenoma-decision").textContent, "新样本 B");
});

test("a stale request error does not overwrite a new request or enable its button", async () => {
  element("run-oral-adenoma").emit("click"); await flush();
  element("oral-adenoma-json").emit("input");
  element("run-oral-adenoma").emit("click"); await flush();
  requests[0].reject(new Error("旧请求错误")); await flush();
  assert.doesNotMatch(element("oral-adenoma-status").textContent, /旧请求错误/);
  assert.equal(element("run-oral-adenoma").disabled, true);
  requests[1].resolve(response()); await flush();
});

test("a slow earlier file import cannot replace the latest selected file", async () => {
  const first = deferred(), second = deferred();
  const file = element("oral-adenoma-file");
  file.files = [{ text: () => first.promise }]; file.emit("change");
  file.files = [{ text: () => second.promise }]; file.emit("change");
  second.resolve('{"TestGenus":100.0}'); await flush();
  first.resolve('{"TestGenus":90}'); await flush();
  assert.equal(element("oral-adenoma-json").value, '{"TestGenus":100.0}');
});

test("oral metrics show actual API intervals and omit absent or invalid intervals", async () => {
  await runAndResolve();
  assert.match(element("oral-adenoma-sensitivity").textContent, /95%.*47\.9%.*78\.5%/);
  assert.match(element("oral-adenoma-fpr").textContent, /95%.*1\.8%.*14\.1%/);
  assert.match(element("oral-adenoma-auc").textContent, /95%.*0\.8605.*0\.9701/);
  await runAndResolve(undefined, false);
  assert.doesNotMatch(element("oral-adenoma-auc").textContent, /95%|undefined|NaN/);
});

test("the oral UI does not offer saliva as a validated input type", async () => {
  const html = await readFile("templates/index.html", "utf8");
  const control = html.match(/<select id="oral-adenoma-sample-type">([\s\S]*?)<\/select>/)[1];
  assert.doesNotMatch(control, /value="saliva"/);
  assert.match(control, /value="buccal_swab"/);
});

function labelRecord(freshness) {
  return { input: "测试药物", drug_id: "test", display_name: "测试药物", rxcui: "1",
    source_freshness: freshness, label_identity: { effective_time: "20240925" },
    source: { dailymed_url: "https://dailymed.nlm.nih.gov/dailymed/" }, sections: {} };
}

test("label cards visibly expose source refresh and actual retrieval date", () => {
  api.renderMedicationLabelEvidence({ drug_knowledge: { label_lookup: { records: [labelRecord({
    refresh_due: true, retrieved_at: "2026-07-18T07:41:45+00:00",
  })] } } });
  const card = element("medication-label-list").children[0];
  const visibleText = card.children.filter((child) => child.tagName !== "DETAILS").map((child) => child.textContent).join(" ");
  assert.match(visibleText, /需复核/);
  assert.match(visibleText, /2026-07-18/);
  assert.doesNotMatch(visibleText, /药品已过期/);
});

test("a known DailyMed version discrepancy is visible next to the label", () => {
  api.renderMedicationLabelEvidence({ drug_knowledge: { label_lookup: { records: [labelRecord({
    refresh_due: true, dailymed_version_differs: true, dailymed_effective_time: "20260914",
    retrieved_at: "2026-10-01T16:59:53+00:00",
  })] } } });
  const text = element("medication-label-list").textContent;
  assert.match(text, /DailyMed.*版本.*不一致/);
  assert.match(text, /2026-09-14/);
});

test("degraded knowledge coverage is disclosed even after zero interaction matches", () => {
  api.renderDrugKnowledgeSummary({ drug_knowledge: {
    available: true, status: "degraded_knowledge_coverage",
    database: { load_provenance: { fallback_used: true, loaded_version: "v1" } },
    normalization: { input_count: 2, matched_count: 2 },
    interaction_screening: { interaction_screening_performed: true, match_count: 0 },
  } });
  const text = element("drug-knowledge-detail").textContent;
  assert.match(text, /降级.*v1|v1.*降级/);
  assert.match(text, /不能排除|不等于没有/);
});

test("missing freshness does not fabricate a fresh or expired source", () => {
  api.renderMedicationLabelEvidence({ drug_knowledge: { label_lookup: { records: [labelRecord(undefined)] } } });
  assert.doesNotMatch(element("medication-label-list").textContent, /已更新|已过期|NaN|undefined/);
});

const productUrl = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=test-product";

function descendantLinks(node) {
  return node.tagName === "A" ? [node] : (node.children ?? []).flatMap(descendantLinks);
}

test("label counts and mixed cards distinguish stored excerpts from DailyMed pointers", () => {
  const assessment = { drug_knowledge: {
    available: true, normalization: { input_count: 2, matched_count: 2 },
    label_lookup: {
      record_count: 2, offline_excerpt_count: 1, index_only_count: 1,
      records: [
        { ...labelRecord(), route_applicability: "outside_reviewed_routes",
          sections: { warnings: { label_zh: "警告", excerpt: "Official excerpt" } } },
        { ...labelRecord(), review_prompt: "核对实际剂型", route_applicability: "requires_route_confirmation",
          source: { source_id: "DAILYMED_INDEX_V3", dailymed_url: productUrl } },
      ],
    },
  } };
  api.renderDrugKnowledgeSummary(assessment);
  api.renderMedicationLabelEvidence(assessment);
  const detail = element("drug-knowledge-detail").textContent;
  assert.match(detail, /药品资料 2 条.*离线说明书摘录 1 条.*仅 DailyMed 索引 1 条/);
  assert.doesNotMatch(detail, /2 份说明书/);
  const [offline, indexed] = element("medication-label-list").children;
  assert.match(offline.textContent, /给药途径.*不符.*Official excerpt/);
  assert.match(indexed.textContent, /仅提供 DailyMed 产品索引.*未收录离线说明书原文/);
  assert.match(indexed.textContent, /给药途径待确认.*核对实际剂型/);
  assert.doesNotMatch(indexed.textContent, /openFDA|查看英文说明书原文|说明书中的一般用法/);
  assert.deepEqual(descendantLinks(indexed).map((link) => link.href), [productUrl]);
});

test("old count-only records never imply offline full text or a completed combination screen", () => {
  api.renderDrugKnowledgeSummary({ drug_knowledge: {
    available: true, normalization: { input_count: 1, matched_count: 1 },
    label_lookup: { record_count: 1 },
  } });
  assert.match(element("drug-knowledge-coverage").textContent, /仅登记一项/);
  const detail = element("drug-knowledge-detail").textContent;
  assert.match(detail, /药品资料 1 条/);
  assert.doesNotMatch(detail, /离线说明书|份说明书|至少填写两项|undefined|NaN/);
});

test("an index-backed review uses the dedicated DailyMed product link and the routine column", () => {
  const action = "请医生或药师核对监测安排。";
  const match = {
    rule_id: "index_rule", clinical_category: "monitoring_required",
    severity: "label_monitoring_review", requires_route_confirmation: true,
    action_zh: action, evidence: { source_id: "DAILYMED_INDEX_V3", url: productUrl },
    evidence_source_ids: ["DAILYMED_SPL_CURRENT"],
  };
  const card = {
    title: "给药途径待确认（需要监测规则）：甲 + 乙", category: "drug_interaction_alert",
    urgency: "routine", evidence_level: "dailymed_index_review", interaction_match: match,
    decision_basis: "依据：DailyMed 产品索引，未附离线说明书原文。",
    action_steps: ["先确认实际给药途径。", action], evidence_source_ids: match.evidence_source_ids,
  };
  const assessment = {
    evidence_sources: [{ source_id: "DAILYMED_SPL_CURRENT", url: "https://dailymed.nlm.nih.gov/" }],
    drug_knowledge: { available: true, normalization: { input_count: 2, matched_count: 2 },
      interaction_screening: { match_count: 1, matches: [match] } },
    plain_language_summary: { headline: "用药组合需复核", what_to_do_now: [action] },
  };
  api.renderRecommendations([card], assessment);
  api.renderDrugKnowledgeSummary(assessment);
  api.renderPlainLanguageSummary(assessment);
  assert.match(element("drug-knowledge-coverage").textContent, /需要监测 1 条/);
  assert.match(element("drug-knowledge-detail").textContent, /给药途径待确认.*DailyMed 索引/);
  assert.equal(element("pharmacy-now-list").textContent, action);
  assert.doesNotMatch(element("priority-recommendation-list").textContent, /需要监测/);
  const routine = element("routine-recommendation-list");
  assert.match(routine.textContent, /给药途径待确认.*后续核对.*DailyMed 产品索引.*核对监测安排/);
  assert.doesNotMatch(routine.textContent, /严重相互作用|共识|openFDA|优先处理/);
  const [link] = descendantLinks(routine);
  assert.equal(link.href, productUrl);
  assert.equal(link.rel, "noopener noreferrer");
});

test("an allergy match remains visible alongside distinct interaction categories and gaps", () => {
  api.renderDrugKnowledgeSummary({
    drug_knowledge: {
      available: true, normalization: { input_count: 4, matched_count: 3 },
      allergy_screening: { screening_status: "partial", match_count: 1 },
      interaction_screening: { match_count: 3, matches: [
        { clinical_category: "avoid_combination" }, { clinical_category: "context_dependent_review" },
        { clinical_category: "historical_consensus_review" },
      ] },
    },
    quality: {
      possible_duplicate_ingredients: [{ drug_id: "test" }],
      interaction_coverage: { pair_summary: "2/5 个组合有规则线索。", limitations: ["另有途径待确认。"] },
    },
  });
  assert.match(element("drug-knowledge-coverage").textContent, /1 项用药与过敏记录相符/);
  const detail = element("drug-knowledge-detail").textContent;
  assert.match(detail, /未能确认.*建议避免联用.*治疗情境.*ONC 历史共识/);
  assert.match(detail, /3\/4 项药名已识别.*可能重复登记待核对.*2\/5.*途径待确认/);
  assert.doesNotMatch(detail, /3 组需要优先|不需核对/);
});

test("raw V2 group membership without a pair rule is not a safety conclusion", () => {
  api.renderDrugKnowledgeSummary({ drug_knowledge: {
    available: true, normalization: { input_count: 2, matched_count: 2 },
    interaction_screening: { interaction_screening_performed: true, match_count: 0,
      screening_status: "completed_for_minimum_subset", pairs_with_applicable_rule_count: 0 },
  } });
  assert.match(element("drug-knowledge-coverage").textContent, /没有适用规则/);
  assert.match(element("drug-knowledge-detail").textContent, /2\/2.*不代表安全/);
});
