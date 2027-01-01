import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { build } from "esbuild";
import { runInThisContext } from "node:vm";

const bundle = await build({
  entryPoints: ["frontend/src/render/result.ts"],
  bundle: true,
  write: false,
  platform: "node",
  format: "cjs",
});
const compiledModule = { exports: {} };
runInThisContext(`(function(module, exports) { ${bundle.outputFiles[0].text}\n})`, {
  filename: "unified_render_test_bundle.cjs",
})(compiledModule, compiledModule.exports);
const { renderResult } = compiledModule.exports;

class Element {
  textContent = "";
  innerHTML = "";
  className = "";
  children = [];
  get childNodes() { return this.children; }
  style = {};
  classList = { add() {}, toggle() {} };
  appendChild(child) { this.children.push(child); }
  setAttribute() {}
}

const elements = new Map();
beforeEach(() => {
  elements.clear();
  globalThis.HTMLElement = Element;
  globalThis.document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    createElement() { return new Element(); },
  };
});

function unavailable(reason) {
  return {
    endpoint: "PFS", prediction_available: false, risk_score: null,
    risk_percentile: null, not_available_reason: reason,
    pfs_probability: { "36": null, "60": null },
  };
}

test("disabled synthetic index does not hide the missing PFS explanation", () => {
  renderResult({
    risk_result: unavailable("missing_oncology_fields"),
    general_risk_result: {
      endpoint: "research_risk_index", prediction_available: false,
      not_available_reason: "synthetic_research_disabled",
    },
  });
  assert.equal(elements.get("risk-score").textContent, "--");
  assert.equal(elements.get("risk-kicker").textContent, "未提供完整肿瘤病理资料");
  assert.match(elements.get("v8-model-variant").textContent, /默认关闭/);
  assert.equal(elements.get("pfs-probability-36").textContent, "--");
});

test("no confirmed CRC is not rendered as health or an out-of-range input error", () => {
  renderResult({ risk_result: unavailable("diagnosis_not_confirmed") });
  assert.equal(elements.get("risk-score").textContent, "--");
  assert.equal(elements.get("risk-kicker").textContent, "当前诊断状态不适用 PFS 模型");
  assert.match(elements.get("risk-level").textContent, /不代表健康或排除癌症/);
});

test("pharmacy-only task keeps probabilities absent", () => {
  renderResult({
    risk_result: unavailable("task_not_requested"),
    general_risk_result: { not_available_reason: "task_not_requested" },
  });
  assert.equal(elements.get("risk-kicker").textContent, "本次仅进行药学核对");
  assert.equal(elements.get("pfs-probability-60").textContent, "--");
  assert.equal(elements.get("clinical-report-title").textContent, "用药安全核对报告");
});

test("legacy PFS results display the implicit diagnosis assumption", () => {
  renderResult({ risk_result: {
    endpoint: "PFS", prediction_available: true,
    model_variant: "clinical_core", risk_percentile: 63.41, risk_level: "medium",
    pfs_probability: { "36": 0.723103, "60": 0.692087 },
    intended_use: "Research PFS",
    inference_contract: { eligibility: { assumption: "legacy_complete_pathology_assumed_confirmed_crc" } },
  } });
  assert.equal(elements.get("risk-score").textContent, "63.41%");
  assert.equal(elements.get("pfs-probability-36").textContent, "72.3%");
  assert.match(elements.get("clinical-report-title").textContent, /生存预后/);
  assert.match(elements.get("v8-model-scope").textContent, /假定已确诊/);
});

test("explicitly enabled legacy research ranks retain their display", () => {
  renderResult({
    risk_result: unavailable("missing_oncology_fields"),
    general_risk_result: {
      endpoint: "research_risk_index", prediction_available: true,
      risk_percentile: 72.5, risk_level: "high",
    },
  });
  assert.equal(elements.get("risk-score").textContent, "72.50%");
  assert.equal(elements.get("risk-level").textContent, "较高参考位置");
  assert.equal(elements.get("pfs-probability-36").textContent, "--");
});
