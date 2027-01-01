import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { build } from "esbuild";
import { runInThisContext } from "node:vm";

const template = readFileSync(new URL("../templates/index.html", import.meta.url), "utf8");
const formBundle = await build({ stdin: { contents:
  'export {populateForm} from "./frontend/src/form/fill"; export {buildCanonicalPayloadFromForm} from "./frontend/src/form/read"; export {CANONICAL_EXAMPLE, RAW_CLINICAL_EXAMPLE} from "./frontend/src/examples";',
  resolveDir: process.cwd(), loader: "ts" }, bundle: true, write: false, platform: "node", format: "cjs" });
const formModule = { exports: {} };
runInThisContext(`(function(module, exports) { ${formBundle.outputFiles[0].text}\n})`)(formModule, formModule.exports);
const { populateForm, buildCanonicalPayloadFromForm, CANONICAL_EXAMPLE, RAW_CLINICAL_EXAMPLE } = formModule.exports;
const empty = { clinical: {}, microbes: {}, metabolites: {}, metadata: {} };
const clinical = { age: 45, sex: "Female" };

function formElements() {
  class Field {
    children = [];
    get value() { return this.stored ?? ""; }
    set value(raw) { this.stored = String(raw); }
    checkValidity() { return true; }
    addEventListener() {}
    appendChild(child) { this.children.push(child); }
    replaceChildren(...children) { this.children = children; }
    querySelectorAll(selector) { return this.children.filter((child) => "." + child.className === selector); }
    querySelector(selector) { return this.querySelectorAll(selector)[0]; }
  }
  // Like a browser, reject select values absent from the rendered option list.
  class Select extends Field {
    constructor(html) {
      super();
      this.options = Array.from(html.matchAll(/<option value="([^"]*)"([^>]*)>/g), ([, value, attrs]) => ({
        value, dataset: { aliases: attrs.match(/data-aliases="([^"]*)"/)?.[1] },
      }));
      this.value = this.options[0].value;
    }
    get value() { return super.value; }
    set value(raw) { super.value = this.options.some((o) => o.value === String(raw)) ? raw : ""; }
  }
  globalThis.HTMLElement = globalThis.HTMLInputElement = globalThis.HTMLTextAreaElement = Field;
  globalThis.HTMLSelectElement = Select;
  const fields = new Map();
  for (const [, id] of template.matchAll(/<(?:input|textarea|div)\b[^>]*\bid="([^"]+)"/g)) {
    fields.set(id, new Field());
  }
  for (const [, id, options] of template.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
    fields.set(id, new Select(options));
  }
  globalThis.document = { getElementById: (id) => fields.get(id), createElement: () => new Field() };
  return fields;
}

test("new form is blank, requires age and sex, and does not invent history or context", () => {
  const fields = formElements();
  for (const id of ["new-record", "reset-form", "load-canonical-example", "load-raw-example"]) {
    assert.equal(template.match(new RegExp('<button[^>]*id="' + id + '"', "g"))?.length, 1);
  }
  for (const id of ["clinical-smoking", "clinical-family-history", "metadata-diagnosis-status", "metadata-suspected-condition"]) {
    assert.equal(fields.get(id).value, "");
  }
  populateForm(empty);
  assert.throws(buildCanonicalPayloadFromForm, /年龄/);
  fields.get("clinical-age").value = clinical.age;
  assert.throws(buildCanonicalPayloadFromForm, /生物学性别/);
  fields.get("clinical-sex").value = clinical.sex;
  assert.deepEqual(buildCanonicalPayloadFromForm(), { ...empty, clinical });
});

test("follow-up, screening and other contexts never supply a diagnosis, even with complete pathology", () => {
  const fields = formElements();
  populateForm({ ...CANONICAL_EXAMPLE, metadata: { suspected_condition: "colorectal_cancer_followup" } });
  for (const condition of ["colorectal_cancer_followup", "gut_risk_screening", "irritable_bowel_syndrome"]) {
    fields.get("metadata-suspected-condition").value = condition;
    assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { suspected_condition: condition });
  }
  fields.get("metadata-diagnosis-status").value = "confirmed_crc";
  fields.get("metadata-suspected-condition").value = "";
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { diagnosis_status: "confirmed_crc" });
  fields.get("metadata-diagnosis-status").value = "";
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, {});
});

test("pharmacy task and all explicit diagnoses survive scenario edits without inferring a scenario", () => {
  const fields = formElements();
  for (const diagnosis_status of ["unknown", "confirmed_no_crc", "no_known_crc", "suspected_crc", "confirmed_crc"]) {
    const metadata = { task: "pharmacy", diagnosis_status };
    populateForm({ clinical, metadata });
    assert.deepEqual(buildCanonicalPayloadFromForm().metadata, metadata);
    for (const suspected_condition of ["colorectal_cancer_followup", "gut_risk_screening"]) {
      fields.get("metadata-suspected-condition").value = suspected_condition;
      assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { ...metadata, suspected_condition });
    }
    fields.get("metadata-diagnosis-status").value = "";
    assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { task: "pharmacy", suspected_condition: "gut_risk_screening" });
  }
});

test("canonical example round-trips through the real fill/read functions", () => {
  formElements();
  populateForm(CANONICAL_EXAMPLE);
  assert.deepEqual(buildCanonicalPayloadFromForm(), CANONICAL_EXAMPLE);
});

test("form round-trip preserves pharmacy-only and explicit unknown diagnosis", () => {
  formElements();
  const payload = structuredClone(CANONICAL_EXAMPLE);
  payload.metadata.task = "pharmacy";
  payload.metadata.diagnosis_status = "unknown";
  populateForm(payload);
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, payload.metadata);
});

test("clearing M does not silently recreate M0 during submission", () => {
  const fields = formElements();
  populateForm(CANONICAL_EXAMPLE);
  fields.get("clinical-path-m").value = "";
  const payload = buildCanonicalPayloadFromForm();
  assert.equal("path_m" in payload.clinical, false);
  assert.equal(payload.metadata.diagnosis_status, "confirmed_crc");
});

test("standardized raw example retains sample, complaint and the submitted sex when unchanged", () => {
  const fields = formElements();
  const raw = RAW_CLINICAL_EXAMPLE;
  const metadata = {
    sample_id: raw.sample_id, sex: raw.demographics.sex, ...raw.clinical_context, ...raw.metadata,
    current_medications: raw.medication_context.current_medications,
    drug_allergies: raw.medication_context.drug_allergies,
    recent_antibiotics: 0, recent_probiotics: 1, renal_impairment: 0, hepatic_impairment: 0, pregnancy: 0,
  };
  const payload = {
    clinical: { ...raw.demographics, ...raw.oncology, smoking: 1, family_history: 1 },
    microbes: Object.fromEntries(raw.oral_microbiome.taxa.map(({ taxon, abundance }) => [taxon, abundance])),
    metabolites: raw.metabolites, metadata,
  };
  populateForm(payload);
  assert.equal(fields.get("clinical-sex").value, "Female");
  assert.deepEqual(buildCanonicalPayloadFromForm(), { ...payload, clinical: { ...payload.clinical, sex: "Female" } });
  fields.get("clinical-sex").value = "Male";
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { ...metadata, sex: "Male" });
  assert.equal(payload.metadata.sex, "female");
});

test("recognized categorical aliases normalize; observed zeroes remain different from missing values", () => {
  formElements();
  populateForm({
    clinical: {
      age: 50, sex: " f ", stage: "III", path_t: "T3", path_n: "0.0", path_m: "M0",
      tumor_location: "Sigmoid Colon", tumor_morphology: "mucinous adenocarcinoma",
      smoking: "never", family_history: "positive",
    },
    metadata: { suspected_condition: "IBS", recent_antibiotics: false },
  });
  assert.deepEqual(buildCanonicalPayloadFromForm(), {
    ...empty,
    clinical: {
      age: 50, sex: "Female", stage: 3, path_t: 3, path_n: 0, path_m: 0,
      tumor_location: "Colon Sigmoideum", tumor_morphology: "Mucineus Adenocarcinoma",
      smoking: 0, family_history: 1,
    },
    metadata: { suspected_condition: "irritable_bowel_syndrome", recent_antibiotics: 0 },
  });
  for (const sex of ["男", "M", "male"]) {
    populateForm({ clinical: { age: 45, sex, tumor_location: "盲肠", tumor_morphology: "腺癌", path_m: "MX" } });
    assert.deepEqual(buildCanonicalPayloadFromForm().clinical, {
      age: 45, sex: "Male", tumor_location: "Ceceum", tumor_morphology: "Adenocarcinoma",
    });
  }
});

test("blank lists, separators, explicit absence and named items remain distinct", () => {
  const fields = formElements();
  const medication = fields.get("metadata-current-medications");
  const allergies = fields.get("metadata-drug-allergies");
  for (const missing of [undefined, null, "  ", "、，\n；;, ", [" ", "、"]]) {
    populateForm({ clinical, metadata: { current_medications: missing, drug_allergies: missing } });
    assert.deepEqual(buildCanonicalPayloadFromForm().metadata, {});
  }
  populateForm({ clinical, metadata: { current_medications: [], drug_allergies: [] } });
  assert.equal(medication.value, "无");
  assert.equal(allergies.value, "无");
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { current_medications: [], drug_allergies: [] });
  medication.value = " A、B， C;D；E\n F,  ";
  allergies.value = "青霉素、磺胺";
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, {
    current_medications: ["A", "B", "C", "D", "E", "F"], drug_allergies: ["青霉素", "磺胺"],
  });
  medication.value = "、，\n；;, ";
  allergies.value = " NONE ";
  assert.deepEqual(buildCanonicalPayloadFromForm().metadata, { drug_allergies: [] });
});

test("another patient, the standard example and a blank record replace all prior state", () => {
  const fields = formElements();
  const first = {
    ...CANONICAL_EXAMPLE, microbes: { ...CANONICAL_EXAMPLE.microbes, Extra: 0.1 },
    metadata: {
      ...CANONICAL_EXAMPLE.metadata, task: "pharmacy", sample_id: "A", chief_complaint: "first",
      sex: "female", current_medications: ["A"], drug_allergies: ["B"],
    },
  };
  const second = { ...empty, clinical, metadata: { sample_id: "B" } };
  for (const next of [second, CANONICAL_EXAMPLE, empty]) {
    populateForm(first);
    assert.deepEqual(buildCanonicalPayloadFromForm(), first);
    populateForm(next);
    assert.equal(fields.get("extra-microbe-rows").children.length, 0);
    if (next === empty) {
      for (const [id, field] of fields) {
        if (/^(clinical|metadata|microbe|metabolite)-/.test(id)) assert.equal(field.value, "", id);
      }
      fields.get("clinical-age").value = clinical.age;
      fields.get("clinical-sex").value = clinical.sex;
    }
    assert.deepEqual(buildCanonicalPayloadFromForm(), next === empty ? { ...empty, clinical } : next);
  }
});

test("unrepresentable imports leave the previous display intact and block stale submission until a successful fill", () => {
  const fields = formElements();
  const first = { clinical, microbes: { Extra: 0.2 }, metadata: { task: "pharmacy", sample_id: "A" } };
  for (const [path, value] of [
    ["clinical.sex", "other"], ["clinical.stage", 9], ["clinical.path_m", true],
    ["clinical.tumor_location", "other"], ["clinical.tumor_morphology", "other"],
    ["clinical.bmi", "bad"], ["clinical.unmapped", 1], ["metabolites.unmapped", 1],
    ["metadata.diagnosis_status", "yes"], ["metadata.suspected_condition", "other"],
    ["metadata.current_medications", {}], ["metadata.drug_allergies", [null]], ["metadata.pregnancy", 2],
  ]) {
    populateForm(first);
    const second = structuredClone(CANONICAL_EXAMPLE);
    second.metadata.sample_id = "B";
    const [section, key] = path.split(".");
    second[section][key] = value;
    assert.throws(() => populateForm(second), (error) => error.message.includes(path), path);
    assert.equal(fields.get("clinical-age").value, "45");
    assert.equal(fields.get("metadata-diagnosis-status").value, "");
    assert.equal(fields.get("extra-microbe-rows").children.length, 1);
    assert.throws(buildCanonicalPayloadFromForm, /重新导入/);
    populateForm({ clinical, metadata: { sample_id: "C" } });
    assert.deepEqual(buildCanonicalPayloadFromForm(), { ...empty, clinical, metadata: { sample_id: "C" } });
  }
});
