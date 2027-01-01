"""Offline Chromium regression: actual HTML, JS, Flask handlers and synthetic inputs."""

import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import enhanced_app as web

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as runtime:
        if not Path(runtime.chromium.executable_path).exists():
            pytest.skip("Chromium is not installed")
        instance = runtime.chromium.launch(headless=True)
        yield instance
        instance.close()


@pytest.fixture()
def ui(browser, monkeypatch):
    monkeypatch.setattr(web, "export_report", lambda _: "test-in-memory.json")
    client = web.app.test_client()
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    page.set_default_timeout(6000)
    errors, sent = [], []

    def serve(route):
        request = route.request
        url = urlsplit(request.url)
        if url.netloc != "127.0.0.1:8765":
            return route.abort()
        if request.method == "POST":
            if url.path == "/analyze":
                sent.append(request.post_data_json)
            response = client.post(url.path, json=request.post_data_json)
        else:
            response = client.get(url.path)
        route.fulfill(status=response.status_code, content_type=response.content_type, body=response.data)

    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("**/*", serve)
    page.goto("http://127.0.0.1:8765/")
    page.click("#task-pfs")
    yield page, sent
    page.close()
    assert not errors


def analyze(page):
    page.click("#analyze-form")
    pw.expect(page.locator("#import-status")).to_contain_text("分析完成")
    return json.loads(page.text_content("#result-json"))


def test_external_install_without_models_has_medication_review(ui, monkeypatch, tmp_path):
    page, sent = ui
    monkeypatch.setattr(web, "AC_ICAM_V8_ARTIFACT_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(web.oral_axis_service, "oral_axis_schema", lambda: {"available": False})
    page.reload()
    pw.expect(page.locator("#axis-task-status")).to_have_text("本地研究推理包未就绪")
    pw.expect(page.locator("#pfs-unavailable")).to_be_visible()
    pw.expect(page.locator("#analyze-form")).to_have_text("仅核对用药")
    page.click("#load-canonical-example")
    report = analyze(page)
    assert sent[-1]["metadata"]["task"] == "pharmacy"
    assert report["risk_result"]["pfs_probability"] == {"36": None, "60": None}
    assert report["pharmacy_assessment"]["drug_knowledge"]["available"]
    assert page.text_content("#clinical-report-title") == "用药安全核对报告"
    page.click("#task-axis")
    pw.expect(page.locator("#axis-unavailable")).to_be_visible()
    pw.expect(page.locator("#axis-result")).to_be_hidden()


def test_independent_oral_and_paired_research_in_browser(ui, monkeypatch):
    from config import settings
    from src.oral_adenoma_bridge import get_oral_adenoma_bridge
    if not settings.PAIRED_GNN_ARTIFACT_PATH.is_file():
        pytest.skip("Private research model is not installed")
    page, sent = ui
    monkeypatch.setattr(web, "ENABLE_INTERNAL_ORAL_ADENOMA", True)
    monkeypatch.setattr(web, "ENABLE_INTERNAL_PAIRED_GNN", True)
    page.reload()
    page.click("#task-pfs")
    page.click("#load-raw-example")
    page.click("#standardize-json")
    pw.expect(page.locator("#import-status")).to_contain_text("已成功标准化")
    report = analyze(page)
    oral = get_oral_adenoma_bridge()
    page.fill("#oral-adenoma-json", json.dumps({name: 100 / len(oral.taxonomies) for name in oral.taxonomies}))
    page.click("#run-oral-adenoma")
    pw.expect(page.locator("#oral-adenoma-result")).to_be_visible()
    pw.expect(page.locator("#oral-adenoma-robustness")).to_contain_text("0.5735")
    pw.expect(page.locator("#oral-adenoma-boundary")).to_contain_text("≤5 mm")
    page.click("#paired-gnn-panel summary")
    with page.expect_download() as template:
        page.click("#download-paired-template")
    paired = json.loads(template.value.path().read_bytes())
    for i, site in enumerate(("oral", "gut")):
        paired[site]["subject_key"] = "nonpatient_demo_123"
        for j, row in enumerate(paired[site]["abundances"]):
            assert row[1] is None
            row[1] = float(j == i)
    page.set_input_files("#paired-gnn-file", {
        "name": "test-only.json", "mimeType": "application/json", "buffer": json.dumps(paired).encode(),
    })
    pw.expect(page.locator("#paired-gnn-status")).to_contain_text("已载入")
    page.click("#run-paired-gnn")
    pw.expect(page.locator("#paired-gnn-result")).to_be_visible()
    pw.expect(page.locator("#paired-gnn-evidence")).to_contain_text("0.6601")
    pw.expect(page.locator("#paired-gnn-base")).to_contain_text("5/5")
    with page.expect_download() as download:
        page.click("#download-paired-result")
    result = json.loads(download.value.path().read_bytes())
    assert len(result["members"]) == 5 and "nonpatient_demo_123" not in json.dumps(result)
    assert json.loads(page.text_content("#result-json")) == report and len(sent) == 1
    paired["oral"]["subject_key"] = "different"
    page.fill("#paired-gnn-json", json.dumps(paired))
    pw.expect(page.locator("#paired-gnn-result")).to_be_hidden()
    page.click("#run-paired-gnn")
    pw.expect(page.locator("#paired-gnn-status")).to_contain_text("编号不一致")
    page.click("#new-record")
    assert not page.input_value("#paired-gnn-json") and not page.input_value("#oral-adenoma-json")
    pw.expect(page.locator("#oral-adenoma-result")).to_be_hidden()
    pw.expect(page.locator("#paired-gnn-result")).to_be_hidden()


def apply_json(page, payload):
    page.locator(".json-drawer").evaluate("(el) => el.open = true")
    page.fill("#json-payload", json.dumps(payload))
    page.click("#standardize-json")
    pw.expect(page.locator("#import-status")).to_contain_text("已成功标准化")


@pytest.mark.usefixtures("local_v8")
def test_blank_slate_and_clinical_example(ui):
    page, sent = ui
    assert page.input_value("#clinical-age") == ""
    assert page.input_value("#clinical-sex") == ""
    assert page.input_value("#clinical-stage") == ""
    page.click("#load-raw-example")
    page.click("#standardize-json")
    pw.expect(page.locator("#import-status")).to_contain_text("已成功标准化")
    assert page.input_value("#clinical-sex") == "Female"
    assert analyze(page)["risk_result"]["prediction_available"] is True
    assert sent[-1]["metadata"]["sample_id"] == "DEMO-001"
    page.click("#new-record")
    assert page.input_value("#clinical-age") == ""
    assert page.input_value("#metadata-current-medications") == ""
    assert page.input_value("#json-payload") == ""
    assert "DEMO-001" not in page.locator("body").text_content()


def test_pharmacy_product_index_and_label_link_are_distinct_in_real_ui(ui):
    page, _ = ui
    apply_json(page, {
        "clinical": {"age": 52, "sex": "Female"}, "microbes": {}, "metabolites": {},
        "metadata": {"task": "pharmacy", "current_medications": ["咪康唑颊黏膜片", "华法林口服"],
                     "drug_allergies": []},
    })
    payload = analyze(page)
    assert payload["report"]["input_snapshot"]["metadata"]["task"] == "pharmacy"
    assert not payload["risk_result"]["prediction_available"]
    assert "DailyMed" in page.text_content("#drug-knowledge-detail")
    assert "索引" in page.locator(".label-evidence-item").first.text_content()
    assert "dc2427ff-e566-4b48-b289-9e51c011250a" in page.locator(
        ".label-evidence-item").first.locator("a").first.get_attribute("href")
    assert page.locator(".label-evidence-item").first.locator("a").count() == 1
    assert "抗凝作用" in page.locator("#result-json").text_content()


@pytest.mark.usefixtures("local_v8")
def test_import_does_not_infer_diagnosis_and_new_input_clears_previous_result(ui):
    page, sent = ui
    page.click("#load-canonical-example")
    first = analyze(page)
    assert first["risk_result"]["prediction_available"] is True
    first_id = first["report"]["analysis_id"]
    page.emulate_media(media="print")
    assert not page.locator("#clinical-age").is_visible()
    assert page.locator(".analysis-print").is_visible()
    assert first_id in page.inner_text(".analysis-print")
    assert not page.locator("#result-json").is_visible()
    page.emulate_media(media="screen")
    record = json.loads(page.input_value("#json-payload"))
    del record["metadata"]["diagnosis_status"]
    apply_json(page, record)
    assert page.text_content("#risk-score") == "--"
    assert page.text_content("#pfs-probability-36") == "--"
    assert not page.locator(".analysis-print").count()
    assert first_id not in page.locator("body").text_content()
    assert analyze(page)["risk_result"]["prediction_available"] is False
    assert sent[-1]["metadata"].get("diagnosis_status") != "confirmed_crc"
    apply_json(page, {"clinical": {"age": 23, "sex": "Male"}, "microbes": {}, "metabolites": {}})
    analyze(page)
    assert sent[-1]["clinical"].get("smoking") is None
    assert sent[-1]["clinical"].get("family_history") is None
    page.click("#form-tab-clinical")
    page.fill("#clinical-age", "24")
    assert not page.locator(".analysis-print").count()
    assert page.locator("#desktop-export-pdf").is_disabled()


def test_failed_import_and_late_analysis_never_restore_old_results(ui):
    page, sent = ui
    page.click("#load-canonical-example")
    analyze(page)
    page.locator(".json-drawer").evaluate("(el) => el.open = true")
    page.fill("#json-payload", "{broken")
    page.click("#standardize-json")
    page.click("#analyze-form")
    assert len(sent) == 1
    assert page.text_content("#risk-score") == "--"
    assert page.locator("#desktop-print").is_disabled()
    page.click("#reset-form")
    pending = []
    page.route("**/analyze", lambda route: pending.append(route), times=1)
    page.click("#analyze-form")
    pw.expect(page.locator("#analyze-form")).to_be_disabled()
    page.click("#new-record")
    apply_json(page, {"clinical": {"age": 24, "sex": "Male"}, "microbes": {}, "metabolites": {}})
    fresh = analyze(page)["report"]["analysis_id"]
    with page.expect_response("**/analyze"):
        pending[0].fallback()
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert json.loads(page.text_content("#result-json"))["report"]["analysis_id"] == fresh
    assert page.text_content("#risk-score") == "--"


def test_allergy_matching_and_unresolved_name_remain_visible(ui):
    page, _ = ui
    page.click("#load-canonical-example")
    page.click("#form-tab-medication")
    page.fill("#metadata-current-medications", "华法林口服")
    page.fill("#metadata-drug-allergies", "华法林、阿司匹林、待核实的名称")
    result = analyze(page)
    check = result["pharmacy_assessment"]["drug_knowledge"]["allergy_screening"]
    assert check["screening_status"] == "partial"
    assert check["match_count"] == 1
    assert "过敏" in page.text_content("#drug-knowledge-coverage")
    assert "未能确认" in page.text_content("#drug-knowledge-detail")


def test_actual_pdf_excludes_editable_input_and_superseded_snapshot(ui):
    fitz = pytest.importorskip("fitz")
    page, _ = ui
    page.click("#load-canonical-example")
    first_id = analyze(page)["report"]["analysis_id"]
    apply_json(page, {
        "clinical": {"age": 62, "sex": "Male"}, "microbes": {}, "metabolites": {},
        "metadata": {"sample_id": "DEMO-NEW", "chief_complaint": "DO-NOT-PRINT-PRIVATE-NOTE"},
    })
    current = analyze(page)["report"]["analysis_id"]
    with fitz.open(stream=page.pdf(format="A4"), filetype="pdf") as doc:
        text = "".join(sheet.get_text() for sheet in doc)
    assert first_id not in text
    assert current in text and "DEMO-NEW" in text
    assert "DO-NOT-PRINT-PRIVATE-NOTE" not in text
    assert "current_medications" not in text
