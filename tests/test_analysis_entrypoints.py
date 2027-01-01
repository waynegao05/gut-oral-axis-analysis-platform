from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

import cli_analysis
import clinical_workflow
import enhanced_app
from ai_engine.service import AIService
from config import settings
from src.analysis_input import AnalysisInputError, prepare_analysis_input
from src.pipeline import run_pipeline


def canonical(**clinical):
    return {
        "clinical": {"age": 62, "sex": "Female", **clinical},
        "microbes": {}, "metabolites": {},
    }


def raw(**sections):
    return {"demographics": {"age": 62, "sex": "Female"}, **sections}


def taxa(value):
    return raw(oral_microbiome={"taxa": value})


@pytest.fixture
def no_models(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected model initialization or scoring")

    monkeypatch.setattr("src.pipeline._get_model_bridge", forbidden)
    monkeypatch.setattr("src.pipeline.get_model_bridge", forbidden)
    monkeypatch.setattr("ai_engine.service.get_model_bridge", forbidden)
    monkeypatch.setattr("src.ac_icam_v8_bridge.get_ac_icam_v8_model_bridge", forbidden)
    monkeypatch.setattr("src.ac_icam_v8_bridge.ACICAMV8ModelBridge.__init__", forbidden)
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", True)


@pytest.fixture
def api(no_models):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ai_engine.api import create_app

    with TestClient(create_app(require_token=False, initialize_on_startup=False)) as client:
        yield client


@pytest.mark.parametrize("data,field", [
    (taxa(None), "oral_microbiome.taxa"),
    (taxa("not a panel"), "oral_microbiome.taxa"),
    (taxa([False]), "taxa[0]"),
    (taxa([{"taxon": False, "abundance": .2}]), "taxa[0]"),
    (taxa([{"name": "   ", "value": .2}]), "taxa[0]"),
    (taxa([{"name": "A"}]), "taxa[0]"),
    (taxa([{"taxon": "A", "value": True}]), "taxa[0]"),
    (taxa([{"name": "A", "value": -.1}]), "microbes.A"),
    (taxa([{"taxon": "A", "abundance": .1}, {"name": "A", "value": .2}]), "重复"),
    (taxa([{"name": "A", "value": 0}, {"node_name": " a ", "relative_abundance": .1}]), "重复"),
    (taxa({"A": 0, " a ": .3}), "重复"),
    (taxa([{"name": "A", "value": 0, "abundance": -.1}]), "taxa[0]"),
    (raw(oral_microbiome=[]), "oral_microbiome"),
    (raw(oncology={"stage": "2.5"}), "clinical.stage"),
    (raw(oncology={"path_m": True}), "path_m"),
    (raw(oncology={"tumor_morphology": "invalid"}), "clinical.tumor_morphology"),
    (raw(history={"smoking": True}), "history.smoking"),
    (raw(medication_context={"pregnancy": False}), "pregnancy"),
    (raw(metabolites={"scfa": -1}), "metabolites.scfa"),
    (raw(metadata={"task": "pharmacy", "current_medications": ["test -5 mg"]}), "current_medications"),
    ({**canonical(), "microbes": []}, "microbes"),
    ({**canonical(), "microbes": {"A": 0, " a ": .3}}, "重复"),
    ({**canonical(), "microbes": {"__proto__": .1}}, "不可用"),
    ({**canonical(), "microbes": {"A": False}}, "microbes.A"),
    ({**canonical(), "microbes": {"A": -.1}}, "microbes.A"),
    ({**canonical(), "metabolites": {"scfa": True}}, "metabolites.scfa"),
    ({**canonical(), "metadata": {"renal_impairment": True}}, "metadata.renal_impairment"),
    (canonical(age="NaN"), "clinical.age"),
    (canonical(age=10**400), "clinical.age"),
    (canonical(sex="not applicable"), "clinical.sex"),
    (canonical(stage=2.1), "clinical.stage"),
    (canonical(path_n=1.5), "clinical.path_n"),
    (canonical(path_t=True), "clinical.path_t"),
    (canonical(path_m=-1), "clinical.path_m"),
    (canonical(tumor_location="invalid"), "clinical.tumor_location"),
    ({**canonical(tumor_morphology="invalid"), "metadata": {"task": "pharmacy"}}, "clinical.tumor_morphology"),
    ({**canonical(), "oral_microbiome": {"taxa": "bad"}}, "oral_microbiome"),
    (canonical(age=5, sex="invalid", stage=-1), "clinical.age"),
])
def test_rejection_matches_before_loading_or_export(data, field, api, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(enhanced_app, "export_report", lambda _: pytest.fail("Unexpected export"))
    with pytest.raises(AnalysisInputError) as exc:
        run_pipeline(data)
    errors = exc.value.errors
    assert any(field in error for error in errors)
    web = enhanced_app.app.test_client()
    for route in ("standardize", "analyze"):
        response = web.post(f"/{route}", json=data)
        assert response.status_code == 400
        assert response.get_json() == {"ok": False, "errors": errors}
    for route in ("standardize", "analyze", "predict"):
        response = api.post(f"/api/v1/{route}", json=data)
        assert response.status_code == 400
        assert response.json()["error_code"] == "INVALID_INPUT"
        assert [item["message"] for item in response.json()["details"]] == errors

    source = tmp_path / "case.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "report.json"
    standardized = tmp_path / "standardized.json"
    for main, args in (
        (cli_analysis.main, ["--output-dir", str(tmp_path)]),
        (clinical_workflow.main, ["--output", str(output), "--standardized_output", str(standardized)]),
    ):
        with pytest.raises(SystemExit) as exit_error:
            main(["--input", str(source), *args])
        assert exit_error.value.code == 2
        stderr = capsys.readouterr().err
        assert all(message in stderr for message in errors)
        assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("body", ["{", "null", "[]"])
def test_flask_bad_json_still_has_json_error_contract(body):
    client = enhanced_app.app.test_client()
    for route in ("/standardize", "/analyze"):
        response = client.post(route, data=body, content_type="application/json")
        assert response.status_code == 400
        assert response.is_json and response.json["ok"] is False and response.json["errors"]


@pytest.mark.usefixtures("local_v8")
def test_raw_aliases_keep_the_locked_v8_result_and_real_m_zero():
    data = raw(
        demographics={"age": 62, "sex": "女"},
        oncology={
            "stage": 3, "path_t": 3, "path_n": 1, "path_m": 0,
            "tumor_location": "乙状结肠", "tumor_morphology": "腺癌",
        },
        metadata={"diagnosis_status": "confirmed_crc"},
    )
    report = run_pipeline(data)
    assert report["risk_result"]["risk_score"] == 63.41
    assert report["gnn_features"]["used_clinical_inputs"]["path_m"] == 0
    assert run_pipeline(prepare_analysis_input(data).payload)["risk_result"] == report["risk_result"]


def test_pharmacy_is_model_free_and_consistent_across_all_adapters(api, tmp_path, monkeypatch, capsys):
    data = raw(
        oral_microbiome={"taxa": [
            {"node_name": f" {name} ", "relative_abundance": value}
            for name, value in cli_analysis.DEFAULT_PAYLOAD["microbes"].items()
        ]},
        oncology={
            "stage": 3, "path_t": 3, "path_n": 1, "path_m": 0,
            "tumor_location": "sigmoid colon", "tumor_morphology": "腺癌",
        },
        clinical_context={"chief_complaint": "not in snapshot"},
        metadata={
            "task": "pharmacy", "diagnosis_status": "confirmed_crc", "sample_id": "TEST",
            "current_medications": ["ciprofloxacin 500 mg", "tizanidine 2 mg"],
            "drug_allergies": ["ciprofloxacin"], "renal_impairment": 1,
        },
    )
    original = deepcopy(data)
    report = run_pipeline(data)
    assert data == original
    assert report["risk_result"]["not_available_reason"] == "task_not_requested"
    assert report["general_risk_result"]["not_available_reason"] == "task_not_requested"
    assert report["inference_contract"]["eligibility"]["requested_task"] == "pharmacy"
    assert report["inference_contract"]["result"]["pfs_probability"] == {"36": None, "60": None}
    assert "artifact_source" not in report["gnn_features"]
    assert "artifact_declaration" not in report["inference_contract"]["input_contract"]
    assert report["pharmacy_assessment"]["summary"]["high_priority_interaction_match_count"] == 1
    assert report["pharmacy_assessment"]["inference_context"]["risk_source"] is None
    assert report["input_snapshot"]["microbes"] == cli_analysis.DEFAULT_PAYLOAD["microbes"]
    assert "chief_complaint" not in report["input_snapshot"]["metadata"]
    data["metadata"]["current_medications"].clear()
    assert report["input_snapshot"]["metadata"]["current_medications"] == original["metadata"]["current_medications"]

    exported = []
    monkeypatch.setattr(enhanced_app, "export_report", lambda value: exported.append(value) or "test.json")
    web = enhanced_app.app.test_client().post("/analyze", json=original)
    assert web.status_code == 200
    assert web.json["saved_to"] == "test.json"
    assert web.json["report"] == json.loads(json.dumps(exported[0]))
    local = api.post("/api/v1/analyze", json=original)
    assert local.status_code == 200
    assert "saved_to" not in local.json()
    assert not api.get("/api/v1/health").json()["model_loaded"]
    assert web.json["source_format"] == local.json()["source_format"] == "raw_standardized"
    assert web.json["standardized_payload"] == local.json()["standardized_payload"]

    source = tmp_path / "raw.json"
    source.write_text(json.dumps(original), encoding="utf-8-sig")
    cli_analysis.main(["--input", str(source), "--output-dir", str(tmp_path)])
    cli = json.loads(next(tmp_path.glob("report_*.json")).read_text(encoding="utf-8"))
    output = tmp_path / "clinical.json"
    standardized = tmp_path / "standardized.json"
    clinical_workflow.main(["--input", str(source), "--output", str(output),
                            "--standardized_output", str(standardized)])
    capsys.readouterr()
    clinical = json.loads(output.read_text(encoding="utf-8"))
    assert json.loads(standardized.read_text(encoding="utf-8")) == web.json["standardized_payload"]
    assert clinical["risk_assessment"] == report["risk_result"]
    assert clinical["pharmacological_assistance"] == report["recommendations"]
    reports = [web.json["report"], local.json()["report"], cli, clinical]
    assert len({r["analysis_id"] for r in [report, *reports]}) == 5
    for actual in reports:
        assert actual["analyzed_at"]
        for key in ("input_snapshot", "inference_contract", "general_risk_result", "pharmacy_assessment"):
            assert actual[key] == report[key]


def test_unavailable_optional_extension_reports_a_missing_artifact(monkeypatch):
    from ai_engine.service import ArtifactIntegrityError

    monkeypatch.setattr(settings, "ENABLE_INTERNAL_PAIRED_GNN", True)
    monkeypatch.setitem(sys.modules, "src.paired_gnn_bridge", None)
    with pytest.raises(ArtifactIntegrityError):
        AIService().paired_gnn_schema()


def test_export_failure_is_not_a_missing_pfs_model(monkeypatch, tmp_path):
    monkeypatch.setattr(enhanced_app, "AC_ICAM_V8_ARTIFACT_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(enhanced_app, "run_pipeline", lambda _: {})

    def missing_directory(_report):
        raise FileNotFoundError("private directory")

    monkeypatch.setattr(enhanced_app, "export_report", missing_directory)
    for task in ("pharmacy", "pfs"):
        response = enhanced_app.app.test_client().post(
            "/analyze", json={**canonical(), "metadata": {"task": task}},
        )
        assert response.status_code == 500
        assert "报告目录" in response.get_json()["errors"][0]
        assert "private directory" not in response.text


def test_explicit_pfs_without_weights_explains_the_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(enhanced_app, "AC_ICAM_V8_ARTIFACT_PATH", tmp_path / "missing.json")
    def missing(_request):
        raise FileNotFoundError("private path")

    monkeypatch.setattr(enhanced_app, "run_pipeline", missing)
    response = enhanced_app.app.test_client().post(
        "/analyze", json={**canonical(), "metadata": {"task": "pfs"}},
    )
    assert response.status_code == 503
    assert response.json["error_code"] == "MODEL_NOT_LOADED"
    assert "仅核对用药" in response.json["errors"][0]
    assert "private path" not in response.text
    assert "risk_result" not in response.json


def test_default_cli_example_is_runnable_without_inventing_a_diagnosis(tmp_path):
    process = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(Path(cli_analysis.__file__).resolve())],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60,
    )
    assert process.returncode == 0, process.stderr
    report = json.loads(next((tmp_path / "outputs").glob("report_*.json")).read_text(encoding="utf-8"))
    assert report["input_snapshot"]["clinical"]["sex"] == "Female"
    assert report["input_snapshot"]["metadata"]["task"] == "pharmacy"
    assert report["inference_contract"]["eligibility"]["diagnosis_status"] == "unknown"
    assert report["risk_result"]["prediction_available"] is False
