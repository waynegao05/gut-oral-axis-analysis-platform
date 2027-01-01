from __future__ import annotations

import copy
import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from ai_engine.errors import InvalidInputError
from ai_engine.service import AIService, _load_model_for_backend
from config import settings
from src.ac_icam_v8_bridge import get_ac_icam_v8_model_bridge
from src.model_registry import model_registry, parse_inference_request
from src.pipeline import run_pipeline


CLINICAL = {
    "age": 62, "sex": "Female", "stage": 3, "path_t": 3, "path_n": 1,
    "path_m": 0, "tumor_location": "Colon Sigmoideum",
    "tumor_morphology": "Adenocarcinoma",
}
MICROBES = {
    "Fusobacterium": 0.18, "Porphyromonas": 0.15, "Prevotella": 0.10,
    "Streptococcus": 0.09, "Lactobacillus": 0.02,
}


@pytest.fixture(autouse=True)
def forbid_synthetic_model(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", False)
    monkeypatch.setitem(sys.modules, "src.temporal_topology_bridge", SimpleNamespace(
        get_temporal_topology_model_bridge=lambda: pytest.fail("Synthetic model was loaded"),
    ))


def payload(clinical=None, metadata=None):
    return {
        "microbes": dict(MICROBES),
        "clinical": dict(CLINICAL if clinical is None else clinical),
        "metabolites": {},
        "metadata": dict(metadata or {}),
    }


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("true", False), ("1", True)])
def test_research_flag_requires_explicit_one(monkeypatch, value, expected):
    monkeypatch.delenv("GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX", raising=False)
    if value is not None:
        monkeypatch.setenv("GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX", value)
    spec = importlib.util.spec_from_file_location("settings_flag_test", settings.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ENABLE_SYNTHETIC_RESEARCH_INDEX is expected


@pytest.mark.parametrize("field", ["diagnosis_status", "task"])
@pytest.mark.parametrize("value", [None, "", "bad_status", True, 1, [], {}])
def test_invalid_routing_controls_rejected_before_scoring(field, value):
    metadata = {field: value}
    with pytest.raises(ValueError, match=rf"metadata\.{field}"):
        parse_inference_request(metadata)
    with pytest.raises(ValueError, match=rf"metadata\.{field}"):
        run_pipeline(payload(metadata=metadata))
    with pytest.raises(InvalidInputError):
        AIService(model_loader=lambda: pytest.fail("Model initialized for invalid input")).analyze(
            payload(metadata=metadata),
        )


@pytest.mark.parametrize("section", [None, "clinical"])
def test_misplaced_diagnosis_cannot_disappear_in_preprocessing(section):
    data = payload()
    target = data if section is None else data[section]
    target["diagnosis_status"] = "no_known_crc"
    with pytest.raises(ValueError, match=r"metadata\.diagnosis_status"):
        run_pipeline(data)


@pytest.mark.parametrize("m", [False, True])
def test_boolean_m_cannot_become_an_observed_stage_in_preprocessing(m):
    data = payload(
        clinical={**CLINICAL, "path_m": m}, metadata={"diagnosis_status": "confirmed_crc"},
    )
    with pytest.raises(ValueError, match=r"clinical\.path_m"):
        run_pipeline(data)


@pytest.mark.parametrize("diagnosis", ["no_known_crc", "confirmed_no_crc", "unknown", "suspected_crc"])
@pytest.mark.usefixtures("local_v8")
def test_complete_pathology_is_not_diagnosis_confirmation(diagnosis, monkeypatch):
    bridge = get_ac_icam_v8_model_bridge()
    monkeypatch.setattr(bridge, "_score_member", lambda *args: pytest.fail("PFS was calculated"))
    report = run_pipeline(payload(metadata={"diagnosis_status": diagnosis}))
    risk = report["risk_result"]
    assert risk["prediction_available"] is False
    assert risk["not_available_reason"] == "diagnosis_not_confirmed"
    assert risk["risk_score"] is None
    assert risk["pfs_probability"] == risk["progression_probability"] == {"36": None, "60": None}
    assert report["inference_contract"] == risk["inference_contract"]
    eligibility = report["inference_contract"]["eligibility"]
    assert eligibility["diagnosis_status"] == diagnosis
    assert eligibility["assumption"] is None
    assert eligibility["eligible"] is False


@pytest.mark.usefixtures("local_v8")
def test_missing_pathology_is_unknown_not_healthy_and_has_no_synthetic_rank():
    report = run_pipeline(payload(clinical={"age": 62, "sex": "Female"}))
    risk = report["risk_result"]
    assert risk["risk_score"] is None
    assert risk["not_available_reason"] == "missing_oncology_fields"
    eligibility = report["inference_contract"]["eligibility"]
    assert eligibility["diagnosis_status"] == "unknown"
    assert eligibility["diagnosis_source"] == "not_provided"
    assert eligibility["missing_pathology_implies_healthy"] is False
    assert eligibility["assumption"] is None
    assert report["general_risk_result"]["not_available_reason"] == "synthetic_research_disabled"
    assert report["general_risk_result"]["risk_score"] is None


@pytest.mark.parametrize("icr,expected", [
    (None, (63.41, 0.260397, {"36": 0.723103, "60": 0.692087}, {"36": 0.276897, "60": 0.307913})),
    (7.1, (62.2, 0.206435, {"36": 0.723856, "60": 0.69287}, {"36": 0.276144, "60": 0.30713})),
])
@pytest.mark.usefixtures("local_v8")
def test_locked_v8_numeric_parity_for_confirmed_crc(icr, expected):
    data = payload(metadata={"diagnosis_status": "confirmed_crc"})
    if icr is not None:
        data["clinical"]["icr_score"] = icr
    auto = run_pipeline(data)
    data["metadata"] = {"diagnosis_status": "confirmed_crc", "task": "pfs"}
    explicit = run_pipeline(data)
    risk = auto["risk_result"]
    percentile, raw, pfs, progression = expected
    assert risk["risk_score"] == risk["risk_percentile"] == percentile
    assert risk["raw_model_risk"] == raw
    assert risk["pfs_probability"] == pfs
    assert risk["progression_probability"] == progression
    assert risk["risk_level"] == "medium"
    assert risk["ensemble_size"] == 5
    assert {k: v for k, v in risk.items() if k != "inference_contract"} == {
        k: v for k, v in explicit["risk_result"].items() if k != "inference_contract"
    }
    contract = auto["inference_contract"]
    assert contract["eligibility"]["assumption"] is None
    assert explicit["inference_contract"]["eligibility"]["assumption"] is None
    assert contract["model_variant"] == ("clinical_core" if icr is None else "clinical_icr")
    assert contract["units"]["risk_score"] == "reference_percentile_0_100"
    assert contract["units"]["pfs_probability"] == "probability_0_1"
    assert contract["research_evidence"]["clinical_validation_established"] is False
    assert contract["absolute_cancer_probability"] is False
    json.dumps(auto, allow_nan=False)


def _assert_withheld_range_result(result, features, field):
    risk = result["risk_result"]
    assert risk["prediction_available"] is False
    assert risk["not_available_reason"] == "out_of_training_range"
    assert risk["risk_level"] == "not_available"
    assert risk["risk_score"] is risk["risk_percentile"] is risk["raw_model_risk"] is None
    empty = {"36": None, "60": None}
    assert risk["pfs_probability"] == risk["progression_probability"] == empty
    contract = result["inference_contract"]
    assert contract == risk["inference_contract"]
    assert contract["status"] == "not_available"
    assert contract["model_variant"] == risk["model_variant"] == "not_calculated"
    assert contract["research_evidence"]["formal_metrics"] is None
    assert contract["result"] == {
        "risk_percentile": None, "pfs_probability": empty, "progression_probability": empty,
    }
    eligibility = contract["eligibility"]
    assert eligibility["eligible"] is False
    assert eligibility["reason"] == "out_of_training_range"
    assert eligibility["diagnosis_status"] == "confirmed_crc"
    assert features["pfs_model_eligible"] is False
    assert eligibility["out_of_training_range_inputs"] == features["out_of_training_range_inputs"] == [field]
    details = features["out_of_training_range_details"]
    assert eligibility["out_of_training_range_details"] == details
    assert features["member_standardized_risks"] == []
    assert features["member_disagreement"] is features["member_disagreement_p90"] is None
    assert features["used_clinical_inputs"] == {}
    assert result["general_risk_result"] == {}
    pharmacy = result["pharmacy_assessment"]
    assert pharmacy["risk_context"]["risk_level"] == "not_available"
    assert pharmacy["risk_context"]["risk_percentile"] is None
    assert pharmacy["risk_context"]["split_disagreement"] is None
    assert pharmacy["risk_context"]["not_available_reason"] == "out_of_training_range"
    assert pharmacy["inference_context"]["risk_source"] is None
    assert pharmacy["quality"]["out_of_training_range_details"] == details
    assert contract["input_contract"]["numeric_training_ranges"]["age"]["minimum"] == 25.0
    assert "本次不提供可用的 PFS 预测" in risk["intended_use"]


@pytest.mark.parametrize("age", range(18, 25))
@pytest.mark.usefixtures("local_v8")
def test_out_of_range_report_withholds_all_pfs_estimates(age):
    report = run_pipeline(payload(
        clinical={**CLINICAL, "age": age}, metadata={"diagnosis_status": "confirmed_crc"},
    ))
    _assert_withheld_range_result(report, report["gnn_features"], "clinical.age")


def _range_payload(field, value, source_format, task):
    clinical = {**CLINICAL, field: value}
    metadata = {"diagnosis_status": "confirmed_crc", "task": task}
    if source_format == "canonical":
        return payload(clinical, metadata)
    return {
        "demographics": {key: clinical.pop(key) for key in ("age", "sex")},
        "oncology": clinical,
        "oral_microbiome": dict(MICROBES),
        "metadata": metadata,
    }


@pytest.mark.parametrize("source_format", ["canonical", "raw_standardized"])
@pytest.mark.parametrize("field,value", [("age", 18), ("icr_score", 20)])
@pytest.mark.usefixtures("local_v8")
def test_flask_withholds_range_estimates_in_response_and_export(
    field, value, source_format, monkeypatch,
):
    import enhanced_app

    exported = []

    def capture_report(report):
        exported.append(json.loads(json.dumps(report, allow_nan=False)))
        return "not-written.json"

    monkeypatch.setattr(enhanced_app, "export_report", capture_report)
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", True)
    data = _range_payload(field, value, source_format, "auto")
    response = enhanced_app.app.test_client().post("/analyze", json=data)
    assert response.status_code == 200
    body = response.get_json()
    assert body["source_format"] == source_format
    report = body["report"]
    assert exported == [report]
    assert body["saved_to"] == "not-written.json"
    for key in ("risk_result", "general_risk_result", "pharmacy_assessment", "recommendations"):
        assert body[key] == report[key]
    _assert_withheld_range_result(report, report["gnn_features"], f"clinical.{field}")


@pytest.mark.parametrize("route", ["analyze", "predict"])
@pytest.mark.parametrize("source_format", ["canonical", "raw_standardized"])
@pytest.mark.parametrize("field,value", [("age", 24), ("icr_score", 0)])
@pytest.mark.usefixtures("local_v8")
def test_local_api_withholds_range_estimates_and_returns_top_level_contract(
    route, field, value, source_format,
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ai_engine.api import create_app

    data = _range_payload(field, value, source_format, "pfs")
    with TestClient(create_app(service=AIService(), require_token=False)) as client:
        response = client.post(f"/api/v1/{route}", json=data)
    assert response.status_code == 200
    body = response.json()
    assert body["source_format"] == source_format
    assert "saved_to" not in body
    if route == "analyze":
        report = body["report"]
        for key in ("risk_result", "inference_contract", "general_risk_result", "pharmacy_assessment"):
            assert body[key] == report[key]
        features = report["gnn_features"]
    else:
        features = body["graph_features"]
    _assert_withheld_range_result(body, features, f"clinical.{field}")


@pytest.mark.parametrize("clinical,metadata", [
    ({"age": 62, "sex": "Female"}, {}),
    (CLINICAL, {"diagnosis_status": "no_known_crc"}),
    (CLINICAL, {"task": "pharmacy", "diagnosis_status": "confirmed_crc"}),
])
def test_pharmacy_safety_screening_runs_without_pfs(clinical, metadata, request):
    if metadata.get("task") != "pharmacy":
        request.getfixturevalue("local_v8")
    data = payload(clinical=clinical, metadata={
        **metadata, "current_medications": ["ciprofloxacin 500 mg", "tizanidine 2 mg"],
        "drug_allergies": [], "renal_impairment": 1,
        "hepatic_impairment": 0, "pregnancy": 0,
    })
    original = copy.deepcopy(data)
    report = run_pipeline(data)
    assert data == original
    pharmacy = report["pharmacy_assessment"]
    assert report["risk_result"]["prediction_available"] is False
    assert pharmacy["medication_context"]["interaction_screening_performed"] is True
    assert pharmacy["drug_knowledge"]["available"] is True
    assert pharmacy["summary"]["high_priority_interaction_match_count"] == 1
    assert pharmacy["inference_context"] == {
        "safety_screening_independent_of_pfs": True,
        "risk_source": None,
        "synthetic_research_index_used": False,
    }
    safety_card = next(
        card for card in report["recommendations"] if card["category"] == "drug_interaction_alert"
    )
    assert safety_card["urgency"] == "priority"
    assert safety_card["allows_medication_change"] is False


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.usefixtures("local_v8")
def test_pharmacy_uses_legacy_synthetic_rank_only_on_opt_in(enabled, monkeypatch):
    import src.pipeline as pipeline
    from dataclasses import replace

    data = payload(clinical={"age": 62, "sex": "Female"})
    prediction = get_ac_icam_v8_model_bridge().score(MICROBES, data["clinical"], {})
    prediction = replace(
        prediction,
        general_risk_result={
            "prediction_available": True, "risk_score": 90.0,
            "risk_percentile": 90.0, "risk_level": "high",
            "prediction_reliability": "standard", "endpoint": "research_risk_index",
        },
        general_risk_features={},
    )
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", enabled)
    monkeypatch.setattr(pipeline, "_get_model_bridge", lambda: SimpleNamespace(
        score=lambda *args, **kwargs: prediction,
    ))
    pharmacy = pipeline.run_pipeline(data)["pharmacy_assessment"]
    assert pharmacy["inference_context"]["synthetic_research_index_used"] is enabled
    assert pharmacy["risk_context"]["risk_percentile"] == (90.0 if enabled else None)


@pytest.mark.parametrize("task", ["pfs", "pharmacy"])
def test_explicit_task_does_not_trigger_opted_in_fallback(task, monkeypatch, request):
    if task == "pfs":
        request.getfixturevalue("local_v8")
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", True)
    report = run_pipeline(payload(clinical={"age": 62, "sex": "Female"}, metadata={"task": task}))
    assert report["general_risk_result"]["not_available_reason"] == "task_not_requested"
    assert report["pharmacy_assessment"]["inference_context"]["risk_source"] is None


@pytest.mark.parametrize("backend", ["temporal_topology", "legacy_cox"])
def test_archived_backends_need_the_same_explicit_opt_in(backend, monkeypatch):
    import src.pipeline as pipeline
    monkeypatch.setattr(pipeline, "WEB_MODEL_BACKEND", backend)
    with pytest.raises(RuntimeError, match="GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX=1"):
        pipeline._get_model_bridge()
    with pytest.raises(RuntimeError, match="GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX=1"):
        _load_model_for_backend(backend)


def test_registry_and_health_expose_one_current_family_and_disabled_research_index():
    registry = model_registry()
    assert registry["model_id"] == settings.AC_ICAM_V8_RELEASE_NAME
    assert set(registry["variants"]) == {"clinical_core", "clinical_icr"}
    registry["variants"].clear()
    assert len(model_registry()["variants"]) == 2
    health = AIService(model_loader=lambda: object()).health()
    general = health["capabilities"]["general_risk"]
    assert general["enabled"] is general["available"] is general["loaded"] is False
    assert general["reason"] == "synthetic_research_disabled"
    assert health["model_registry"]["input_contract"] == model_registry()["input_contract"]


@pytest.mark.usefixtures("local_v8")
def test_service_preserves_contract_on_analysis_and_predict():
    service = AIService()
    data = payload(metadata={"diagnosis_status": "confirmed_no_crc"})
    analysis = service.analyze(data)
    prediction = service.predict(data)
    assert analysis["inference_contract"] == analysis["risk_result"]["inference_contract"]
    assert prediction["inference_contract"] == analysis["inference_contract"]
    assert prediction["risk_result"]["risk_score"] is None


@pytest.mark.usefixtures("local_v8")
def test_service_raw_standardization_preserves_explicit_diagnosis():
    raw = {
        "demographics": {"age": 62, "sex": "Female"},
        "oncology": {k: v for k, v in CLINICAL.items() if k not in {"age", "sex"}},
        "microbiome": {},
        "metadata": {"diagnosis_status": "no_known_crc", "task": "pfs"},
    }
    result = AIService().analyze(raw)
    assert result["source_format"] == "raw_standardized"
    assert result["standardized_payload"]["metadata"]["diagnosis_status"] == "no_known_crc"
    assert result["risk_result"]["not_available_reason"] == "diagnosis_not_confirmed"


@pytest.mark.parametrize("route", ["analyze", "predict"])
@pytest.mark.parametrize("diagnosis", [None, "confirmed_no_crc"])
@pytest.mark.usefixtures("local_v8")
def test_local_api_preserves_diagnosis_contract(route, diagnosis):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ai_engine.api import create_app

    data = payload()
    if diagnosis is None:
        data.pop("metadata")
    else:
        data["metadata"]["diagnosis_status"] = diagnosis
    with TestClient(create_app(service=AIService(), require_token=False)) as client:
        response = client.post(f"/api/v1/{route}", json=data)
    assert response.status_code == 200
    body = response.json()
    risk = body["risk_result"]
    assert body["inference_contract"] == risk["inference_contract"]
    assert risk["risk_score"] is None
    eligibility = body["inference_contract"]["eligibility"]
    assert eligibility["diagnosis_status"] == (diagnosis or "unknown")
    assert eligibility["reason"] == "diagnosis_not_confirmed"
    assert eligibility["assumption"] is None


@pytest.mark.parametrize("metadata,status", [
    ({}, 200),
    ({"diagnosis_status": "confirmed_no_crc"}, 200),
    ({"task": "pharmacy"}, 200),
    ({"diagnosis_status": "invalid"}, 400),
])
def test_flask_canonical_controls_are_enforced(metadata, status, monkeypatch, request):
    if status == 200 and metadata.get("task") != "pharmacy":
        request.getfixturevalue("local_v8")
    import enhanced_app
    monkeypatch.setattr(enhanced_app, "export_report", lambda _: "not-written.json")
    response = enhanced_app.app.test_client().post("/analyze", json=payload(metadata=metadata))
    assert response.status_code == status
    if status == 200:
        assert response.get_json()["risk_result"]["prediction_available"] is False


@pytest.mark.usefixtures("local_v8")
def test_whitespace_oncology_value_is_reported_missing():
    prediction = get_ac_icam_v8_model_bridge().score({}, {**CLINICAL, "stage": " "}, {})
    assert prediction.risk_result["missing_oncology_fields"] == ["clinical.stage"]
    assert prediction.risk_result["inference_contract"]["eligibility"]["missing_fields"] == ["clinical.stage"]


@pytest.mark.parametrize("metadata", [None, {}, {"task": "pfs"}, {"diagnosis_status": "unknown"}])
@pytest.mark.usefixtures("local_v8")
def test_legacy_request_without_confirmed_diagnosis_stays_unknown(metadata, monkeypatch):
    bridge = get_ac_icam_v8_model_bridge()
    monkeypatch.setattr(bridge, "_score_member", lambda *args: pytest.fail("Diagnosis was assumed"))
    report = run_pipeline(payload(metadata=metadata))
    risk = report["risk_result"]
    assert risk["not_available_reason"] == "diagnosis_not_confirmed"
    assert risk["risk_score"] is None
    assert risk["prediction_available"] is False
    contract = report["inference_contract"]
    assert contract["schema_version"] == 1
    assert contract["eligibility"]["diagnosis_status"] == "unknown"
    assert contract["eligibility"]["assumption"] is None
    assert contract["eligibility"]["missing_pathology_implies_healthy"] is False
    assert contract["screening_result"] is False
    assert report["gnn_features"]["used_clinical_inputs"] == {}


@pytest.mark.parametrize("icr", [None, 7.1])
@pytest.mark.usefixtures("local_v8")
def test_service_missing_m_is_not_m0_and_preserves_legacy_keys(icr):
    service = AIService()
    data = payload(metadata={"diagnosis_status": "confirmed_crc", "task": "pfs"})
    if icr is not None:
        data["clinical"]["icr_score"] = icr
    observed = service.predict(data)
    data["clinical"].pop("path_m")
    missing = service.predict(data)
    assert set(observed).issubset(missing)
    assert set(observed["risk_result"]).issubset(missing["risk_result"])
    assert observed["risk_result"]["prediction_available"] is True
    assert observed["graph_features"]["used_clinical_inputs"]["path_m"] == 0.0
    assert missing["risk_result"]["risk_score"] is None
    assert missing["inference_contract"]["result"]["pfs_probability"] == {"36": None, "60": None}
    assert missing["inference_contract"]["eligibility"]["missing_fields"] == ["clinical.path_m"]
    assert missing["graph_features"]["defaulted_inputs"] == []
    assert missing["graph_features"]["used_clinical_inputs"] == {}
    assert missing["pharmacy_assessment"]["inference_context"]["risk_source"] is None


@pytest.mark.parametrize("m", [None, "", " ", "unknown", False])
@pytest.mark.usefixtures("local_v8")
def test_service_retains_validation_of_explicit_invalid_m(m, monkeypatch):
    bridge = get_ac_icam_v8_model_bridge()
    monkeypatch.setattr(bridge, "_score_member", lambda *args: pytest.fail("Invalid M was scored"))
    data = payload(metadata={"diagnosis_status": "confirmed_crc", "task": "pfs"})
    data["clinical"]["path_m"] = m
    with pytest.raises(InvalidInputError):
        AIService().predict(data)


@pytest.mark.parametrize("route", ["analyze", "predict"])
@pytest.mark.usefixtures("local_v8")
def test_local_api_missing_m_returns_contract_not_fake_score(route):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ai_engine.api import create_app

    data = payload(metadata={"diagnosis_status": "confirmed_crc", "task": "pfs"})
    data["clinical"].pop("path_m")
    with TestClient(create_app(service=AIService(), require_token=False)) as client:
        missing = client.post(f"/api/v1/{route}", json=data)
        data["clinical"]["path_m"] = 0
        observed = client.post(f"/api/v1/{route}", json=data)
    assert missing.status_code == observed.status_code == 200
    body = missing.json()
    assert body["risk_result"]["risk_score"] is None
    contract = body["risk_result"]["inference_contract"]
    assert body["inference_contract"] == contract
    assert contract["input_contract"]["path_m_policy"]["unknown_supported"] is False
    assert contract["input_contract"]["path_m_policy"]["unknown_api_representation"] == "omit_clinical.path_m"
    scored = observed.json()
    assert scored["risk_result"]["risk_score"] == 63.41
    assert scored["inference_contract"] == scored["risk_result"]["inference_contract"]
    assert scored["inference_contract"]["result"]["risk_percentile"] == 63.41
