from __future__ import annotations

import pytest

from ai_engine.errors import (
    CapabilityUnavailableError,
    InvalidInputError,
    ModelNotLoadedError,
)
from ai_engine.runtime import validate_bind_host
from ai_engine.service import AIService
from src.pipeline import run_pipeline


def _complete_v8_payload() -> dict[str, object]:
    return {
        "microbes": {},
        "clinical": {
            "age": 62,
            "sex": "Female",
            "stage": 3,
            "path_t": 3,
            "path_n": 1,
            "path_m": 0,
            "tumor_location": "Colon Sigmoideum",
            "tumor_morphology": "Adenocarcinoma",
        },
        "metabolites": {},
        "metadata": {"diagnosis_status": "confirmed_crc"},
    }


def _minimal_report() -> dict[str, object]:
    return {
        "top_microbes": [],
        "gnn_features": {"edge_count": 0},
        "risk_result": {"prediction_available": True, "risk_score": 0.71},
        "general_risk_result": {},
        "recommendations": [],
        "pharmacy_assessment": {"status": "limited"},
    }


@pytest.mark.usefixtures("local_v8")
def test_service_matches_current_pipeline_for_complete_v8_input() -> None:
    payload = _complete_v8_payload()
    service = AIService()

    assert service.initialize() is True
    service_result = service.analyze(payload)
    current_result = run_pipeline(payload)

    actual = service_result["report"]
    assert actual["analysis_id"] != current_result["analysis_id"]
    assert actual["analyzed_at"] and current_result["analyzed_at"]
    assert actual["input_snapshot"] == payload
    for key in ("analysis_id", "analyzed_at"):
        actual.pop(key)
        current_result.pop(key)
    assert actual == current_result
    assert service_result["risk_result"] == current_result["risk_result"]
    assert service_result["risk_result"]["prediction_available"] is True
    assert service_result["risk_result"]["risk_score"] == 63.41
    assert service_result["standardized_payload"] == payload
    assert "saved_to" not in service_result


def test_service_rejects_invalid_input_with_structured_details() -> None:
    service = AIService(model_loader=lambda: object())
    with pytest.raises(InvalidInputError) as error:
        service.standardize(
            {
                "microbes": {},
                "clinical": {"age": -1, "sex": "Female"},
                "metabolites": {},
            }
        )

    assert error.value.error_code == "INVALID_INPUT"
    assert any("clinical.age" in item["message"] for item in error.value.details)


def test_service_translates_missing_optional_model_dependency() -> None:
    def missing_dependency(_: dict[str, object]) -> dict[str, object]:
        raise ModuleNotFoundError("No module named 'private_dependency'")

    service = AIService(
        model_loader=lambda: object(),
        pipeline_runner=missing_dependency,
    )
    assert service.initialize() is True

    with pytest.raises(CapabilityUnavailableError) as error:
        service.analyze(_complete_v8_payload())

    assert error.value.error_code == "CAPABILITY_UNAVAILABLE"
    assert "private_dependency" not in error.value.public_message


def test_health_reports_primary_and_optional_capabilities() -> None:
    service = AIService(model_loader=lambda: object())
    assert service.initialize() is True

    health = service.health()

    assert health["engine_ready"] is True
    assert health["model_loaded"] is True
    assert health["model_versions"]["pfs"] == "ac_icam_real_outcome_pfs_v8"
    assert set(health["capabilities"]) == {
        "primary_model",
        "pfs",
        "general_risk",
        "pharmacy",
        "oral_adenoma",
        "paired_gnn",
    }


def test_health_records_successful_lazy_general_risk_load(monkeypatch) -> None:
    monkeypatch.setattr("config.settings.ENABLE_SYNTHETIC_RESEARCH_INDEX", True)
    report = _minimal_report()
    report["general_risk_result"] = {
        "prediction_available": True,
        "endpoint": "research_risk_index",
    }
    service = AIService(
        model_loader=lambda: object(),
        pipeline_runner=lambda _: report,
    )

    service.analyze(_complete_v8_payload())

    general_status = service.health()["capabilities"]["general_risk"]
    assert general_status["available"] is True
    assert general_status["loaded"] is True


def test_model_initialization_failure_keeps_health_available_but_blocks_analysis() -> (
    None
):
    def fail_load() -> object:
        raise RuntimeError("broken model artifact")

    service = AIService(model_loader=fail_load)

    assert service.initialize() is False
    assert service.health()["model_loaded"] is False
    with pytest.raises(ModelNotLoadedError):
        service.analyze(_complete_v8_payload())


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "[::1]", "localhost"])
def test_runtime_accepts_only_loopback_hosts(host: str) -> None:
    assert validate_bind_host(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "example.com"])
def test_runtime_rejects_non_loopback_hosts(host: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        validate_bind_host(host)


def _pharmacy_payload():
    data = _complete_v8_payload()
    data["metadata"].update(
        task="pharmacy",
        current_medications=["ciprofloxacin", "tizanidine"],
        drug_allergies=["ciprofloxacin"],
    )
    return data


def test_failed_startup_keeps_only_pharmacy_ready_and_pfs_failures_explicit(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ai_engine.api import create_app

    loads = []

    def fail_load():
        loads.append(1)
        raise RuntimeError("private artifact details")

    monkeypatch.setattr("src.pipeline._get_model_bridge", lambda: pytest.fail("Second model load"))
    service = AIService(model_loader=fail_load)
    cold = service.health()
    assert cold["capabilities"]["pfs"]["reason"] == "not_initialized"
    assert cold["initialization_error"] is None
    assert loads == []
    with TestClient(create_app(service=service, require_token=False)) as client:
        health = client.get("/api/v1/health").json()
        assert health["engine_ready"] is True
        assert health["model_loaded"] is False
        assert health["initialization_error"] == "RuntimeError"
        for name in ("pfs", "primary_model"):
            status = health["capabilities"][name]
            assert status["loaded"] is status["available"] is False
            assert status["reason"] == "initialization_failed"
        assert health["capabilities"]["pharmacy"]["available"] is True
        for route in ("predict", "analyze"):
            pharmacy = client.post(f"/api/v1/{route}", json=_pharmacy_payload())
            assert pharmacy.status_code == 200
            body = pharmacy.json()
            assert body["risk_result"]["not_available_reason"] == "task_not_requested"
            assert body["inference_contract"]["status"] == "not_available"
            assert body["pharmacy_assessment"]["summary"]["high_priority_interaction_match_count"] == 1
            assert body["pharmacy_assessment"]["drug_knowledge"]["allergy_screening"]["matches"]
            for task in ("auto", "pfs"):
                data = _complete_v8_payload()
                data["metadata"]["task"] = task
                response = client.post(f"/api/v1/{route}", json=data)
                assert response.status_code == 503
                assert response.json()["error_code"] == "MODEL_NOT_LOADED"
                assert "private artifact details" not in response.text
        assert client.get("/api/v1/health").json()["model_loaded"] is False
    assert loads == [1]


@pytest.mark.parametrize("backend", ["ac_icam_v8", "temporal_topology", "legacy_cox"])
def test_pharmacy_never_attempts_primary_or_synthetic_initialization(backend, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("Pharmacy must not load a scoring backend")

    monkeypatch.setattr("src.pipeline.WEB_MODEL_BACKEND", backend)
    monkeypatch.setattr("src.pipeline.get_model_bridge", unexpected_load)
    monkeypatch.setattr("config.settings.ENABLE_SYNTHETIC_RESEARCH_INDEX", True)
    service = AIService(backend=backend, model_loader=unexpected_load)
    payload = _pharmacy_payload()
    report = run_pipeline(payload)
    result = service.predict(payload)
    assert result["risk_result"] == report["risk_result"]
    assert result["pharmacy_assessment"] == report["pharmacy_assessment"]
    assert result["general_risk_result"]["not_available_reason"] == "task_not_requested"
    assert service.model_loaded is False
    assert service.health()["capabilities"]["general_risk"]["loaded"] is False


@pytest.mark.parametrize("source", ["label", "ddi"])
def test_pharmacy_propagates_real_snapshot_fallback_in_health_and_prediction(source, tmp_path, monkeypatch):
    from src import drug_knowledge

    monkeypatch.setattr(drug_knowledge, f"{source.upper()}_DATABASE_PATH", tmp_path / "absent.json")
    service = AIService(model_loader=lambda: pytest.fail("Unexpected initialization"))
    info = service.health()["capabilities"]["pharmacy"]
    assert info["available"] and info["loaded"]
    assert info["reason"] == "degraded_knowledge_coverage"
    assert f"{source}_database_v2" in info["missing_requirements"]
    review = service.predict(_pharmacy_payload())["pharmacy_assessment"]["drug_knowledge"]
    assert review["available"] is True
    assert review["status"] == "degraded_knowledge_coverage"
    key = "load_provenance" if source == "label" else "ddi_load_provenance"
    provenance = review["database"][key]
    assert provenance["fallback_used"] and provenance["fallback_reason"]
    assert provenance["loaded_version"] == "v1"
    assert review["interaction_screening"]["negative_result_excludes_other_interactions"] is False


def test_no_label_snapshot_preserves_partial_assessment_instead_of_a_negative(tmp_path, monkeypatch):
    from src import drug_knowledge

    monkeypatch.setattr(drug_knowledge, "LABEL_DATABASE_PATH", tmp_path / "absent-v2.json")
    monkeypatch.setattr(drug_knowledge, "LEGACY_LABEL_DATABASE_PATH", tmp_path / "absent-v1.json")
    service = AIService(model_loader=lambda: pytest.fail("Unexpected initialization"))
    info = service.health()["capabilities"]["pharmacy"]
    assert info["available"] and "label_database" in info["missing_requirements"]
    assessment = service.analyze(_pharmacy_payload())["pharmacy_assessment"]
    review = assessment["drug_knowledge"]
    assert review["available"] is False
    assert review["status"] == "knowledge_database_unavailable"
    assert assessment["medication_context"]["interaction_screening_performed"] is False
    assert review["interaction_screening"]["negative_result_excludes_other_interactions"] is False
    assert any(card["recommendation_id"] == "drug_knowledge_database_unavailable"
               for card in assessment["recommendations"])


@pytest.mark.parametrize("error", [FileNotFoundError, ValueError])
def test_required_pharmacy_rule_error_matches_health_and_does_not_leak_paths(error, monkeypatch):
    import enhanced_app

    def unavailable():
        raise error("PRIVATE_RULE_PATH")

    monkeypatch.setattr("src.pharmacy_engine.load_pharmacy_knowledge_base", unavailable)
    monkeypatch.setattr(enhanced_app, "export_report", lambda _: pytest.fail("Unexpected export"))
    service = AIService(model_loader=lambda: pytest.fail("Unexpected initialization"))
    health = service.health()
    assert health["engine_ready"] is False
    assert health["model_versions"]["pharmacy"] == "unavailable"
    info = health["capabilities"]["pharmacy"]
    assert info["loaded"] is info["available"] is False
    assert info["reason"] == "knowledge_base_unavailable"
    with pytest.raises(CapabilityUnavailableError) as exc:
        service.analyze(_pharmacy_payload())
    assert exc.value.details == [{"capability": "pharmacy"}]
    assert "PRIVATE_RULE_PATH" not in exc.value.public_message
    response = enhanced_app.app.test_client().post("/analyze", json=_pharmacy_payload())
    assert response.status_code == 503
    assert response.json["ok"] is False
    assert "PRIVATE_RULE_PATH" not in response.get_data(as_text=True)
