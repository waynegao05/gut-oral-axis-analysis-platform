from __future__ import annotations

from copy import deepcopy

import pytest

import enhanced_app
from ai_engine.errors import InvalidInputError
from ai_engine.service import AIService
from config import settings
from src.clinical_standardizer import standardize_raw_payload


ONCOLOGY = {
    "stage": 3, "path_t": 3, "path_n": 1, "path_m": 0,
    "tumor_location": "Colon Sigmoideum", "tumor_morphology": "Adenocarcinoma",
}
MEDICATIONS = ["ciprofloxacin 500 mg", "tizanidine 2 mg"]
CANONICAL = {
    "microbes": {"Fusobacterium": 0.2},
    "clinical": {
        "age": 62, "sex": "Female", "bmi": 24.5,
        "smoking": 0, "family_history": 1, **ONCOLOGY,
    },
    "metabolites": {"scfa": 0.3},
    "metadata": {
        "sample_id": "ROUTING-001", "sex": "Female",
        "chief_complaint": "review", "suspected_condition": "gut_risk_screening",
        "current_medications": MEDICATIONS, "drug_allergies": ["penicillin"],
        "recent_antibiotics": 1, "recent_probiotics": 0,
        "renal_impairment": 0, "hepatic_impairment": 0, "pregnancy": 0,
    },
}


def _payload(input_format, controls):
    if input_format == "canonical":
        data = deepcopy(CANONICAL)
        data["metadata"].update(controls)
        return data
    return {
        "sample_id": "ROUTING-001",
        "demographics": {"age": 62, "sex": "Female", "bmi": 24.5, "pregnancy": "no"},
        "history": {
            "smoking": "no", "family_history_colorectal_or_ibd": "yes",
            "recent_antibiotics": "yes", "recent_probiotics": "no",
        },
        "oncology": dict(ONCOLOGY),
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]},
        "metabolites": {"scfa": 0.3},
        "clinical_context": {"chief_complaint": "review", "suspected_condition": "gut_risk_screening"},
        "medication_context": {
            "current_medications": list(MEDICATIONS), "drug_allergies": ["penicillin"],
            "renal_impairment": "no", "hepatic_impairment": "no",
        },
        "metadata": dict(controls),
    }


@pytest.fixture(autouse=True)
def lightweight_inference(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", False)
    monkeypatch.setattr(enhanced_app, "export_report", lambda _: "not-written.json")


@pytest.mark.parametrize("controls", [
    pytest.param({"diagnosis_status": "no_known_crc"}, id="no_known_crc"),
    pytest.param({"task": "pharmacy"}, id="pharmacy"),
])
def test_flask_raw_regression(controls, request):
    if controls.get("task") != "pharmacy":
        request.getfixturevalue("local_v8")
    response = enhanced_app.app.test_client().post("/analyze", json=_payload("raw", controls))
    assert response.status_code == 200
    assert response.get_json()["risk_result"]["prediction_available"] is False


@pytest.mark.parametrize("adapter", ["flask", "service"])
@pytest.mark.parametrize("input_format", ["raw", "canonical"])
@pytest.mark.parametrize("controls,reason", [
    ({"diagnosis_status": "no_known_crc"}, "diagnosis_not_confirmed"),
    ({"diagnosis_status": "no_known_crc", "task": "pfs"}, "diagnosis_not_confirmed"),
    ({"diagnosis_status": "confirmed_no_crc"}, "diagnosis_not_confirmed"),
    ({"task": "pharmacy"}, "task_not_requested"),
    ({"diagnosis_status": "confirmed_crc", "task": "pharmacy"}, "task_not_requested"),
    ({"diagnosis_status": "no_known_crc", "task": "pharmacy"}, "task_not_requested"),
])
def test_analysis_preserves_controls_and_withholds_pfs(adapter, input_format, controls, reason, request):
    if controls.get("task") != "pharmacy":
        request.getfixturevalue("local_v8")
    data = _payload(input_format, controls)
    original = deepcopy(data)
    if adapter == "flask":
        client = enhanced_app.app.test_client()
        response = client.post("/standardize", json=data)
        assert response.status_code == 200
        standardized = response.get_json()["standardized_payload"]
        response = client.post("/analyze", json=data)
        assert response.status_code == 200
        result = response.get_json()
    else:
        service = AIService()
        standardized = service.standardize(data).payload
        result = service.analyze(data)
    expected = deepcopy(CANONICAL)
    expected["metadata"].update(controls)
    assert standardized == result["standardized_payload"] == expected
    assert data == original
    risk = result["risk_result"]
    assert risk["prediction_available"] is False
    assert risk["not_available_reason"] == reason
    assert risk["risk_score"] is None
    assert risk["pfs_probability"] == risk["progression_probability"] == {"36": None, "60": None}
    assert risk["model_variant"] == "not_calculated"
    assert result["pharmacy_assessment"]["summary"]["high_priority_interaction_match_count"] == 1


@pytest.mark.parametrize("adapter", ["flask", "service"])
@pytest.mark.parametrize("input_format", ["raw", "canonical"])
@pytest.mark.parametrize("field", ["task", "diagnosis_status"])
@pytest.mark.parametrize("value", ["invalid", "", None, True, 1, [], {}])
def test_invalid_controls_are_rejected_before_inference(adapter, input_format, field, value, monkeypatch):
    monkeypatch.setattr("src.pipeline._get_model_bridge", lambda: pytest.fail("Invalid input reached model loading"))
    data = _payload(input_format, {field: value})
    if adapter == "flask":
        client = enhanced_app.app.test_client()
        for route in ("/standardize", "/analyze"):
            response = client.post(route, json=data)
            assert response.status_code == 400
            assert any(f"metadata.{field}" in error for error in response.get_json()["errors"])
    else:
        service = AIService(model_loader=lambda: pytest.fail("Invalid input initialized service"))
        for operation in (service.standardize, service.analyze):
            with pytest.raises(InvalidInputError) as error:
                operation(data)
            assert error.value.error_code == "INVALID_INPUT"
            assert any(f"metadata.{field}" in item["message"] for item in error.value.details)


@pytest.mark.parametrize("controls", [{}, {"diagnosis_status": "confirmed_crc", "task": "pfs"}])
def test_raw_standardizer_adds_only_routing_controls(controls):
    data = _payload("raw", controls)
    original = deepcopy(data)
    expected = deepcopy(CANONICAL)
    expected["metadata"].update(controls)
    assert standardize_raw_payload(data) == expected
    assert data == original


@pytest.mark.parametrize("field", ["task", "diagnosis_status"])
def test_raw_standardizer_validates_controls_it_preserves(field):
    with pytest.raises(ValueError, match=rf"metadata\.{field}"):
        standardize_raw_payload(_payload("raw", {field: "invalid"}))


@pytest.mark.parametrize("adapter", ["flask", "service"])
@pytest.mark.parametrize("input_format", ["raw", "canonical"])
@pytest.mark.parametrize("controls", [{}, {"task": "pfs", "diagnosis_status": "confirmed_crc"}])
@pytest.mark.usefixtures("local_v8")
def test_confirmed_pfs_values_unchanged_and_missing_diagnosis_withheld(adapter, input_format, controls):
    data = _payload(input_format, controls)
    if adapter == "flask":
        response = enhanced_app.app.test_client().post("/analyze", json=data)
        assert response.status_code == 200
        result = response.get_json()
    else:
        result = AIService().analyze(data)
    risk = result["risk_result"]
    if not controls:
        assert risk["prediction_available"] is False
        assert risk["risk_score"] is None
        assert risk["not_available_reason"] == "diagnosis_not_confirmed"
        assert risk["pfs_probability"] == {"36": None, "60": None}
        return
    assert risk["prediction_available"] is True
    assert risk["risk_score"] == 63.41
    assert risk["raw_model_risk"] == 0.260397
    assert risk["pfs_probability"] == {"36": 0.723103, "60": 0.692087}
