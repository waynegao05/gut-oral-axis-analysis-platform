from __future__ import annotations

import copy
import hashlib
import json
import pytest
import sys
from types import SimpleNamespace

from config import settings

from src.ac_icam_v8_bridge import (
    ACICAMV8ModelBridge,
    get_ac_icam_v8_model_bridge,
)
from src.model_registry import model_registry, pfs_contract, pfs_input_contract

pytestmark = pytest.mark.usefixtures("local_v8")


VALID_CLINICAL = {
    "age": 62,
    "sex": "Female",
    "stage": 3,
    "path_t": 3,
    "path_n": 1,
    "path_m": 0,
    "tumor_location": "Colon Sigmoideum",
    "tumor_morphology": "Adenocarcinoma",
}
VALID_MICROBES = {
    "Fusobacterium": 0.18,
    "Porphyromonas": 0.15,
    "Prevotella": 0.10,
    "Streptococcus": 0.09,
    "Lactobacillus": 0.02,
}
CONFIRMED_CRC = {"diagnosis_status": "confirmed_crc"}


@pytest.fixture(autouse=True)
def disable_synthetic_default(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", False)


@pytest.fixture
def synthetic_bridge(monkeypatch):
    calls = []

    def score(microbes, clinical, metabolites):
        calls.append((microbes, clinical, metabolites))
        return SimpleNamespace(
            risk_result={
                "risk_score": 72.5, "risk_percentile": 72.5,
                "risk_level": "high", "raw_model_risk": 0.375,
                "split_consensus_risks": {"42": 0.25, "43": 0.5},
                "split_disagreement": 0.25,
                "prediction_reliability": "standard",
                "backend": "temporal_topology_aft_cross_split_consensus",
                "model_release": settings.TEMPORAL_TOPOLOGY_RELEASE_NAME,
            },
            model_features={
                "out_of_training_range_inputs": ["age"] if clinical["age"] < 20 else [],
                "reference_low_threshold_raw_risk": 0.1,
                "inferred_function_scores": {"example": 0.2},
            },
        )

    monkeypatch.setattr(settings, "ENABLE_SYNTHETIC_RESEARCH_INDEX", True)
    monkeypatch.setitem(sys.modules, "src.temporal_topology_bridge", SimpleNamespace(
        get_temporal_topology_model_bridge=lambda: SimpleNamespace(score=score),
    ))
    return calls


def test_v8_core_bridge_returns_pfs_prediction() -> None:
    prediction = get_ac_icam_v8_model_bridge().score(
        {},
        VALID_CLINICAL,
        {},
        metadata=CONFIRMED_CRC,
    )

    risk = prediction.risk_result
    features = prediction.model_features
    assert risk["backend"] == "ac_icam_real_outcome_clinical_pfs"
    assert risk["model_release"] == "ac_icam_real_outcome_pfs_v8"
    assert risk["model_variant"] == "clinical_core"
    assert risk["prediction_reliability"] == "standard"
    assert risk["prediction_available"] is True
    assert 0.0 <= risk["risk_percentile"] <= 100.0
    assert 0.0 < risk["pfs_probability"]["60"] <= risk["pfs_probability"]["36"] < 1.0
    assert features["microbiome_used_for_risk"] is False
    assert features["treatment_used_for_risk"] is False
    assert prediction.general_risk_result is None
    assert features["formal_metrics"]["ensemble_oof_c_index"] == pytest.approx(
        0.7756446991404011
    )


def test_v8_measured_icr_activates_expanded_variant() -> None:
    clinical = {**VALID_CLINICAL, "icr_score": 7.1}

    prediction = get_ac_icam_v8_model_bridge().score({}, clinical, {}, metadata=CONFIRMED_CRC)

    assert prediction.risk_result["model_variant"] == "clinical_icr"
    assert prediction.model_features["icr_used_for_risk"] is True
    assert prediction.model_features["formal_metrics"]["ensemble_oof_c_index"] == pytest.approx(
        0.7845272206303725
    )


def test_v8_bridge_withholds_pfs_when_oncology_fields_are_missing() -> None:
    clinical = dict(VALID_CLINICAL)
    clinical.pop("stage")

    prediction = get_ac_icam_v8_model_bridge().score(
        VALID_MICROBES,
        clinical,
        {},
    )

    assert prediction.risk_result["prediction_available"] is False
    assert prediction.risk_result["not_available_reason"] == (
        "missing_oncology_fields"
    )
    assert prediction.risk_result["missing_oncology_fields"] == [
        "clinical.stage"
    ]
    assert prediction.risk_result["pfs_probability"] == {
        "36": None,
        "60": None,
    }
    assert prediction.model_features["pfs_model_eligible"] is False
    assert prediction.model_features["defaulted_inputs"] == []
    assert prediction.general_risk_result["prediction_available"] is False
    assert prediction.general_risk_result["not_available_reason"] == "synthetic_research_disabled"
    assert prediction.general_risk_result["endpoint"] == "research_risk_index"
    assert (
        prediction.general_risk_result["absolute_cancer_probability"]
        is False
    )
    assert prediction.general_risk_result["risk_percentile"] is None
    assert prediction.general_risk_features["sex_used_for_risk"] is False


def test_v8_bridge_does_not_impute_missing_pathological_m() -> None:
    clinical = dict(VALID_CLINICAL)
    clinical.pop("path_m")

    prediction = get_ac_icam_v8_model_bridge().score({}, clinical, {})

    assert prediction.risk_result["prediction_available"] is False
    assert prediction.risk_result["missing_oncology_fields"] == [
        "clinical.path_m"
    ]
    assert prediction.model_features["defaulted_inputs"] == []
    assert (
        prediction.general_risk_result["not_available_reason"]
        == "synthetic_research_disabled"
    )


def test_v8_general_risk_requires_complete_five_microbe_panel(synthetic_bridge) -> None:
    prediction = get_ac_icam_v8_model_bridge().score(
        {"Fusobacterium": 0.2},
        {"age": 23, "sex": "Male"},
        {},
    )

    general = prediction.general_risk_result
    assert general["prediction_available"] is False
    assert general["not_available_reason"] == "incomplete_microbiome_panel"
    assert general["missing_microbe_fields"] == [
        "microbes.Porphyromonas",
        "microbes.Prevotella",
        "microbes.Streptococcus",
        "microbes.Lactobacillus",
    ]
    assert general["risk_score"] is None
    assert synthetic_bridge == []


def test_v8_general_risk_withholds_out_of_reference_age(synthetic_bridge) -> None:
    prediction = get_ac_icam_v8_model_bridge().score(
        VALID_MICROBES,
        {"age": 18, "sex": "Female"},
        {},
    )

    general = prediction.general_risk_result
    assert general["prediction_available"] is False
    assert general["not_available_reason"] == "out_of_training_range"
    assert general["risk_score"] is None
    assert not general.get("split_consensus_risks")
    assert general.get("split_disagreement") is None
    assert "reference_low_threshold_raw_risk" not in prediction.general_risk_features
    assert "inferred_function_scores" not in prediction.general_risk_features
    assert "age" in prediction.general_risk_features[
        "out_of_training_range_inputs"
    ]
    assert len(synthetic_bridge) == 1


def test_v8_opt_in_preserves_synthetic_research_rank(synthetic_bridge) -> None:
    prediction = get_ac_icam_v8_model_bridge().score(
        VALID_MICROBES, {"age": 62, "sex": "Female"}, {},
    )
    risk = prediction.general_risk_result
    assert len(synthetic_bridge) == 1
    assert risk["prediction_available"] is True
    assert risk["risk_score"] == risk["risk_percentile"] == 72.5
    assert risk["raw_model_risk"] == 0.375
    assert risk["risk_level"] == "high"
    assert risk["endpoint"] == "research_risk_index"
    assert risk["score_unit"] == "reference_percentile_0_100"
    assert risk["dataset_is_synthetic_noisy_augmented"] is True
    assert risk["absolute_cancer_probability"] is False
    assert risk["screening_result"] is False
    assert prediction.risk_result["pfs_probability"] == {"36": None, "60": None}


@pytest.mark.parametrize("missing_field", ["age", "sex"])
def test_v8_bridge_still_requires_age_and_sex(
    missing_field: str,
) -> None:
    clinical = dict(VALID_CLINICAL)
    clinical.pop(missing_field)

    with pytest.raises(ValueError, match=rf"clinical\.{missing_field}"):
        get_ac_icam_v8_model_bridge().score({}, clinical, {})


@pytest.mark.parametrize("task", ["auto", "pfs"])
@pytest.mark.parametrize("overrides", [
    {"age": 18}, {"age": 89}, {"icr_score": 0}, {"icr_score": 20},
    {"age": 24, "icr_score": 12},
])
def test_v8_range_violation_blocks_members_and_fallback(
    task, overrides, monkeypatch, synthetic_bridge,
) -> None:
    bridge = ACICAMV8ModelBridge()
    clinical = {**VALID_CLINICAL, **overrides}
    original = dict(clinical)
    monkeypatch.setattr(bridge, "_member_input", lambda *_: pytest.fail("Member input built"))
    monkeypatch.setattr(bridge, "_score_member", lambda *_: pytest.fail("PFS was scored"))
    prediction = bridge.score(
        VALID_MICROBES, clinical, {}, metadata={**CONFIRMED_CRC, "task": task},
    )

    assert clinical == original
    assert synthetic_bridge == []
    assert prediction.general_risk_result is prediction.general_risk_features is None
    risk, features = prediction.risk_result, prediction.model_features
    assert risk["prediction_reliability"] == "caution_out_of_training_range"
    assert risk["not_available_reason"] == "out_of_training_range"
    assert risk["prediction_available"] is features["pfs_model_eligible"] is False
    assert risk["model_variant"] == features["model_variant"] == "not_calculated"
    assert risk["ensemble_size"] == 0
    assert risk["risk_score"] is risk["risk_percentile"] is risk["raw_model_risk"] is None
    assert risk["pfs_probability"] == risk["progression_probability"] == {"36": None, "60": None}
    assert features["used_clinical_inputs"] == {}
    assert features["icr_used_for_risk"] is False
    assert features["member_standardized_risks"] == []
    assert features["member_disagreement"] is features["member_disagreement_p90"] is None
    assert features["formal_metrics"] is None
    ranges = bridge.artifact["numeric_training_ranges"]
    assert features["out_of_training_range_inputs"] == [f"clinical.{key}" for key in overrides]
    assert features["out_of_training_range_details"] == [
        {
            "field": f"clinical.{key}",
            "value": value,
            "training_minimum": ranges[key]["minimum"],
            "training_maximum": ranges[key]["maximum"],
        }
        for key, value in overrides.items()
    ]
    eligibility = risk["inference_contract"]["eligibility"]
    assert eligibility["eligible"] is False
    assert eligibility["reason"] == risk["not_available_reason"]
    assert eligibility["diagnosis_status"] == "confirmed_crc"
    assert eligibility["missing_fields"] == []


@pytest.mark.parametrize("field", ["age", "icr_score"])
@pytest.mark.parametrize("bound", ["minimum", "maximum"])
def test_v8_accepts_inclusive_training_boundaries(field, bound):
    bridge = ACICAMV8ModelBridge()
    value = bridge.artifact["numeric_training_ranges"][field][bound]
    prediction = bridge.score({}, {**VALID_CLINICAL, field: value}, {}, metadata=CONFIRMED_CRC)
    assert prediction.risk_result["prediction_available"] is True
    assert prediction.model_features["used_clinical_inputs"][field] == value


def test_contract_never_publishes_a_score_for_an_ineligible_request():
    prediction = ACICAMV8ModelBridge().score({}, VALID_CLINICAL, {}, metadata=CONFIRMED_CRC)
    risk = prediction.risk_result
    eligibility = {**risk["inference_contract"]["eligibility"], "eligible": False,
                   "reason": "out_of_training_range"}
    contract = pfs_contract(risk, prediction.model_features, eligibility)
    assert contract["status"] == "not_available"
    assert contract["result"]["risk_percentile"] is None
    assert contract["result"]["pfs_probability"] == {"36": None, "60": None}
    assert contract["result"]["progression_probability"] == {"36": None, "60": None}


def test_v8_bridge_accepts_chinese_category_aliases() -> None:
    clinical = {
        **VALID_CLINICAL,
        "sex": "女",
        "tumor_location": "乙状结肠",
        "tumor_morphology": "腺癌",
    }

    prediction = ACICAMV8ModelBridge().score({}, clinical, {}, metadata=CONFIRMED_CRC)

    assert prediction.model_features["used_clinical_inputs"]["sex"] == "Female"
    assert (
        prediction.model_features["used_clinical_inputs"]["tumor_location"]
        == "Colon Sigmoideum"
    )


def test_v8_pfs_score_is_independent_of_submitted_microbes() -> None:
    bridge = get_ac_icam_v8_model_bridge()

    without_microbes = bridge.score({}, VALID_CLINICAL, {}, metadata=CONFIRMED_CRC)
    with_microbes = bridge.score(
        {"Fusobacterium": 0.9, "Lactobacillus": 0.1},
        VALID_CLINICAL,
        {},
        metadata=CONFIRMED_CRC,
    )

    assert without_microbes.risk_result == with_microbes.risk_result
    assert with_microbes.model_features["submitted_microbe_count"] == 2
    assert with_microbes.model_features["artifact_source"] == (
        "config/releases/ac_icam_real_outcome_pfs_v8.json"
    )
    assert with_microbes.model_features["artifact_sha256"] == settings.AC_ICAM_V8_ARTIFACT_SHA256


@pytest.mark.parametrize("icr", [None, 7.1])
@pytest.mark.parametrize("m", [None, "", "  ", "unknown", "MX", "NA", "未知"])
def test_unknown_m_never_reaches_member_scoring(m, icr, monkeypatch):
    bridge = ACICAMV8ModelBridge()
    clinical = {**VALID_CLINICAL, "path_m": m}
    if icr is not None:
        clinical["icr_score"] = icr
    original = copy.deepcopy(clinical)
    monkeypatch.setattr(bridge, "_score_member", lambda *args: pytest.fail("Unknown M was scored"))
    prediction = bridge.score({}, clinical, {}, metadata=CONFIRMED_CRC)
    risk, features = prediction.risk_result, prediction.model_features
    assert clinical == original
    assert risk["not_available_reason"] == "missing_oncology_fields"
    assert risk["missing_oncology_fields"] == ["clinical.path_m"]
    assert risk["model_variant"] == "not_calculated"
    assert risk["risk_score"] is risk["risk_percentile"] is risk["raw_model_risk"] is None
    assert risk["pfs_probability"] == risk["progression_probability"] == {"36": None, "60": None}
    assert features["defaulted_inputs"] == features["member_standardized_risks"] == []
    assert features["used_clinical_inputs"] == {}
    assert features["validated_clinical_inputs"] == {"age": 62.0, "sex": "Female"}
    assert "不会把未知当成 M0" in risk["intended_use"]
    json.dumps(risk, allow_nan=False)


@pytest.mark.parametrize("m", [0, "0", 0.0, 1, "1"])
def test_observed_m_is_used_without_imputation(m):
    prediction = ACICAMV8ModelBridge().score(
        {}, {**VALID_CLINICAL, "path_m": m}, {}, metadata=CONFIRMED_CRC,
    )
    assert prediction.risk_result["prediction_available"] is True
    assert prediction.model_features["used_clinical_inputs"]["path_m"] == float(m)
    assert prediction.model_features["defaulted_inputs"] == []
    assert prediction.model_features["input_contract"]["path_m_policy"]["imputation_allowed"] is False


@pytest.mark.parametrize("m", [False, True, 0.5, -1, 2, float("nan"), float("inf")])
def test_invalid_m_is_not_an_observed_stage(m):
    with pytest.raises(ValueError, match=r"clinical\.path_m"):
        ACICAMV8ModelBridge().score({}, {**VALID_CLINICAL, "path_m": m}, {}, metadata=CONFIRMED_CRC)


@pytest.mark.parametrize("variant", ["clinical_core", "clinical_icr"])
def test_legacy_export_median_cannot_bypass_runtime_m_requirement(variant):
    bridge = ACICAMV8ModelBridge()
    bridge.artifact["required_clinical_fields"].remove("path_m")
    bridge.artifact["optional_clinical_fields"] = ["path_m", "icr_score"]
    clinical = {**VALID_CLINICAL, "icr_score": 7.1}
    clinical.pop("path_m")
    assert "path_m" in bridge.artifact["optional_clinical_fields"]
    for member in bridge.artifact["variants"][variant]["members"]:
        transformer = member["transformer"]
        index = transformer["numeric_columns"].index("path_m")
        assert transformer["numeric_medians"][index] == 0.0
        assert not any("path_m==" in name for name in transformer["feature_names"])
        with pytest.raises(ValueError, match=r"clinical\.path_m"):
            bridge._member_input(member, clinical, [])
        observed = bridge._member_input(member, {**clinical, "path_m": 0}, [])
        assert observed[index] == 0.0
    with pytest.raises(ValueError, match=r"clinical\.path_m"):
        bridge._prepare_clinical(clinical, variant_name=variant)


def test_icr_variant_requires_observed_icr_even_below_routing_layer():
    bridge = ACICAMV8ModelBridge()
    with pytest.raises(ValueError, match=r"clinical\.icr_score"):
        bridge._prepare_clinical(VALID_CLINICAL, variant_name="clinical_icr")
    member = bridge.artifact["variants"]["clinical_icr"]["members"][0]
    with pytest.raises(ValueError, match=r"clinical\.icr_score"):
        bridge._member_input(member, VALID_CLINICAL, [])


@pytest.mark.parametrize("available", [True, False])
def test_runtime_contract_explains_legacy_declaration_without_changing_artifact(available):
    bridge = ACICAMV8ModelBridge()
    bridge.artifact["required_clinical_fields"].remove("path_m")
    bridge.artifact["optional_clinical_fields"] = ["path_m", "icr_score"]
    before = copy.deepcopy(bridge.artifact)
    clinical = dict(VALID_CLINICAL)
    if not available:
        clinical.pop("path_m")
    prediction = bridge.score({}, clinical, {}, metadata=CONFIRMED_CRC)
    features = prediction.model_features
    contract = features["input_contract"]
    assert prediction.risk_result["inference_contract"]["input_contract"] == contract
    base = model_registry()["input_contract"]
    assert all(contract[key] == value for key, value in base.items())
    assert features["required_pfs_fields"] == features["required_clinical_fields"] == base["required_clinical_fields"]
    assert features["optional_clinical_fields"] == base["optional_clinical_fields"] == ["icr_score"]
    assert set(base["required_clinical_fields"]).isdisjoint(base["optional_clinical_fields"])
    assert contract["numeric_training_ranges"]["age"] == {"minimum": 25.0, "maximum": 88.0}
    declaration = contract["artifact_declaration"]
    assert declaration["matches_runtime"] is False
    assert declaration["runtime_required_but_artifact_optional"] == ["path_m"]
    assert declaration["authoritative_for_runtime"] is False
    assert declaration["required_clinical_fields"] == features["artifact_required_clinical_fields"] == before["required_clinical_fields"]
    assert declaration["optional_clinical_fields"] == features["artifact_optional_clinical_fields"] == ["path_m", "icr_score"]
    contract["numeric_training_ranges"]["age"]["minimum"] = 18
    declaration["optional_clinical_fields"].clear()
    assert bridge.artifact == before
    assert hashlib.sha256(bridge.artifact_path.read_bytes()).hexdigest() == settings.AC_ICAM_V8_ARTIFACT_SHA256


@pytest.mark.parametrize("available", [True, False])
def test_current_release_contract_matches_runtime_for_all_prediction_states(available):
    bridge = ACICAMV8ModelBridge()
    clinical = dict(VALID_CLINICAL)
    if not available:
        clinical.pop("path_m")
    prediction = bridge.score({}, clinical, {}, metadata=CONFIRMED_CRC)
    assert prediction.risk_result["prediction_available"] is available
    declaration = prediction.model_features["input_contract"]["artifact_declaration"]
    assert declaration["matches_runtime"] is True
    assert declaration["runtime_required_but_artifact_optional"] == []
    assert declaration["optional_clinical_fields"] == ["icr_score"]
    assert declaration["authoritative_for_runtime"] is False


def test_contract_match_flag_is_computed_not_an_invented_approval():
    artifact = copy.deepcopy(ACICAMV8ModelBridge().artifact)
    policy = model_registry()["input_contract"]
    artifact["required_clinical_fields"] = policy["required_clinical_fields"]
    artifact["optional_clinical_fields"] = policy["optional_clinical_fields"]
    declaration = pfs_input_contract(artifact)["artifact_declaration"]
    assert declaration["matches_runtime"] is True
    assert declaration["runtime_required_but_artifact_optional"] == []
    assert declaration["authoritative_for_runtime"] is False
