from __future__ import annotations

import pytest

from src.clinical_standardizer import standardize_raw_payload
from src.validators import validate_payload


def test_standardizer_rejects_non_numeric_value_instead_of_replacing_with_zero() -> None:
    payload = {
        "demographics": {"age": "not-a-number"},
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]},
    }

    with pytest.raises(ValueError, match="demographics.age"):
        standardize_raw_payload(payload)


def test_standardizer_omits_missing_optional_numeric_fields() -> None:
    payload = {
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]},
    }

    standardized = standardize_raw_payload(payload)

    assert standardized["clinical"] == {}
    assert standardized["metabolites"] == {}


def test_standardizer_preserves_negative_value_for_canonical_validation() -> None:
    payload = {
        "demographics": {"age": -1},
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": -0.2}]},
    }

    standardized = standardize_raw_payload(payload)
    ok, errors = validate_payload(standardized)

    assert ok is False
    assert any("clinical.age" in error for error in errors)
    assert any("microbes.Fusobacterium" in error for error in errors)


def test_standardizer_rejects_unknown_binary_text() -> None:
    payload = {
        "history": {"smoking": "sometimes maybe"},
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]},
    }

    with pytest.raises(ValueError, match="history.smoking"):
        standardize_raw_payload(payload)


def test_standardizer_rejects_non_object_raw_section() -> None:
    payload = {
        "history": ["not", "an", "object"],
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]},
    }

    with pytest.raises(ValueError, match="history 必须是 JSON 对象"):
        standardize_raw_payload(payload)


def test_standardizer_preserves_structured_medication_context() -> None:
    payload = {
        "demographics": {"pregnancy": "no"},
        "history": {
            "recent_antibiotics": "yes",
            "recent_probiotics": "no",
        },
        "medication_context": {
            "current_medications": "metformin 500 mg, vitamin D",
            "drug_allergies": ["penicillin: rash"],
            "renal_impairment": "no",
            "hepatic_impairment": "yes",
        },
        "oral_microbiome": {"taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]},
    }

    standardized = standardize_raw_payload(payload)
    metadata = standardized["metadata"]

    assert metadata["current_medications"] == ["metformin 500 mg", "vitamin D"]
    assert metadata["drug_allergies"] == ["penicillin: rash"]
    assert metadata["recent_antibiotics"] == 1.0
    assert metadata["recent_probiotics"] == 0.0
    assert metadata["renal_impairment"] == 0.0
    assert metadata["hepatic_impairment"] == 1.0
    assert metadata["pregnancy"] == 0.0


def test_standardizer_preserves_v8_oncology_contract() -> None:
    payload = {
        "demographics": {"age": 62, "sex": "female"},
        "oncology": {
            "stage": 3,
            "path_t": 3,
            "path_n": 1,
            "path_m": 0,
            "tumor_location": "Colon Sigmoideum",
            "tumor_morphology": "Adenocarcinoma",
            "icr_score": 7.1,
        },
        "oral_microbiome": {},
    }

    standardized = standardize_raw_payload(payload)

    assert standardized["clinical"] == {
        "age": 62.0,
        "sex": "female",
        "stage": 3.0,
        "path_t": 3.0,
        "path_n": 1.0,
        "path_m": 0.0,
        "icr_score": 7.1,
        "tumor_location": "Colon Sigmoideum",
        "tumor_morphology": "Adenocarcinoma",
    }


def test_standardizer_treats_explicit_none_as_reported_empty_list() -> None:
    payload = {
        "medication_context": {
            "current_medications": "无",
            "drug_allergies": "no known allergies",
        },
        "oral_microbiome": {
            "taxa": [{"taxon": "Fusobacterium", "abundance": 0.2}]
        },
    }

    standardized = standardize_raw_payload(payload)

    assert standardized["metadata"]["current_medications"] == []
    assert standardized["metadata"]["drug_allergies"] == []


@pytest.mark.parametrize("section", ["medication_context", "history"])
@pytest.mark.parametrize("value", [None, "", " \t　", ",，、;；\r\n", ["", " \t"], [None, "、；"]])
def test_blank_medication_lists_are_not_a_negative_history(section, value) -> None:
    payload = {section: {"current_medications": value, "drug_allergies": value}}

    metadata = standardize_raw_payload(payload)["metadata"]

    assert "current_medications" not in metadata
    assert "drug_allergies" not in metadata


@pytest.mark.parametrize("value", [[], "无", ["无"], " None； ", "no"])
def test_explicit_empty_list_takes_precedence_over_history(value) -> None:
    metadata = standardize_raw_payload({
        "medication_context": {"current_medications": value, "drug_allergies": value},
        "history": {"current_medications": ["华法林"], "drug_allergies": ["阿司匹林"]},
    })["metadata"]

    assert metadata["current_medications"] == metadata["drug_allergies"] == []


def test_blank_primary_field_keeps_history_and_chinese_list_items() -> None:
    metadata = standardize_raw_payload({
        "history": {"current_medications": "华法林口服、阿司匹林"},
        "medication_context": {
            "current_medications": "、 ",
            "drug_allergies": ["华法林：皮疹、阿司匹林", " ", "未知", "无"],
        },
    })["metadata"]

    assert metadata["current_medications"] == ["华法林口服", "阿司匹林"]
    assert metadata["drug_allergies"] == ["华法林：皮疹", "阿司匹林", "未知"]


def test_structured_lists_keep_route_and_reaction_details_attached() -> None:
    context = {
        "current_medications": ["华法林，口服", "metformin, 500 mg"],
        "drug_allergies": ["阿司匹林：皮疹，既往不详", "华法林和阿司匹林"],
    }
    metadata = standardize_raw_payload({"medication_context": context})["metadata"]

    assert metadata["current_medications"] == context["current_medications"]
    assert metadata["drug_allergies"] == context["drug_allergies"]


def test_validator_rejects_invalid_canonical_medication_context() -> None:
    payload = {
        "microbes": {"Fusobacterium": 0.2},
        "clinical": {},
        "metabolites": {},
        "metadata": {
            "current_medications": "not-a-list",
            "renal_impairment": 2,
        },
    }

    ok, errors = validate_payload(payload)

    assert ok is False
    assert any("metadata.current_medications" in error for error in errors)
    assert any("metadata.renal_impairment" in error for error in errors)
