from __future__ import annotations

from copy import deepcopy

import pytest

from research.rebuild_pharmacy_calibration_v2 import (
    DEFAULT_GRAPH_TABLE,
    expected_rule_thresholds,
    verify_thresholds,
)
from src import drug_knowledge
from src.clinical_report_builder import build_clinical_report
from src.clinical_standardizer import standardize_raw_payload
from src.pharmacy_advice import build_pharmacy_assistance
from src.pharmacy_engine import (
    _validate_knowledge_payload,
    build_pharmacy_assessment,
    load_pharmacy_knowledge_base,
)


FULL_PANEL = {
    "Fusobacterium": 0.35,
    "Porphyromonas": 0.15,
    "Prevotella": 0.15,
    "Streptococcus": 0.20,
    "Lactobacillus": 0.15,
}


def _features(**overrides):
    features = {
        "supported_microbe_input": {
            "Fusobacterium": 0.80,
            "Porphyromonas": 0.45,
            "Prevotella": 0.50,
            "Streptococcus": 0.55,
            "Lactobacillus": 0.40,
        },
        "defaulted_inputs": [],
        "out_of_training_range_inputs": [],
        "unsupported_microbes_ignored": [],
    }
    features.update(overrides)
    return features


def _risk(**overrides):
    risk = {
        "risk_score": 70.0,
        "risk_percentile": 70.0,
        "risk_level": "high",
        "prediction_reliability": "standard",
        "split_disagreement": 0.1,
        "model_release": "test_release",
    }
    risk.update(overrides)
    return risk


def _complete_metadata(**overrides):
    metadata = {
        "current_medications": [],
        "drug_allergies": [],
        "recent_antibiotics": 0,
        "recent_probiotics": 0,
        "renal_impairment": 0,
        "hepatic_impairment": 0,
        "pregnancy": 0,
    }
    metadata.update(overrides)
    return metadata


def _assessment(
    *,
    microbes=FULL_PANEL,
    features=None,
    risk=None,
    metadata=None,
    clinical=None,
):
    return build_pharmacy_assessment(
        submitted_microbes=microbes,
        clinical=clinical or {"age": 52, "family_history": 0},
        risk_result=risk or _risk(),
        model_features=features or _features(),
        metadata=metadata if metadata is not None else _complete_metadata(),
    )


def test_knowledge_base_references_existing_sources() -> None:
    knowledge = load_pharmacy_knowledge_base()
    source_ids = {source["source_id"] for source in knowledge["evidence_sources"]}

    assert knowledge["engine_version"] == "pharmacy_assistance_v3"
    assert all(
        set(rule["evidence_source_ids"]).issubset(source_ids)
        for rule in knowledge["marker_rules"]
    )
    assert len(knowledge["knowledge_sha256"]) == 64


def test_knowledge_base_validation_rejects_invalid_operator() -> None:
    knowledge = deepcopy(load_pharmacy_knowledge_base())
    knowledge["marker_rules"][0]["operator"] = "gte"

    with pytest.raises(ValueError, match="invalid operator"):
        _validate_knowledge_payload(knowledge)


def test_marker_thresholds_reproduce_from_reference_graph_table() -> None:
    knowledge = load_pharmacy_knowledge_base()

    expected, sample_count = expected_rule_thresholds(knowledge, DEFAULT_GRAPH_TABLE)

    assert verify_thresholds(knowledge, expected, sample_count) == []


def test_missing_lactobacillus_is_not_treated_as_zero() -> None:
    assessment = _assessment(
        microbes={"Fusobacterium": 0.18},
        features=_features(
            supported_microbe_input={
                "Fusobacterium": 0.50,
                "Porphyromonas": 0.0,
                "Prevotella": 0.0,
                "Streptococcus": 0.0,
                "Lactobacillus": 0.0,
            }
        ),
    )

    ids = {card["recommendation_id"] for card in assessment["recommendations"]}
    assert assessment["status"] == "limited"
    assert "Lactobacillus" in assessment["quality"]["missing_markers"]
    assert "lactobacillus_lower_quartile_review" not in ids


def test_marker_threshold_uses_panel_composition_and_preserves_submitted_value() -> None:
    assessment = _assessment()
    card = next(
        card
        for card in assessment["recommendations"]
        if card["recommendation_id"] == "fusobacterium_upper_quartile_review"
    )

    assert assessment["status"] == "standard"
    assert card["submitted_abundance"] == 0.35
    assert card["panel_composition"] == 0.35
    assert card["trigger"]["threshold_quantile"] == "q75"
    assert card["trigger"]["value_scale"] == "five_marker_panel_composition"
    assert card["allows_medication_change"] is False
    assert card["action_steps"]
    assert card["urgency_label"] == "优先处理"


def test_marker_composition_is_invariant_to_panel_total_scale() -> None:
    scaled_panel = {marker: value * 0.5 for marker, value in FULL_PANEL.items()}

    original = _assessment()
    scaled = _assessment(microbes=scaled_panel)
    original_card = next(
        card for card in original["recommendations"] if "trigger" in card
    )
    scaled_card = next(card for card in scaled["recommendations"] if "trigger" in card)

    assert scaled_card["recommendation_id"] == original_card["recommendation_id"]
    assert scaled_card["panel_composition"] == original_card["panel_composition"]


def test_out_of_training_range_withholds_marker_driven_cards() -> None:
    assessment = _assessment(
        risk=_risk(prediction_reliability="caution_out_of_training_range"),
        features=_features(
            out_of_training_range_inputs=["age"],
            out_of_training_range_details=[
                {
                    "field": "age",
                    "value": 90.0,
                    "training_minimum": 22.0,
                    "training_maximum": 84.0,
                    "affected_split_seeds": [42, 43],
                }
            ],
        ),
    )

    assert assessment["status"] == "withheld"
    assert all("trigger" not in card for card in assessment["recommendations"])
    assert assessment["recommendations"][0]["recommendation_id"] == "model_result_withheld_review"
    assert assessment["status_label"] == "暂时无法给出菌群相关建议"
    assert assessment["plain_language_summary"]["headline"] == "年龄超出当前模型研究范围，请先核对"
    reason = assessment["quality"]["status_reasons"][0]["message"]
    assert "年龄输入为 90" in reason
    assert "22 至 84" in reason
    assert "不要为了获得结果而修改数据" in reason


def test_withheld_model_keeps_independent_safety_and_guideline_context() -> None:
    assessment = _assessment(
        risk=_risk(prediction_reliability="caution_out_of_training_range"),
        features=_features(out_of_training_range_inputs=["age"]),
        metadata=_complete_metadata(
            current_medications=["ciprofloxacin 500 mg", "tizanidine 2 mg"],
            suspected_condition="irritable_bowel_syndrome",
        ),
    )

    interaction_card = next(
        card
        for card in assessment["recommendations"]
        if card["category"] == "drug_interaction_alert"
    )
    probiotic_card = next(
        card
        for card in assessment["recommendations"]
        if card["category"] == "probiotic_evidence"
    )

    assert interaction_card["urgency"] == "priority"
    assert probiotic_card["independent_of_model_result"] is True
    assert "已确认肠易激综合征" in probiotic_card["title"]
    assert "不使用本次菌群模型分数" in probiotic_card["decision_basis"]
    assert assessment["plain_language_summary"]["independent_guidance_count"] == 1


def test_unverified_backend_reliability_withholds_marker_driven_cards() -> None:
    assessment = _assessment(risk=_risk(prediction_reliability="unknown"))

    assert assessment["status"] == "withheld"
    assert assessment["summary"]["marker_trigger_count"] == 0
    assert any(
        reason["code"] == "unverified_model_reliability"
        for reason in assessment["quality"]["status_reasons"]
    )


def test_recent_antibiotics_limits_interpretation_and_adds_stewardship_card() -> None:
    assessment = _assessment(metadata=_complete_metadata(recent_antibiotics=1))
    ids = {card["recommendation_id"] for card in assessment["recommendations"]}

    assert assessment["status"] == "limited"
    assert "recent_antibiotic_exposure_review" in ids
    assert assessment["medication_context"]["recent_antibiotics"] is True


def test_missing_medication_history_requires_reconciliation() -> None:
    assessment = _assessment(metadata={})
    ids = {card["recommendation_id"] for card in assessment["recommendations"]}

    assert "medication_reconciliation_required" in ids
    assert assessment["status"] == "limited"
    assert assessment["summary"]["medication_history_complete"] is False
    assert assessment["summary"]["medication_context_complete"] is False
    assert assessment["medication_context"]["context_completeness"] == 0.0
    assert assessment["medication_context"]["interaction_screening_performed"] is False


def test_partial_medication_context_remains_limited() -> None:
    assessment = _assessment(
        metadata={"current_medications": [], "drug_allergies": []}
    )

    assert assessment["status"] == "limited"
    assert assessment["summary"]["medication_history_complete"] is True
    assert assessment["summary"]["medication_context_complete"] is False
    assert "recent_antibiotics" in assessment["medication_context"]["missing_fields"]


def _medication_assessment(**overrides):
    return _assessment(
        microbes={marker: 0.2 for marker in FULL_PANEL},
        risk=_risk(risk_level="low"),
        metadata=_complete_metadata(**overrides),
    )


@pytest.mark.parametrize("value", [None, "   ", [" ", "、"]])
def test_missing_history_is_not_a_completed_comparison(value) -> None:
    assessment = _medication_assessment(current_medications=["华法林口服"], drug_allergies=value)
    assert assessment["medication_context"]["missing_fields"] == ["drug_allergies"]
    assert assessment["summary"]["medication_history_complete"] is False
    assert assessment["quality"]["allergy_names"]["status"] == "missing"
    assert assessment["quality"]["allergy_screening_status"] == "missing_history"
    assert "未发现" not in assessment["plain_language_summary"]["headline"]


def test_explicit_none_is_neither_missing_nor_an_actual_comparison() -> None:
    assessment = _medication_assessment()
    assert assessment["status"] == "standard"
    assert assessment["summary"]["medication_history_complete"] is True
    assert assessment["quality"]["medication_names"]["status"] == "explicit_none"
    assert assessment["quality"]["allergy_names"]["status"] == "explicit_none"
    assert assessment["quality"]["allergy_screening_status"] == "not_applicable"
    checked = "".join(assessment["plain_language_summary"]["what_was_checked"])
    assert "尚未填写" not in checked and "已比较" not in checked


@pytest.mark.parametrize("field, quality_key, reason", [
    ("current_medications", "medication_names", "unresolved_medication_names"),
    ("drug_allergies", "allergy_names", "unresolved_allergy_names"),
])
@pytest.mark.parametrize("items, status", [
    (["未知"], "unmatched"),
    (["华法林和阿司匹林"], "ambiguous"),
    (["阿司匹林", "未知"], "partial"),
])
def test_each_incomplete_name_list_surfaces_its_own_issue(field, quality_key, reason, items, status) -> None:
    inputs = {"current_medications": ["华法林口服"], "drug_allergies": ["华法林"]}
    inputs[field] = items
    assessment = _medication_assessment(**inputs)

    assert assessment["status"] == "limited"
    quality = assessment["quality"]
    assert quality[quality_key]["status"] == status
    assert quality[quality_key]["input_count"] == len(items)
    assert [item["code"] for item in quality["status_reasons"]] == [reason]
    card = next(c for c in assessment["recommendations"] if c["recommendation_id"] == reason)
    assert items[-1] in card["rationale"]
    summary = assessment["plain_language_summary"]
    assert "未发现" not in summary["headline"]
    assert "过敏" in "".join(summary["what_was_not_checked"])
    if status != "partial":
        assert "已比较" not in "".join(summary["what_was_checked"])


def test_unresolved_names_do_not_hide_positive_allergy_or_interaction_alerts() -> None:
    metadata = standardize_raw_payload({"medication_context": {
        "current_medications": "华法林口服、未知药、ciprofloxacin、tizanidine",
        "drug_allergies": "华法林、阿司匹林、未知过敏原",
    }})["metadata"]
    assessment = _medication_assessment(**metadata)
    quality = assessment["quality"]
    assert {item["code"] for item in quality["status_reasons"]} == {
        "unresolved_medication_names", "unresolved_allergy_names"
    }
    assert quality["allergy_screening_status"] == "partial"
    assert quality["allergy_names"]["matched_count"] == 2
    assert quality["medication_names"]["matched_count"] == 3
    cards = assessment["recommendations"]
    assert {"medication_allergy_alert", "drug_interaction_alert"} <= {c["category"] for c in cards}
    assert {"unresolved_medication_names", "unresolved_allergy_names"} <= {
        c["recommendation_id"] for c in cards
    }
    summary = assessment["plain_language_summary"]
    assert summary["headline"] == "发现需要优先核对的用药安全提示"
    assert "过敏" in "".join(summary["what_was_not_checked"])


@pytest.mark.parametrize("allergies, matches", [
    ("华法林、阿司匹林和未知", 1),
    ("阿司匹林和未知", 0),
    ("未知和阿司匹林", 0),
])
def test_known_name_cannot_swallow_explicit_unknown_allergen(allergies, matches) -> None:
    metadata = standardize_raw_payload({"medication_context": {
        "current_medications": "华法林口服", "drug_allergies": allergies,
    }})["metadata"]
    assessment = _medication_assessment(**metadata)
    assert assessment["quality"]["allergy_names"]["unmatched_inputs"] == ["未知"]
    assert assessment["quality"]["allergy_screening_status"] == "partial"
    assert assessment["drug_knowledge"]["allergy_screening"]["match_count"] == matches
    assert "未发现" not in assessment["plain_language_summary"]["headline"]


def test_withheld_assessment_keeps_both_name_issues_and_confirmed_allergy_match() -> None:
    assessment = _assessment(
        risk=_risk(prediction_reliability="caution_out_of_training_range"),
        features=_features(out_of_training_range_inputs=["age"]),
        metadata=_complete_metadata(
            current_medications=["华法林口服", "未知药"],
            drug_allergies=["华法林", "华法林和阿司匹林"],
        ),
    )
    assert assessment["status"] == "withheld"
    assert assessment["quality"]["allergy_screening_status"] == "partial"
    assert assessment["plain_language_summary"]["headline"] == "发现需要优先核对的用药安全提示"
    assert {"exact_ingredient_allergy_match_warfarin", "unresolved_medication_names",
            "unresolved_allergy_names"} <= {c["recommendation_id"] for c in assessment["recommendations"]}


def test_unavailable_database_preserves_both_inputs_without_claiming_a_check(monkeypatch) -> None:
    def unavailable():
        raise OSError("no database")

    monkeypatch.setattr(drug_knowledge, "load_label_database", unavailable)
    assessment = _medication_assessment(current_medications=["华法林口服"], drug_allergies=["华法林"])
    assert assessment["quality"]["allergy_screening_status"] == "knowledge_database_unavailable"
    assert assessment["quality"]["allergy_names"]["coverage"] is None
    assert assessment["medication_context"]["drug_allergies"] == ["华法林"]
    assert assessment["medication_context"]["current_medications"] == ["华法林口服"]
    summary = assessment["plain_language_summary"]
    assert "未发现" not in summary["headline"]
    assert "已比较" not in "".join(summary["what_was_checked"])


def test_assessment_summary_counts_only_marker_triggers() -> None:
    assessment = _assessment()

    assert assessment["summary"]["recommendation_count"] == len(
        assessment["recommendations"]
    )
    assert assessment["summary"]["marker_trigger_count"] == 1
    assert assessment["summary"]["medication_change_allowed"] is False
    assert assessment["plain_language_summary"]["urgent_count"] >= 1
    assert assessment["plain_language_summary"]["what_to_do_now"]
    assert all(card["action_steps"] for card in assessment["recommendations"])


def test_current_medication_returns_label_evidence_without_selecting_dose() -> None:
    assessment = _assessment(
        metadata=_complete_metadata(current_medications=["metformin 500 mg twice daily"])
    )

    assert assessment["summary"]["label_lookup_performed"] is True
    assert assessment["summary"]["label_record_count"] == 1
    assert assessment["summary"]["patient_specific_dose_selected"] is False
    record = assessment["drug_knowledge"]["label_lookup"]["records"][0]
    assert record["drug_id"] == "metformin"
    assert record["dose_and_course_reference"]["patient_specific_dose_selected"] is False
    assert "并未替当前患者选择剂量" in record["dose_and_course_reference"]["interpretation"]
    assert record["review_prompt"].startswith("先核对实际药名")
    assert record["source"]["dailymed_url"].startswith("https://dailymed.nlm.nih.gov/")
    assert all(
        card["recommendation_id"] != "official_label_evidence_available"
        for card in assessment["recommendations"]
    )


def test_high_priority_interaction_match_is_limited_and_non_prescriptive() -> None:
    assessment = _assessment(
        metadata=_complete_metadata(
            current_medications=["ciprofloxacin 500 mg", "tizanidine 2 mg"]
        )
    )

    assert assessment["summary"]["interaction_screening_performed"] is True
    assert assessment["summary"]["comprehensive_interaction_screening_performed"] is False
    assert assessment["summary"]["high_priority_interaction_match_count"] == 1
    card = next(
        card
        for card in assessment["recommendations"]
        if card["category"] == "drug_interaction_alert"
    )
    assert card["urgency"] == "priority"
    assert card["allows_medication_change"] is False
    assert "ciprofloxacin 500 mg" in card["title"]
    assert "tizanidine 2 mg" in card["title"]
    assert "CYP" not in card["title"]
    assert card["action_steps"][0].startswith("尽快联系开药医生或临床药师")
    assert assessment["plain_language_summary"]["headline"] == "发现需要优先核对的用药安全提示"
    assert card["interaction_match"]["clinical_category"] == "historical_consensus_review"
    assert card["evidence_level"] == "historical_consensus_review"
    assert card["evidence_source_ids"] == ["ONC_HIGH_PRIORITY_DDI_2012"]
    assert "历史共识" in card["title"] and "给药途径待确认" in card["title"]
    assert card["interaction_match"]["action_zh"] in card["action_steps"]
    assert assessment["summary"]["interaction_screening_status"] == "requires_route_confirmation"
    assert assessment["status"] == "limited"


@pytest.mark.parametrize("left,right,category,label,urgency", [
    ("apixaban oral", "aspirin oral", "monitoring_required", "需要监测", "routine"),
    ("capecitabine oral", "warfarin oral", "monitoring_required", "需要监测", "priority"),
    ("clopidogrel oral", "omeprazole oral", "avoid_combination", "建议避免联用", "priority"),
    ("venetoclax oral", "posaconazole oral", "context_dependent_review", "治疗情境", "priority"),
    ("aprepitant oral", "dexamethasone oral", "context_dependent_review", "治疗情境", "routine"),
])
def test_interaction_category_is_independent_of_label_review_urgency(left, right, category, label, urgency):
    assessment = _medication_assessment(current_medications=[right, left])
    card, = [item for item in assessment["recommendations"] if "interaction_match" in item]
    match, = assessment["drug_knowledge"]["interaction_screening"]["matches"]
    assert card["interaction_match"] == match
    assert match["clinical_category"] == category
    assert label in card["title"] and "给药途径待确认" not in card["title"]
    assert card["urgency"] == urgency
    assert card["evidence_level"] == match["severity"]
    assert set(card["evidence_source_ids"]) == {"OPENFDA_LABEL_CURRENT", "DAILYMED_SPL_CURRENT"}
    assert card["suggestion"] == match["action_zh"] == card["action_steps"][0]
    assert match["alert_title"] in card["rationale"]
    assert "严重相互作用" not in card["rationale"] and "共识" not in card["decision_basis"]
    assert card["allows_medication_change"] is False
    summary = assessment["summary"]
    assert summary["interaction_match_count"] == 1
    assert summary["high_priority_interaction_match_count"] == int(urgency == "priority")
    review, = summary["interaction_reviews"]
    assert review["clinical_category"] == category and review["urgency"] == urgency
    assert review["action_zh"] == match["action_zh"]
    assert review["evidence_level"] == card["evidence_level"]
    assert review["requires_route_confirmation"] is False
    plain = assessment["plain_language_summary"]
    assert ("优先" in plain["headline"]) == (urgency == "priority")
    assert match["action_zh"] in "".join(plain["what_to_do_now"])
    assert label in "".join(plain["what_was_checked"])
    assert "说明书" in "".join(plain["what_was_checked"])


def test_missing_route_is_a_conditional_signal_not_a_completed_review():
    assessment = _medication_assessment(current_medications=["apixaban", "aspirin oral"])
    coverage = assessment["quality"]["interaction_coverage"]
    assert assessment["status"] == "limited"
    assert coverage["status"] == "requires_route_confirmation"
    assert coverage["label_route_unconfirmed_inputs"] == ["apixaban"]
    assert coverage["pairs_with_applicable_rule_count"] == coverage["pair_count"] == 1
    review, = assessment["summary"]["interaction_reviews"]
    assert review["requires_route_confirmation"] is True
    assert review["urgency"] == "routine"
    card = next(c for c in assessment["recommendations"] if "interaction_match" in c)
    assert "给药途径待确认" in card["title"]
    assert "途径" in card["action_steps"][0]
    assert review["action_zh"] in card["action_steps"]
    plain = assessment["plain_language_summary"]
    assert "给药途径待确认" in "".join(plain["what_to_do_now"])
    assert "途径" in "".join(plain["what_was_not_checked"])


@pytest.mark.parametrize("medications,status,detail", [
    (["apixaban oral", "warfarin oral"], "no_applicable_pair_rule", "组合没有适用规则"),
    (["metformin oral", "linaclotide oral"], "incomplete_drug_coverage", "linaclotide oral"),
    (["fluorouracil cream", "warfarin oral"], "incomplete_route_coverage", "途径不在"),
])
def test_recognized_names_do_not_imply_pair_coverage(medications, status, detail):
    assessment = _medication_assessment(current_medications=medications)
    assert assessment["status"] == "limited"
    assert assessment["quality"]["medication_names"]["coverage"] == 1
    coverage = assessment["quality"]["interaction_coverage"]
    assert coverage["status"] == status
    assert coverage["pair_count"] == 1 and coverage["pairs_with_applicable_rule_count"] == 0
    assert assessment["summary"]["interaction_screening_performed"] is False
    assert assessment["summary"]["interaction_match_count"] == 0
    plain = assessment["plain_language_summary"]
    assert "未发现" not in plain["headline"]
    assert "最高风险" not in "".join(plain["what_was_checked"])
    assert detail in "".join(plain["what_was_not_checked"])
    assert "不代表安全" in plain["safety_note"]


def test_mixed_priorities_and_partial_pair_coverage_keep_each_action_and_allergy():
    assessment = _medication_assessment(
        current_medications=["clopidogrel oral", "warfarin oral", "omeprazole oral"],
        drug_allergies=["华法林", "未知"],
    )
    assert assessment["quality"]["allergy_screening_status"] == "partial"
    assert assessment["drug_knowledge"]["allergy_screening"]["match_count"] == 1
    coverage = assessment["quality"]["interaction_coverage"]
    assert coverage["status"] == "incomplete_pair_coverage"
    assert (coverage["pairs_with_applicable_rule_count"], coverage["pair_count"]) == (2, 3)
    summary = assessment["summary"]
    assert summary["interaction_match_count"] == 2
    assert summary["high_priority_interaction_match_count"] == 1
    assert {item["urgency"] for item in summary["interaction_reviews"]} == {"priority", "routine"}
    plain = assessment["plain_language_summary"]
    assert "过敏" in "".join(plain["what_was_not_checked"])
    assert "过敏" in "".join(plain["what_to_do_now"])
    assert "2/3" in "".join(plain["what_was_checked"])


def test_same_normalized_ingredient_is_reconciled_without_inferring_duplicate_prescribing():
    medications = ["华法林口服", "warfarin oral", "华法林口服"]
    assessment = _medication_assessment(current_medications=medications)
    assert assessment["medication_context"]["current_medications"] == medications
    assert assessment["status"] == "limited"
    group, = assessment["quality"]["possible_duplicate_ingredients"]
    assert group["drug_id"] == "warfarin" and group["inputs"] == medications
    assert assessment["quality"]["interaction_coverage"]["pair_count"] == 0
    assert assessment["summary"]["interaction_screening_performed"] is False
    assert assessment["summary"]["possible_duplicate_ingredient_count"] == 1
    card, = [c for c in assessment["recommendations"] if "可能重复登记待核对" in c["title"]]
    assert card["category"] == "medication_reconciliation" and card["urgency"] == "routine"
    assert card["allows_medication_change"] is False
    assert all(item in card["rationale"] for item in medications)
    assert "可能重复登记待核对" in assessment["plain_language_summary"]["headline"]
    assert not any("interaction_match" in card for card in assessment["recommendations"])


def test_duplicate_routes_do_not_suppress_real_matches_or_make_ambiguous_names_duplicates():
    assessment = _medication_assessment(
        current_medications=["fluorouracil cream", "氟尿嘧啶静脉", "warfarin oral",
                             "未知", "未知", "华法林和阿司匹林", "华法林和阿司匹林"],
        drug_allergies=["华法林", "未知"],
    )
    assert [item["drug_id"] for item in assessment["quality"]["possible_duplicate_ingredients"]] == ["fluorouracil"]
    assert assessment["quality"]["allergy_screening_status"] == "partial"
    assert assessment["quality"]["interaction_coverage"]["route_excluded_match_count"] == 1
    assert assessment["summary"]["interaction_match_count"] == 1
    assert {"medication_allergy_alert", "drug_interaction_alert"} <= {c["category"] for c in assessment["recommendations"]}


def test_ddi_database_failure_does_not_erase_label_or_allergy_information(monkeypatch):
    def unavailable():
        raise OSError("no DDI")

    monkeypatch.setattr(drug_knowledge, "load_ddi_database", unavailable)
    assessment = _medication_assessment(
        current_medications=["apixaban oral", "warfarin oral"], drug_allergies=["华法林"],
    )
    assert assessment["status"] == "limited"
    assert assessment["summary"]["interaction_screening_status"] == "ddi_database_unavailable"
    assert assessment["summary"]["label_record_count"] == 2
    assert assessment["quality"]["interaction_coverage"]["pairs_with_applicable_rule_count"] is None
    assert assessment["drug_knowledge"]["allergy_screening"]["match_count"] == 1
    assert "规则无法读取" in "".join(assessment["plain_language_summary"]["what_was_not_checked"])


def test_dailymed_index_keeps_source_and_link_without_claiming_offline_text(monkeypatch):
    names = ["apixaban oral", "aspirin oral"]
    review = drug_knowledge.build_drug_knowledge_review(
        current_medications=names, drug_allergies=[], metadata={},
    )
    lookup = review["label_lookup"]
    product_url = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=test-product"
    lookup.update(offline_excerpt_count=1, index_only_count=1)
    lookup["records"][0].update(
        source={"source_id": "DAILYMED_INDEX_V3", "dailymed_url": product_url},
        index_only=True, sections={},
    )
    match, = review["interaction_screening"]["matches"]
    match.update(
        rule_id="test_dailymed_rule",
        evidence={"source_id": "DAILYMED_INDEX_V3", "url": product_url},
        evidence_source_ids=["DAILYMED_SPL_CURRENT"],
    )
    monkeypatch.setattr("src.pharmacy_engine.build_drug_knowledge_review", lambda **kwargs: review)
    assessment = _medication_assessment(current_medications=names)
    card, = [item for item in assessment["recommendations"] if "interaction_match" in item]
    assert card["urgency"] == "routine"
    assert card["evidence_source_ids"] == ["DAILYMED_SPL_CURRENT"]
    assert card["evidence_level"] == "dailymed_index_review"
    assert "DailyMed 产品索引" in card["decision_basis"]
    assert "共识" not in card["decision_basis"] and "openFDA" not in card["decision_basis"]
    compact, = assessment["summary"]["interaction_reviews"]
    assert compact["evidence"] == {"source_id": "DAILYMED_INDEX_V3", "url": product_url}
    assert compact["evidence_source_ids"] == ["DAILYMED_SPL_CURRENT"]
    assert assessment["summary"]["label_record_count"] == 2
    checked = "".join(assessment["plain_language_summary"]["what_was_checked"])
    assert "离线说明书摘录 1 条" in checked and "仅 DailyMed 索引 1 条" in checked
    assert "2 份" not in checked


def test_guarded_probiotic_options_require_exact_guideline_context() -> None:
    assessment = _assessment(
        metadata=_complete_metadata(
            recent_antibiotics=1,
            suspected_condition="c_difficile_prevention_during_antibiotics",
        )
    )

    support = assessment["drug_knowledge"]["probiotic_decision_support"]
    assert support["status"] == "guideline_options_available"
    assert support["candidate_count"] == 4
    assert all(candidate["dose_selected"] is False for candidate in support["candidates"])
    assert assessment["summary"]["probiotic_candidate_count"] == 4


def test_assessment_returns_every_used_evidence_source() -> None:
    assessment = _assessment(
        metadata=_complete_metadata(recent_antibiotics=1, recent_probiotics=1),
        clinical={"age": 55, "family_history": 1},
    )
    used_source_ids = {
        source_id
        for card in assessment["recommendations"]
        for source_id in card["evidence_source_ids"]
    }
    returned_source_ids = {
        source["source_id"] for source in assessment["evidence_sources"]
    }

    assert returned_source_ids == used_source_ids
    assert all(card["allows_medication_change"] is False for card in assessment["recommendations"])


def test_special_population_flag_requires_priority_review() -> None:
    assessment = _assessment(metadata=_complete_metadata(renal_impairment=1))
    card = next(
        card
        for card in assessment["recommendations"]
        if card["recommendation_id"] == "special_population_medication_review"
    )

    assert card["urgency"] == "priority"
    assert card["allows_medication_change"] is False


def test_screening_card_is_age_context_not_a_microbiome_indication() -> None:
    assessment = _assessment(clinical={"age": 55, "family_history": 1})
    card = next(
        card
        for card in assessment["recommendations"]
        if card["recommendation_id"] == "guideline_screening_status_review"
    )

    assert card["evidence_level"] == "preventive_guideline"
    assert "菌群结果本身不能决定" in card["action_steps"][-1]


def test_clinical_report_reuses_the_unified_assessment() -> None:
    assessment = _assessment()
    model_report = {
        "top_microbes": [["Fusobacterium", 0.18]],
        "risk_result": _risk(),
        "recommendations": assessment["recommendations"],
        "pharmacy_assessment": assessment,
    }
    standardized = {"metadata": {"sample_id": "TEST-001"}}

    advice = build_pharmacy_assistance(model_report, standardized["metadata"])
    report = build_clinical_report(standardized, model_report, advice)

    assert report["pharmacy_assessment"] == assessment
    assert report["pharmacological_assistance"] == assessment["recommendations"]
    assert report["microbiome_findings"]["rule_trigger_count"] == 1
