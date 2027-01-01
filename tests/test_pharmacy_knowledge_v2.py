from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re

import pytest

from research.build_drug_knowledge_v2 import (
    CHECKPOINT, DATA, RULE_SPECS, build_rules, make_seed,
)
from src import drug_knowledge as knowledge


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_snapshot_preserves_all_legacy_records_without_count_padding():
    old = knowledge.load_label_database("v1")
    new = knowledge.load_label_database()
    by_id = {record["drug_id"]: record for record in new["records"]}
    assert len(by_id) >= 100
    assert all(by_id[record["drug_id"]] == record for record in old["records"])
    assert len({record["rxnorm"]["rxcui"] for record in new["records"]}) == len(by_id)
    assert new["coverage"]["new_v2_count"] == len(by_id) - 46
    assert sum(new["coverage"]["category_counts"].values()) == len(by_id)
    assert new["coverage"]["complete"] is True
    assert new["failures"] == []
    for category in ("gastrointestinal", "oncology", "supportive", "cardiometabolic",
                     "antibiotic", "analgesic", "antithrombotic"):
        assert new["coverage"]["category_counts"][category] >= 5


def test_seed_has_unique_ids_and_explicit_route_scope():
    seed = make_seed()
    ids = [medication["drug_id"] for medication in seed["medications"]]
    assert len(ids) == len(set(ids))
    assert all(item["route_preferences"] and item["category"] != "other"
               for item in seed["medications"])


def test_sources_are_hash_verified_and_label_routes_are_real():
    snapshot = knowledge.load_label_database()
    checkpoint = read_json(CHECKPOINT)
    inventory = snapshot["drug_inventory"]
    for record in snapshot["records"]:
        assert set(inventory[record["drug_id"]]["reviewed_routes"]).intersection(record["openfda"]["routes"])
        assert record["openfda"]["route_preference_matched"] is True
        assert record["openfda"]["dailymed_url"].startswith("https://dailymed.nlm.nih.gov/")
        assert record["rxnorm"]["lookup_url"].startswith("https://rxnav.nlm.nih.gov/")
        assert record["openfda"]["query_url"].startswith("https://api.fda.gov/")
        if inventory[record["drug_id"]]["origin"] == "collected_v2":
            verified = checkpoint["dailymed"][record["drug_id"]]
            assert verified["set_id"] == record["openfda"]["set_id"]
            assert len(verified["response_sha256"]) == 64
            assert verified["retrieved_at"]
    manifest = read_json(DATA / "source_manifest_v2.json")
    for name, metadata in manifest["files"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == metadata["sha256"]
    assert checkpoint["requests"]
    assert all(event.get("response_sha256") or event.get("error") for event in checkpoint["requests"])


def test_legacy_rules_preserved_and_modern_evidence_reproducible():
    legacy = knowledge.load_ddi_database("v1")
    current = knowledge.load_ddi_database()
    by_id = {rule["rule_id"]: rule for rule in current["rules"]}
    assert len(by_id) >= 25
    assert all(by_id[rule["rule_id"]] == rule for rule in legacy["rules"])
    assert by_id["onc_ddi_21_qt_qt"]["screening_supported"] is False
    rebuilt = build_rules(read_json(RULE_SPECS), read_json(CHECKPOINT), legacy)
    assert rebuilt["rule_failures"] == []
    assert rebuilt["rules_sha256"] == current["rules_sha256"]
    assert rebuilt["drug_groups_sha256"] == current["drug_groups_sha256"]


def test_builder_rejects_unverified_rule_instead_of_inventing_evidence():
    specs = deepcopy(read_json(RULE_SPECS))
    missing_id = specs["rules"][0]["rule_id"]
    specs["rules"][0]["verified_excerpt"] = "THIS EVIDENCE DOES NOT EXIST"
    rebuilt = build_rules(specs, read_json(CHECKPOINT), knowledge.load_ddi_database("v1"))
    assert rebuilt["rule_failures"][0]["rule_id"] == missing_id
    assert missing_id not in {rule["rule_id"] for rule in rebuilt["rules"]}


def test_v2_inventory_and_ddi_hashes_reject_tampering():
    snapshot = deepcopy(knowledge.load_label_database())
    snapshot["drug_inventory"]["metformin"]["retrieved_at"] = "2099-01-01"
    with pytest.raises(ValueError, match="drug_inventory_sha256"):
        knowledge._validate_label_database(snapshot)
    ddi = deepcopy(knowledge.load_ddi_database())
    ddi["rules"][-1]["clinical_category"] = "contraindicated"
    with pytest.raises(ValueError, match="rules_sha256"):
        knowledge._validate_ddi_database(ddi)


def test_all_new_rules_have_traceability_and_non_prescriptive_actions():
    rules = knowledge.load_ddi_database()["rules"]
    modern = [rule for rule in rules if rule["rule_id"].startswith("label_v2_")]
    assert len(modern) >= 10
    assert {"monitoring_required", "avoid_combination", "context_dependent_review"}.issubset(
        {rule["clinical_category"] for rule in modern})
    for rule in modern:
        evidence = rule["evidence"]
        assert len(evidence["record_sha256"]) == len(evidence["section_sha256"]) == 64
        assert evidence["set_id"] in evidence["url"]
        assert evidence["effective_time"] and evidence["retrieved_at"]
        assert rule["route_constraints"]["left"] and rule["route_constraints"]["right"]
        assert "医生" in rule["action_zh"] or "药师" in rule["action_zh"]
        assert not re.search(r"\d+\s*(mg|毫克|片|粒|天)", rule["action_zh"], re.I)


@pytest.mark.parametrize("left,right,rule_id,category", [
    ("阿哌沙班口服", "伊曲康唑口服", "label_v2_apixaban_inhibitors", "context_dependent_review"),
    ("apixaban oral", "rifampin oral", "label_v2_apixaban_inducers", "avoid_combination"),
    ("clopidogrel oral", "esomeprazole oral", "label_v2_clopidogrel_ppi", "avoid_combination"),
    ("spironolactone oral", "potassium chloride oral", "label_v2_spironolactone_potassium", "monitoring_required"),
])
def test_new_interactions_match_both_orders_without_category_escalation(left, right, rule_id, category):
    for medications in ([left, right], [right, left]):
        result = knowledge.screen_high_priority_interactions(knowledge.normalize_medication_inputs(medications))
        match = next(item for item in result["matches"] if item["rule_id"] == rule_id)
        assert match["clinical_category"] == category
        assert match["requires_route_confirmation"] is False
        assert match["allows_automatic_medication_change"] is False
        assert match["evidence"]["url"].startswith("https://dailymed.nlm.nih.gov/")


def test_every_modern_rule_matches_a_collected_pair():
    ddi = knowledge.load_ddi_database()
    groups = {group["group_id"]: group["members"] for group in ddi["drug_groups"]}
    for rule in ddi["rules"]:
        if not rule["rule_id"].startswith("label_v2_"):
            continue
        left, right = groups[rule["left_group_id"]][0], groups[rule["right_group_id"]][0]
        result = knowledge.screen_high_priority_interactions(knowledge.normalize_medication_inputs([left, right]))
        assert rule["rule_id"] in {match["rule_id"] for match in result["matches"]}
        assert all(match["requires_route_confirmation"] for match in result["matches"])


def test_route_mismatch_is_not_applied_as_systemic_interaction():
    normalized = knowledge.normalize_medication_inputs(["clopidogrel oral", "omeprazole topical"])
    screening = knowledge.screen_high_priority_interactions(normalized)
    assert "label_v2_clopidogrel_ppi" not in {item["rule_id"] for item in screening["matches"]}
    assert screening["route_excluded_matches"]
    assert screening["screening_status"] == "incomplete_route_coverage"
    assert screening["interaction_screening_performed"] is False
    review = knowledge.build_drug_knowledge_review(current_medications=["vancomycin intravenous"], drug_allergies=[], metadata={})
    assert review["label_lookup"]["route_mismatch_inputs"] == ["vancomycin intravenous"]


def test_caution_not_classwide_contraindication_and_negative_is_not_safe():
    screening = knowledge.screen_high_priority_interactions(
        knowledge.normalize_medication_inputs(["clopidogrel", "pantoprazole"]))
    assert "label_v2_clopidogrel_ppi" not in {match["rule_id"] for match in screening["matches"]}
    screening = knowledge.screen_high_priority_interactions(
        knowledge.normalize_medication_inputs(["apixaban", "clarithromycin"]))
    assert "label_v2_apixaban_inhibitors" not in {match["rule_id"] for match in screening["matches"]}
    assert screening["negative_result_excludes_other_interactions"] is False


def test_known_drug_without_rules_is_not_complete_negative_screen():
    review = knowledge.build_drug_knowledge_review(
        current_medications=["metformin", "linaclotide", "unrecognized test product"],
        drug_allergies=[], metadata={})
    assert review["normalization"]["covered_drugs"] == ["metformin", "linaclotide"]
    assert review["normalization"]["unrecognized_drugs"] == ["unrecognized test product"]
    screening = review["interaction_screening"]
    assert screening["interaction_screening_performed"] is False
    assert "linaclotide" in screening["drugs_without_ddi_rules"]
    assert screening["negative_result_excludes_other_interactions"] is False
    screening = knowledge.screen_high_priority_interactions(knowledge.normalize_medication_inputs(["metformin", "linaclotide"]))
    assert screening["screening_status"] == "incomplete_drug_coverage"


def test_multiple_drugs_on_one_line_are_not_silently_reduced_to_one():
    normalized = knowledge.normalize_medication_inputs(["apixaban and omeprazole", "阿哌沙班和奥美拉唑"])
    assert all(item["status"] == "ambiguous" for item in normalized)
    screening = knowledge.screen_high_priority_interactions(normalized)
    assert screening["interaction_screening_performed"] is False
    assert screening["matches"] == []


def test_missing_v2_explicitly_falls_back_to_v1_with_degraded_provenance(monkeypatch, tmp_path):
    monkeypatch.setattr(knowledge, "LABEL_DATABASE_PATH", tmp_path / "absent_v2.json")
    knowledge.load_label_database.cache_clear()
    try:
        review = knowledge.build_drug_knowledge_review(current_medications=["apixaban", "ritonavir"], drug_allergies=[], metadata={})
        assert review["available"] is True
        assert review["status"] == "degraded_knowledge_coverage"
        assert review["database"]["dataset_id"] == "goa_openfda_label_evidence_v1"
        assert review["database"]["load_provenance"]["fallback_used"] is True
        assert review["database"]["load_provenance"]["fallback_reason"]
        assert review["interaction_screening"]["negative_result_excludes_other_interactions"] is False
    finally:
        knowledge.load_label_database.cache_clear()


def test_missing_ddi_keeps_labels_and_explicit_legacy_rule_provenance(monkeypatch, tmp_path):
    monkeypatch.setattr(knowledge, "DDI_DATABASE_PATH", tmp_path / "absent_v2.json")
    knowledge.load_ddi_database.cache_clear()
    try:
        review = knowledge.build_drug_knowledge_review(current_medications=["apixaban", "ritonavir"], drug_allergies=[], metadata={})
        assert review["label_lookup"]["record_count"] == 2
        assert review["status"] == "degraded_knowledge_coverage"
        assert review["interaction_screening"]["load_provenance"]["loaded_version"] == "v1"
        assert review["interaction_screening"]["load_provenance"]["fallback_used"] is True
        assert review["interaction_screening"]["negative_result_excludes_other_interactions"] is False
    finally:
        knowledge.load_ddi_database.cache_clear()


def test_both_versions_unavailable_remains_explicit_not_negative(monkeypatch, tmp_path):
    monkeypatch.setattr(knowledge, "LABEL_DATABASE_PATH", tmp_path / "absent_v2.json")
    monkeypatch.setattr(knowledge, "LEGACY_LABEL_DATABASE_PATH", tmp_path / "absent_v1.json")
    review = knowledge.build_drug_knowledge_review(current_medications=["apixaban"], drug_allergies=[], metadata={})
    assert review["available"] is False
    assert review["interaction_screening"]["screening_status"] == "knowledge_database_unavailable"
    assert review["interaction_screening"]["negative_result_excludes_other_interactions"] is False


def test_fallback_auto_recovers_when_v2_published(monkeypatch, tmp_path):
    path = tmp_path / "snapshot_v2.json"
    payload = deepcopy(knowledge.load_label_database())
    monkeypatch.setattr(knowledge, "LABEL_DATABASE_PATH", path)
    assert knowledge.load_label_database()["load_provenance"]["degraded"] is True
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert knowledge.load_label_database()["load_provenance"]["loaded_version"] == "v2"
    path.write_text("invalid-json", encoding="utf-8")
    assert knowledge.load_label_database()["load_provenance"]["degraded"] is True


def test_expiry_tracks_individual_sources_not_just_snapshot_date():
    now = datetime.now(timezone.utc)
    stale = (now - timedelta(days=60)).isoformat()
    snapshot = {"generated_at": now.isoformat(), "drug_inventory": {"test": {"retrieved_at": stale}},
                "records": [{"drug_id": "test", "openfda": {"effective_time": "20200101"}}]}
    freshness = knowledge._database_freshness(snapshot)
    assert freshness["age_days"] == 0
    assert freshness["refresh_due"] is True
    assert freshness["source_refresh_due_drug_ids"] == ["test"]
    assert knowledge._source_freshness(None)["refresh_due"] is True
    assert knowledge._source_freshness((now + timedelta(days=3)).isoformat())["clock_anomaly"] is True
    assert knowledge._source_freshness(stale, "20200101")["label_age_days"] > 60


def test_review_preserves_existing_frontend_contract_and_no_prescribing():
    review = knowledge.build_drug_knowledge_review(
        current_medications=["capecitabine", "warfarin"], drug_allergies=[], metadata={})
    assert {"available", "status", "database", "normalization", "label_lookup", "interaction_screening",
            "allergy_screening", "probiotic_decision_support", "candidate_therapy_support", "safety_boundary"}.issubset(review)
    assert review["database"]["default_version"] == "v2"
    assert review["candidate_therapy_support"]["medication_candidates_generated"] is False
    assert review["candidate_therapy_support"]["patient_specific_dose_selected"] is False
    assert review["safety_boundary"]["allows_start_stop_or_dose_change"] is False
    json.dumps(review, ensure_ascii=False, allow_nan=False)


def test_harmonization_gap_is_reconciled_by_reviewed_identity_not_hidden():
    database = knowledge.load_label_database()
    record = next(record for record in database["records"] if record["drug_id"] == "osimertinib")
    assert record["openfda"]["harmonized_fields_missing"] is True
    assert record["exact_generic_lookup_failure"]
    assert "set_id" in record["openfda"]["query_url"]
    assert record["openfda"]["set_id"] == "5e81b4a7-b971-45e1-9c31-29cea8c87ce7"
    freshness = knowledge._record_source_freshness(record, database)
    assert freshness["dailymed_version_differs"] is True
    assert freshness["refresh_due"] is True
    assert freshness["label_effective_time"] == "20240925"
    assert freshness["dailymed_effective_time"] == "20260914"


def test_original_source_dates_are_not_reset_by_v2_build():
    legacy = knowledge.load_label_database("v1")
    current = knowledge.load_label_database()
    for record in legacy["records"]:
        entry = current["drug_inventory"][record["drug_id"]]
        assert entry["retrieved_at"] == legacy["generated_at"]
        assert entry["origin"] == "preserved_v1"


def test_oncology_context_and_topical_exclusion_are_preserved():
    screening = knowledge.screen_high_priority_interactions(
        knowledge.normalize_medication_inputs(["venetoclax oral", "posaconazole oral"]))
    alert = next(item for item in screening["matches"] if item["rule_id"] == "label_v2_venetoclax_posaconazole")
    assert alert["clinical_category"] == "context_dependent_review"
    assert "CLL_SLL_versus_AML" in alert["clinical_context_required"]
    screening = knowledge.screen_high_priority_interactions(
        knowledge.normalize_medication_inputs(["fluorouracil cream", "warfarin oral"]))
    assert screening["matches"] == []
    assert screening["screening_status"] == "incomplete_route_coverage"
    screening = knowledge.screen_high_priority_interactions(
        knowledge.normalize_medication_inputs(["gabapentin oral", "oxycodone oral"]))
    alert = next(item for item in screening["matches"] if item["rule_id"] == "label_v2_gabapentin_opioids")
    assert alert["clinical_category"] == "monitoring_required"
