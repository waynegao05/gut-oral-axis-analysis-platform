from __future__ import annotations

import json

import pytest

from ai_engine.service import AIService
from research.verify_pharmacy_index_v3 import check_xml
from src import drug_knowledge as knowledge
from src import pharmacy_extension as extension
from src.pipeline import run_pipeline


def review(medications, allergies=()):
    return knowledge.build_drug_knowledge_review(
        current_medications=medications, drug_allergies=list(allergies), metadata={})


def test_index_is_versioned_without_replacing_v2():
    base = knowledge.load_label_database()
    extra = extension.supplement(base)
    assert len(base["records"]) == 128
    assert len(extra["records"]) == 80
    assert len(extra["rules"]) == 39
    assert extra["provenance"]["full_labels_stored"] is False
    assert len({r["set_id"] for r in extra["records"]}) == 80
    assert not {r["set_id"] for r in extra["records"]}.intersection(
        r["openfda"]["set_id"] for r in base["records"])
    entries = [(record["drug_id"], alias) for record in extra["records"]
               for alias in [record["drug_id"], *record["aliases"]]]
    matched = knowledge.normalize_medication_inputs([alias for _, alias in entries])
    assert [d["drug_id"] for d in matched] == [drug for drug, _ in entries]
    assert all(entry["rxcui"] is None for entry in matched)
    assert all(entry["label_routes"] for entry in matched)
    assert len(knowledge.load_ddi_database()["rules"]) == 43
    data = review(["氯己定含漱液", "华法林"])
    assert data["database"]["searchable_product_count"] == 208
    assert data["database"]["record_count"] == 128
    assert data["label_lookup"]["offline_excerpt_count"] == data["label_lookup"]["index_only_count"] == 1
    entry = data["label_lookup"]["records"][0]
    assert entry["sections"] == {} and entry["label_identity"]["spl_version"]
    assert entry["dose_and_course_reference"]["available"] is False
    assert entry["route_applicability"] == "confirmed"
    assert data["interaction_screening"]["implemented_rule_count"] == 81


@pytest.mark.parametrize("pair", json.loads(extension.INDEX_PATH.read_bytes())["pairs"],
                         ids=lambda pair: f"{pair['left']}-{pair['right']}")
def test_each_named_product_rule_is_reversible_traceable_and_route_limited(pair):
    left, right = pair["left"], pair["right"]
    label = next(r for r in extension.supplement(knowledge.load_label_database())["records"]
                 if r["drug_id"] == left)
    routes = {"ORAL_RINSE": "mouthwash", "ORAL_TOPICAL": "oral topical"}
    route = routes.get(label["routes"][0], label["routes"][0])
    for meds in ([left, right], [right, left]):
        rule, = review(meds)["interaction_screening"]["matches"]
        assert rule["clinical_category"] == pair["category"]
        assert rule["requires_route_confirmation"] is True
        assert rule["evidence_source_ids"] == ["DAILYMED_SPL_CURRENT"]
        assert rule["evidence"]["section"] and rule["evidence"]["version"] == label["version"]
        assert rule["evidence"]["url"] == label["url"]
        assert rule["evidence"]["xml_sha256"] == label["xml_sha256"]
        assert not rule["allows_automatic_medication_change"]
    confirmed = review([f"{left} {route}", f"{right} {pair['right_routes'][0]}"])["interaction_screening"]
    assert confirmed["matches"][0]["requires_route_confirmation"] is False
    excluded = review([f"{left} eye drops", right])["interaction_screening"]
    assert excluded["matches"] == []
    assert excluded["route_excluded_matches"]
    assert excluded["screened_pair_count"] == 0
    assert not excluded["interaction_screening_performed"]


def test_uncovered_pairs_are_not_counted_as_checked():
    result = review(["利福平", "华法林", "咪康唑颊黏膜片"])["interaction_screening"]
    assert result["input_pair_count"] == 3
    assert result["screened_pair_count"] == 1
    assert result["uncovered_pair_count"] == 2
    assert not result["interaction_screening_performed"]
    assert not result["negative_result_excludes_other_interactions"]


def test_retained_base_identifies_unverified_and_changed_versions():
    data = review(["卡培他滨", "华法林", "阿哌沙班"])
    status = data["database"]["freshness"]
    assert set(status["dailymed_unverified_drug_ids"]) == {"capecitabine", "itraconazole", "prednisone"}
    assert len(status["dailymed_version_mismatch_drug_ids"]) == 27
    first, _, changed = data["label_lookup"]["records"]
    assert first["source"]["dailymed_url"] is None
    assert first["source"]["dailymed_search_url"].endswith("query=capecitabine")
    assert first["source_freshness"]["dailymed_unavailable"]
    assert changed["source_freshness"]["dailymed_version_differs"]
    assert changed["source_freshness"]["retrieved_at"] != changed["source_freshness"]["dailymed_verified_at"]
    assert changed["source_freshness"]["refresh_due"]
    assert any(row["source_freshness"].get("dailymed_unavailable")
               for row in data["interaction_screening"]["matches"])


def test_family_and_nearby_names_not_matched_to_the_wrong_label():
    items = knowledge.normalize_medication_inputs(
        ["罗红霉素", "阿莫西林舒巴坦", "trimethoprim", "sulfamethoxazole",
         "氨苄西林舒巴坦", "甲泼尼松龙", "右兰索拉唑", "泼尼松龙"])
    assert [row["drug_id"] for row in items] == [
        None, None, None, None, None, "methylprednisolone", "dexlansoprazole", "prednisolone"]
    assert not review(["罗红霉素", "辛伐他汀"])["interaction_screening"]["matches"]


def test_combination_ingredient_overlap_retains_alerts_without_inventing_rxnorm():
    report = run_pipeline({
        "clinical": {"age": 49, "sex": "Male"}, "microbes": {}, "metabolites": {},
        "metadata": {"task": "pharmacy", "drug_allergies": ["阿莫西林"],
                     "current_medications": ["阿莫西林口服", "阿莫西林克拉维酸钾", "别嘌醇"]},
    })
    assessment = report["pharmacy_assessment"]
    assert not report["risk_result"]["prediction_available"]
    assert assessment["drug_knowledge"]["allergy_screening"]["match_count"] == 2
    cards = report["recommendations"]
    assert len({c["recommendation_id"] for c in cards}) == len(cards)
    assert any(c["recommendation_id"] == "possible_duplicate_ingredient_amoxicillin" for c in cards)
    assert any(c.get("interaction_match", {}).get("rule_id") ==
               "dailymed_v3_amoxicillin_clavulanate_allopurinol" for c in cards)
    assert len(review(["Augmentin"], ["Augmentin"])["allergy_screening"]["matches"]) == 1


def test_local_form_is_not_a_buccal_alert_and_urgent_labels_remain_visible():
    assert not review(["咪康唑乳膏", "华法林"])["interaction_screening"]["matches"]
    report = run_pipeline({
        "clinical": {"age": 49, "sex": "Male"}, "microbes": {}, "metabolites": {},
        "metadata": {"task": "pharmacy", "current_medications": ["芬太尼透皮贴剂", "利托那韦口服"]},
    })
    card, = [c for c in report["recommendations"] if "interaction_match" in c]
    assert card["urgency"] == "priority" and "呼吸" in card["rationale"]
    assert card["evidence_source_ids"] == ["DAILYMED_SPL_CURRENT"]
    assert not card["allows_medication_change"]


@pytest.mark.parametrize("corrupt", [True, False])
def test_broken_supplement_never_overstates_coverage(tmp_path, monkeypatch, corrupt):
    path = tmp_path / "missing.json"
    if corrupt:
        path.write_bytes(extension.INDEX_PATH.read_bytes() + b" ")
    monkeypatch.setattr(extension, "INDEX_PATH", path)
    data = review(["咪康唑颊黏膜片", "华法林"])
    assert data["status"] == "degraded_knowledge_coverage"
    assert data["database"]["searchable_product_count"] == 128
    assert data["normalization"]["unrecognized_drugs"] == ["咪康唑颊黏膜片"]
    assert "dailymed_index_v3" in AIService._pharmacy_status("v3").missing_requirements


def test_xml_audit_enforces_identity_and_checks_label_body_or_highlights():
    product = {"set_id": "a0829286-e9fc-442c-82d1-8268e1110109", "drug_id": "example"}
    xml = b"""<document xmlns="urn:hl7-org:v3"><setId root="A0829286-E9FC-442C-82D1-8268E1110109"/>
        <versionNumber value="5"/><effectiveTime value="20260401"/>
        <section><code code="example" displayName="Warnings"/><excerpt>Review Drug A</excerpt></section>
        <section><title>Check interaction</title><text>Consider Drug B</text></section></document>"""
    pairs = [{"right": k, "excerpt": "Drug " + k} for k in "ABC"]
    row = check_xml(xml, product, pairs)
    assert row["missing_anchors"] == ["C"]
    assert row["verified_anchors"]["B"]["section"] == "Check interaction"
    with pytest.raises(ValueError, match="Different SPL"):
        check_xml(xml, dict(product, set_id="wrong"), pairs)
    with pytest.raises(ValueError, match="Unexpected SPL"):
        check_xml(b"<!DOCTYPE x>" + xml, product, pairs)
