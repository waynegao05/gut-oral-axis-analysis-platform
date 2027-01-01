"""Small, offline, traceable DailyMed index. Not an openFDA/RxNorm snapshot."""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping
from uuid import UUID


INDEX_PATH = Path(__file__).resolve().parents[1] / "data/pharmacy_knowledge/dailymed_index_v3.json"
AUDIT_PATH = INDEX_PATH.with_name("dailymed_base_audit_v3.json")
AUDIT_SHA256 = "1a48c9ae683de10cb15d8ca8aae6ce6bbdc38fe735ab13986c330c6a06b19574"
INDEX_SHA256 = "a7d8d36325b815a0267ff8b766b9aee498e102253c192e5d7ed437600cf078bb"
DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="
ROUTES = {
    "ORAL", "INTRAVENOUS", "SUBCUTANEOUS", "BUCCAL", "ORAL_RINSE", "LOZENGE",
    "ORAL_TOPICAL", "DENTAL", "TRANSDERMAL", "INTRAMUSCULAR",
}


def _decode(raw: bytes, expected: str, known: frozenset[str]) -> dict[str, Any]:
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if digest != expected:
        raise ValueError("DailyMed index integrity mismatch")
    content = json.loads(raw)
    if content["version"] != "3.0":
        raise ValueError("Unexpected DailyMed index")
    checked = date.fromisoformat(content["checked_on"])
    records, groups, rules = [], [], []
    by_id: dict[str, dict[str, Any]] = {}
    seen_urls, seen_pairs = set(), set()
    for item in content["products"]:
        drug = item["drug_id"]
        set_id = item["set_id"]
        route = item["route"]
        xml_route = {"ORAL_RINSE": "ORAL", "ORAL_TOPICAL": "ORAL", "LOZENGE": "ORAL"}.get(route, route)
        if (not re.fullmatch(r"[a-z][a-z0-9_]+", drug) or drug in by_id or drug in known
                or str(UUID(set_id)) != set_id or set_id in seen_urls
                or not item["name_zh"] or not item["product"] or not item["review_prompt"]
                or not item["generic_names"] or item["version"] <= 0
                or not re.fullmatch(r"[a-f0-9]{64}", item["xml_sha256"])
                or datetime.fromisoformat(item["retrieved_at"]).date() > checked
                or route not in ROUTES or xml_route not in item["routes"]
                or not date.fromisoformat(item["effective_time"]) <= date.fromisoformat(item["updated"]) <= checked):
            raise ValueError("Invalid or duplicate DailyMed record")
        seen_urls.add(set_id)
        by_id[drug] = item
        records.append({
            "drug_id": drug,
            "display_name": item["name_zh"],
            "aliases": [item["name_zh"], *item["aliases"]],
            "category": item["category"],
            "ingredients": item.get("ingredients", [drug]),
            "index_only": True,
            "product": item["product"],
            "routes": [item["route"]],
            "set_id": set_id,
            "label_updated": item["updated"],
            "url": DAILYMED + set_id,
            "version": item["version"], "effective_time": item["effective_time"],
            "generic_names": item["generic_names"], "xml_sha256": item["xml_sha256"],
            "retrieved_at": item["retrieved_at"],
            "review_prompt": item["review_prompt"],
        })
    for pair in content["pairs"]:
        left, right = pair["left"], pair["right"]
        key = tuple(sorted((left, right)))
        source = by_id[left]
        if (left == right or (right not in known and right not in by_id) or key in seen_pairs
                or not pair["right_routes"] or not set(pair["right_routes"]).issubset(ROUTES)
                or pair["category"] not in {"monitoring_required", "context_dependent_review",
                                            "avoid_combination", "contraindicated"}
                or right.replace("_", " ") not in pair["excerpt"].lower()
                or "药师" not in pair["action"] or not pair["section"]):
            raise ValueError("Invalid DailyMed pair scope or evidence")
        seen_pairs.add(key)
        set_id = source["set_id"]
        rules.append({
            "rule_id": f"dailymed_v3_{left}_{right}", "source_number": None,
            "screening_supported": True,
            "severity": "high_priority_label_review" if pair["priority"] else "label_" + pair["category"],
            "clinical_category": pair["category"], "alert_title_zh": pair["title"],
            "required_action": "professional_review", "action_zh": pair["action"],
            "route_constraints": {"left": [source["route"]], "right": pair["right_routes"]},
            "left_group_id": "dm3_" + left, "right_group_id": "dm3_" + right,
            "evidence": {
                "source_id": "DAILYMED_INDEX_V3", "url": DAILYMED + set_id,
                "set_id": set_id, "label_updated": source["updated"],
                "section": pair["section"], "excerpt": pair["excerpt"],
                "retrieved_at": source["retrieved_at"], "index_sha256": digest,
                "version": source["version"], "effective_time": source["effective_time"],
                "xml_sha256": source["xml_sha256"], "section_code": pair["section_code"],
            },
        })
    for drug_id in sorted({drug for pair in seen_pairs for drug in pair}):
        groups.append({"group_id": "dm3_" + drug_id, "members": [drug_id]})
    return {
        "records": records, "rules": rules, "drug_groups": groups,
        "provenance": {
            "version": content["version"], "sha256": digest, "available": True,
            "checked_on": content["checked_on"], "product_count": len(records),
            "pair_count": len(rules), "full_labels_stored": False,
        },
    }


@lru_cache(maxsize=2)
def _cached(path: Path, signature: tuple[int, int], known: frozenset[str]) -> dict[str, Any]:
    return _decode(path.read_bytes(), INDEX_SHA256, known)


def supplement(base: Mapping[str, Any]) -> dict[str, Any]:
    """Fall back visibly; never merge a newer subset into an incompatible base."""
    if base.get("schema_version") == "2.0":
        try:
            stat = INDEX_PATH.stat()
            return _cached(INDEX_PATH, (stat.st_mtime_ns, stat.st_size), frozenset(base["drug_inventory"]))
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return {"records": [], "rules": [], "drug_groups": [], "provenance": {
        "available": False, "product_count": 0, "pair_count": 0, "version": "3.0",
        "message": "扩展药品索引不可用，未收录或未识别的组合需人工核对。",
    }}


@lru_cache(maxsize=2)
def _verified_base(path: Path, signature: tuple[int, int]) -> dict[str, Any]:
    raw = path.read_bytes()
    if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != AUDIT_SHA256:
        raise ValueError("Unexpected base audit")
    return json.loads(raw)


def base_audit(database: Mapping[str, Any]) -> dict[str, Any]:
    """Never retimestamp the retained snapshot just because a version was checked."""
    if database.get("schema_version") != "2.0":
        return {}
    try:
        stat = AUDIT_PATH.stat()
        audit = _verified_base(AUDIT_PATH, (stat.st_mtime_ns, stat.st_size))
        key = "records_sha256" if "records" in database else "rules_sha256"
        if database.get(key) == audit[key]:
            return audit["verified"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}
