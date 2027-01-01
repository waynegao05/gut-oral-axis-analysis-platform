from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
import unicodedata
from urllib.parse import quote

from .pharmacy_extension import base_audit, supplement


ROOT = Path(__file__).resolve().parents[1]
LABEL_DATABASE_PATH = (
    ROOT / "data" / "pharmacy_knowledge" / "openfda_label_evidence_v2.json"
)
DDI_DATABASE_PATH = (
    ROOT / "data" / "pharmacy_knowledge" / "high_priority_ddi_v2.json"
)
PROBIOTIC_DATABASE_PATH = (
    ROOT / "data" / "pharmacy_knowledge" / "probiotic_guidance_v1.json"
)
LEGACY_LABEL_DATABASE_PATH = ROOT / "data" / "pharmacy_knowledge" / "openfda_label_evidence_v1.json"
LEGACY_DDI_DATABASE_PATH = ROOT / "data" / "pharmacy_knowledge" / "high_priority_ddi_v1.json"

_SECTION_LABELS_ZH = {
    "boxed_warning": "重要警告",
    "indications_and_usage": "适用于什么情况",
    "purpose": "适用于什么情况",
    "uses": "适用于什么情况",
    "dosage_and_administration": "说明书中的一般用法（不可直接照此改剂量）",
    "directions": "说明书中的一般用法（不可直接照此改剂量）",
    "dosage_forms_and_strengths": "剂型与规格",
    "contraindications": "哪些情况不能用",
    "warnings": "使用时要注意什么",
    "warnings_and_cautions": "使用时要注意什么",
    "do_not_use": "哪些情况不能用",
    "ask_doctor": "使用前需要向医生确认什么",
    "ask_doctor_or_pharmacist": "使用前需要向医生或药师确认什么",
    "stop_use": "说明书要求停用并咨询的情况",
    "drug_interactions": "和其他药一起使用要注意什么",
    "use_in_specific_populations": "特殊人群注意事项",
    "pregnancy": "妊娠期注意事项",
    "pregnancy_or_breast_feeding": "妊娠或哺乳期注意事项",
    "pediatric_use": "儿童使用注意事项",
    "geriatric_use": "老年人使用注意事项",
    "overdosage": "用药过量时的说明"
}

_BASE_LABEL_SECTIONS = (
    "boxed_warning",
    "contraindications",
    "warnings",
    "warnings_and_cautions",
    "do_not_use",
    "drug_interactions",
    "indications_and_usage",
    "uses",
    "dosage_and_administration",
    "directions",
)
_SPECIAL_POPULATION_SECTIONS = (
    "use_in_specific_populations",
    "pregnancy",
    "pregnancy_or_breast_feeding",
    "pediatric_use",
    "geriatric_use",
)
_NON_WORD = re.compile(r"[^\w\u3400-\u9fff]+", flags=re.UNICODE)
_SPACE = re.compile(r"\s+")


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Drug knowledge root must be a JSON object: {path}")
    return payload, hashlib.sha256(raw).hexdigest()


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _validate_label_database(payload: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "dataset_id",
        "generated_at",
        "sources",
        "coverage",
        "records_sha256",
        "records",
        "failures",
        "safety_contract",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"Label database is missing: {', '.join(missing)}")
    records = payload["records"]
    if not isinstance(records, list):
        raise ValueError("Label database records must be a list.")
    if _sha256(records) != str(payload["records_sha256"]):
        raise ValueError("Label database records_sha256 does not match its records.")
    if str(payload["schema_version"]) == "2.0":
        inventory = payload.get("drug_inventory", {})
        if not inventory or _sha256(inventory) != payload.get("drug_inventory_sha256"):
            raise ValueError("Label database drug_inventory_sha256 does not match.")
        if set(inventory) != {record.get("drug_id") for record in records}:
            raise ValueError("Label inventory does not match records.")

    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Label record {index} must be an object.")
        drug_id = str(record.get("drug_id", "")).strip()
        if not drug_id or drug_id in seen:
            raise ValueError(f"Label record has invalid or duplicate drug_id: {drug_id}")
        seen.add(drug_id)
        for field in ("display_name", "aliases", "rxnorm", "openfda", "label_sections"):
            if field not in record:
                raise ValueError(f"Label record {drug_id} is missing {field}.")
        expected_hash = str(record.get("record_sha256", ""))
        hash_payload = dict(record)
        hash_payload.pop("record_sha256", None)
        if not expected_hash or _sha256(hash_payload) != expected_hash:
            raise ValueError(f"Label record {drug_id} failed its hash check.")


def _validate_ddi_database(payload: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "dataset_id",
        "source",
        "screening_contract",
        "drug_groups",
        "rules",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"DDI database is missing: {', '.join(missing)}")
    groups = payload["drug_groups"]
    rules = payload["rules"]
    if not isinstance(groups, list) or not isinstance(rules, list):
        raise ValueError("DDI drug_groups and rules must be lists.")
    if str(payload["schema_version"]) == "2.0":
        for field in ("rules", "drug_groups"):
            if _sha256(payload[field]) != payload.get(field + "_sha256"):
                raise ValueError(f"DDI database {field}_sha256 does not match.")
    group_ids: set[str] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Each DDI group must be an object.")
        group_id = str(group.get("group_id", "")).strip()
        members = _string_list(group.get("members", []))
        if not group_id or group_id in group_ids or not members:
            raise ValueError(f"Invalid DDI group: {group_id}")
        group_ids.add(group_id)
    rule_ids: set[str] = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("Each DDI rule must be an object.")
        rule_id = str(rule.get("rule_id", "")).strip()
        if not rule_id or rule_id in rule_ids:
            raise ValueError(f"Invalid or duplicate DDI rule: {rule_id}")
        rule_ids.add(rule_id)
        if rule_id.startswith("label_v2_"):
            evidence = rule.get("evidence", {})
            if not all(evidence.get(key) for key in (
                "url", "set_id", "section", "excerpt", "record_sha256", "retrieved_at"
            )):
                raise ValueError(f"DDI rule {rule_id} lacks label evidence.")
            if rule.get("clinical_category") not in {
                "contraindicated", "avoid_combination", "monitoring_required",
                "context_dependent_review",
            }:
                raise ValueError(f"DDI rule {rule_id} has invalid clinical_category.")
            if not rule.get("route_constraints") or not rule.get("action_zh"):
                raise ValueError(f"DDI rule {rule_id} lacks route/action constraints.")
        if bool(rule.get("screening_supported")):
            for side in ("left_group_id", "right_group_id"):
                if str(rule.get(side, "")) not in group_ids:
                    raise ValueError(f"DDI rule {rule_id} references unknown {side}.")


def _validate_probiotic_database(payload: Mapping[str, Any]) -> None:
    required = {"schema_version", "dataset_id", "source", "safety_contract", "rules"}
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"Probiotic database is missing: {', '.join(missing)}")
    rules = payload["rules"]
    if not isinstance(rules, list):
        raise ValueError("Probiotic rules must be a list.")
    rule_ids: set[str] = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("Each probiotic rule must be an object.")
        rule_id = str(rule.get("rule_id", "")).strip()
        if not rule_id or rule_id in rule_ids:
            raise ValueError(f"Invalid or duplicate probiotic rule: {rule_id}")
        if not _string_list(rule.get("condition_codes", [])):
            raise ValueError(f"Probiotic rule {rule_id} has no condition codes.")
        rule_ids.add(rule_id)


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


@lru_cache(maxsize=8)
def _load_versioned_database(primary: Path, legacy: Path, version: str, kind: str,
                             primary_signature: Any, legacy_signature: Any) -> dict[str, Any]:
    # Signatures are cache keys: a running process recovers when an atomic v2
    # publication replaces a missing/invalid snapshot, without a restart.
    validator = _validate_label_database if kind == "label" else _validate_ddi_database
    path = primary if version == "v2" else legacy
    fallback_reason = None
    try:
        payload, file_sha256 = _read_json(path)
        validator(payload)
        if version == "v2" and payload.get("schema_version") != "2.0":
            raise ValueError("The v2 path does not contain a v2 snapshot")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if version != "v2":
            raise
        fallback_reason = f"{type(exc).__name__}: {exc}"
        path = legacy
        payload, file_sha256 = _read_json(path)
        validator(payload)
    payload["file_sha256"] = file_sha256
    payload["load_provenance"] = {
        "requested_version": version, "loaded_version": "v1" if fallback_reason else version,
        "fallback_used": fallback_reason is not None, "degraded": fallback_reason is not None,
        "fallback_reason": fallback_reason, "source_file": str(path),
        "note": "v2 暂不可用，已明确降级到原 v1；覆盖减少，未命中不能排除风险。" if fallback_reason else None,
    }
    return payload


def load_label_database(version: str = "v2") -> dict[str, Any]:
    if version not in {"v1", "v2"}:
        raise ValueError("Unknown label database version")
    return _load_versioned_database(LABEL_DATABASE_PATH, LEGACY_LABEL_DATABASE_PATH, version, "label",
                                    _file_signature(LABEL_DATABASE_PATH), _file_signature(LEGACY_LABEL_DATABASE_PATH))


def load_ddi_database(version: str = "v2") -> dict[str, Any]:
    if version not in {"v1", "v2"}:
        raise ValueError("Unknown DDI database version")
    return _load_versioned_database(DDI_DATABASE_PATH, LEGACY_DDI_DATABASE_PATH, version, "ddi",
                                    _file_signature(DDI_DATABASE_PATH), _file_signature(LEGACY_DDI_DATABASE_PATH))


load_label_database.cache_clear = _load_versioned_database.cache_clear
load_ddi_database.cache_clear = _load_versioned_database.cache_clear


def _runtime_labels() -> dict[str, Any]:
    base = load_label_database()
    extension = supplement(base)
    return {
        **base,
        "records": [*base["records"], *extension["records"]],
        "base_audit": base_audit(base),
        "dailymed_index": extension["provenance"],
    }


def _runtime_rules(labels: Mapping[str, Any] | None = None) -> dict[str, Any]:
    base = load_ddi_database()
    if base.get("schema_version") != "2.0":
        return base
    extension = supplement(labels or load_label_database())
    return {
        **base,
        "rules": [*base["rules"], *extension["rules"]],
        "drug_groups": [*base["drug_groups"], *extension["drug_groups"]],
        "base_audit": base_audit(base),
        "dailymed_index": extension["provenance"],
    }


@lru_cache(maxsize=1)
def load_probiotic_database() -> dict[str, Any]:
    payload, file_sha256 = _read_json(PROBIOTIC_DATABASE_PATH)
    _validate_probiotic_database(payload)
    payload["file_sha256"] = file_sha256
    return payload


def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.replace("_", " ").replace("’", "'")
    text = _NON_WORD.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def _contains_alias(normalized_input: str, normalized_alias: str) -> bool:
    if not normalized_input or not normalized_alias:
        return False
    if re.search(r"[\u3400-\u9fff]", normalized_alias):
        return normalized_alias in normalized_input
    return f" {normalized_alias} " in f" {normalized_input} "


def _reported_routes(value: str) -> list[str]:
    special = {
        "BUCCAL": r"\bbuccal\b|颊黏膜|颊粘膜|颊片",
        "LOZENGE": r"\b(?:troche|lozenge)\b|含片",
        "ORAL_RINSE": r"\b(?:oral rinse|mouthwash)\b|含漱|漱口",
        "ORAL_TOPICAL": r"\b(?:oral topical|topical oral)\b|口腔凝胶|口腔外用|口腔黏稠液",
        "DENTAL": r"\bdental\b|牙用|口腔糊剂",
    }
    found = []
    for route, pattern in special.items():
        value, n = re.subn(pattern, " ", value, flags=re.I)
        if n:
            found.append(route)
    patterns = {
        "ORAL": r"\b(?:oral|po|by mouth)\b|口服",
        "INTRAVENOUS": r"\b(?:intravenous|iv)\b|静脉",
        "SUBCUTANEOUS": r"\b(?:subcutaneous|sc)\b|皮下",
        "INTRAMUSCULAR": r"\b(?:intramuscular|im)\b|肌内|肌肉注射",
        "TOPICAL": r"\b(?:topical|cream|ointment|cutaneous)\b|外用|乳膏|软膏",
        "OPHTHALMIC": r"\b(?:ophthalmic|eye drops)\b|滴眼|眼用",
        "OTIC": r"\b(?:otic|ear drops)\b|滴耳",
        "RESPIRATORY (INHALATION)": r"\b(?:inhaled|inhalation|inhaler)\b|吸入|雾化",
        "RECTAL": r"\brectal\b|直肠|灌肠",
        "SUBLINGUAL": r"\bsublingual\b|舌下",
        "TRANSDERMAL": r"\btransdermal\b|透皮",
        "NASAL": r"\b(?:nasal|intranasal)\b|鼻用|鼻喷",
    }
    return found + [route for route, pattern in patterns.items() if re.search(pattern, value, re.I)]


def _record_index(label_database: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(record["drug_id"]): dict(record)
        for record in label_database["records"]
        if isinstance(record, dict)
    }


def _alias_index(label_database: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    aliases: list[tuple[str, str, str]] = []
    for record in label_database["records"]:
        drug_id = str(record["drug_id"])
        for raw_alias in [drug_id, *_string_list(record.get("aliases", []))]:
            normalized = _normalize_text(raw_alias)
            if drug_id == "trimethoprim_sulfamethoxazole" and normalized in {"trimethoprim", "sulfamethoxazole"}:
                continue  # A single ingredient cannot identify this fixed combination.
            if len(normalized) >= 2:
                aliases.append((normalized, drug_id, str(raw_alias)))
    aliases.sort(key=lambda item: (-len(item[0]), item[1], item[0]))
    return aliases


def normalize_medication_inputs(
    medication_inputs: Sequence[str],
    label_database: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    database = label_database or _runtime_labels()
    records = _record_index(database)
    aliases = _alias_index(database)
    # Look-alike drug names can contain an entire shorter Chinese generic name.
    # Leave unreviewed products unresolved, including on fallback to the old index.
    protected = {
        "罗红霉素": None, "依托红霉素": None, "琥乙红霉素": None,
        "甲泼尼松龙": "methylprednisolone", "甲泼尼龙": "methylprednisolone",
        "阿莫西林舒巴坦": None, "氨苄西林舒巴坦": None,
        "阿莫西林克拉维酸": "amoxicillin_clavulanate",
        "右兰索拉唑": "dexlansoprazole", "泼尼松龙": "prednisolone",
        "聚乙二醇非格司亭": "pegfilgrastim", "左氧氟沙星": "levofloxacin",
    }
    aliases.extend((name, drug, name) for name, drug in protected.items() if drug and drug in records)
    aliases.sort(key=lambda item: -len(item[0]))
    normalized_results: list[dict[str, Any]] = []
    for raw_input in medication_inputs:
        raw_text = str(raw_input).strip()
        normalized_input = _normalize_text(raw_text)
        unreviewed = any(name in normalized_input and drug not in records for name, drug in protected.items())
        matches = [] if unreviewed else [
            (alias, drug_id, source_alias)
            for alias, drug_id, source_alias in aliases
            if _contains_alias(normalized_input, alias)
        ]
        if not matches:
            normalized_results.append(
                {
                    "input": raw_text,
                    "normalized_input": normalized_input,
                    "status": "unmatched",
                    "drug_id": None,
                    "display_name": None,
                    "rxcui": None,
                    "matched_alias": None,
                }
            )
            continue

        best_length = len(matches[0][0])
        best = [item for item in matches if len(item[0]) == best_length]
        # Do not silently discard a second ingredient written on the same line.
        # Short aliases contained in a recognized fixed combination are allowed.
        drug_ids = sorted({item[1] for item in best} | {
            drug for alias, drug, _ in matches
            if not any(_contains_alias(candidate[0], alias) for candidate in best)
        })
        if len(drug_ids) > 1:
            normalized_results.append(
                {
                    "input": raw_text,
                    "normalized_input": normalized_input,
                    "status": "ambiguous",
                    "candidate_drug_ids": drug_ids,
                    "drug_id": None,
                    "display_name": None,
                    "rxcui": None,
                    "matched_alias": None,
                }
            )
            continue

        alias, drug_id, source_alias = best[0]
        record = records[drug_id]
        rxnorm = record.get("rxnorm", {})
        rxnorm = rxnorm if isinstance(rxnorm, dict) else {}
        normalized_results.append(
            {
                "input": raw_text,
                "normalized_input": normalized_input,
                "status": "matched",
                "drug_id": drug_id,
                "display_name": str(record["display_name"]),
                "rxcui": str(rxnorm.get("rxcui", "")) or None,
                "matched_alias": source_alias,
                "matched_alias_normalized": alias,
                "reported_routes": _reported_routes(raw_text),
                "label_routes": _string_list(record.get("routes", record.get("openfda", {}).get("routes", []))),
                "ingredient_ids": _string_list(record.get("ingredients", [drug_id])),
                "identity_source_id": "DAILYMED_SPL_CURRENT" if record.get("index_only") else "RXNORM_API_CURRENT",
                "category": database.get("drug_inventory", {}).get(drug_id, {}).get("category", record.get("category")),
                "source_freshness": _record_source_freshness(record, database),
            }
        )
    return normalized_results


def _normalize_name_list(
    inputs: Sequence[str] | None,
    database: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if database is None:
        items = [{"input": name, "status": "unavailable", "drug_id": None} for name in inputs or ()]
    else:
        items = normalize_medication_inputs(inputs, database) if inputs else []

    statuses = {item["status"] for item in items}
    matched = sum(item["status"] == "matched" for item in items)
    if not items:
        status = "missing" if inputs is None else "explicit_none"
    elif len(statuses) == 1:
        status = next(iter(statuses))
    else:
        status = "partial" if matched else "unresolved"
    return items, {
        "status": status,
        "input_count": len(items),
        "matched_count": matched,
        "coverage": round(matched / len(items), 4) if items and database is not None else None,
        "unmatched_inputs": [item["input"] for item in items if item["status"] == "unmatched"],
        "ambiguous_inputs": [item["input"] for item in items if item["status"] == "ambiguous"],
    }


def _excerpt(values: Any, max_characters: int = 1200) -> dict[str, Any] | None:
    text = "\n".join(_string_list(values)).strip()
    if not text:
        return None
    truncated = len(text) > max_characters
    excerpt = text[:max_characters]
    if truncated:
        boundary = excerpt.rfind(" ")
        if boundary >= max_characters // 2:
            excerpt = excerpt[:boundary]
        excerpt = excerpt.rstrip() + " ..."
    return {
        "excerpt": excerpt,
        "truncated": truncated,
        "full_character_count": len(text),
    }


def _label_evidence_for_record(
    normalized_medication: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    special_population_review: bool,
) -> dict[str, Any]:
    if record.get("index_only"):
        return {
            "input": normalized_medication["input"], "drug_id": record["drug_id"],
            "display_name": record["display_name"], "category": record["category"],
            "review_prompt": record["review_prompt"], "rxcui": None, "index_only": True,
            "source_freshness": normalized_medication.get("source_freshness"),
            "route_applicability": _route_applicability(normalized_medication, record["routes"]),
            "route_review_note": "此索引只指向所列产品，请按药盒核对成分、剂型和给药途径。",
            "label_identity": {
                "product": record["product"], "routes": record["routes"],
                "spl_set_id": record["set_id"], "label_updated": record["label_updated"],
                "spl_version": record["version"], "effective_time": record["effective_time"],
                "generic_names": record["generic_names"],
            },
            "source": {"source_id": "DAILYMED_INDEX_V3", "dailymed_url": record["url"],
                       "xml_sha256": record["xml_sha256"]},
            "sections": {},
            "dose_and_course_reference": {
                "available": False, "source_section": None,
                "patient_specific_dose_selected": False, "treatment_duration_selected": False,
                "interpretation": "仅收录产品索引，不含离线用法或疗程说明。",
            },
            "product_specific_label": True, "allows_medication_change": False,
        }
    openfda = record.get("openfda", {})
    openfda = openfda if isinstance(openfda, dict) else {}
    label_sections = record.get("label_sections", {})
    label_sections = label_sections if isinstance(label_sections, dict) else {}
    requested_sections = list(_BASE_LABEL_SECTIONS)
    if special_population_review:
        requested_sections.extend(_SPECIAL_POPULATION_SECTIONS)
    sections: dict[str, Any] = {}
    for section_name in requested_sections:
        section = _excerpt(label_sections.get(section_name, []))
        if section is not None:
            section["label_zh"] = _SECTION_LABELS_ZH.get(section_name, section_name)
            sections[section_name] = section

    dosing_section_name = next(
        (
            name
            for name in ("dosage_and_administration", "directions")
            if name in sections
        ),
        None,
    )
    missing = (normalized_medication.get("source_freshness") or {}).get("dailymed_unavailable")
    return {
        "input": normalized_medication["input"],
        "drug_id": record["drug_id"],
        "display_name": record["display_name"],
        "review_prompt": "先核对实际药名、剂型、规格和每天用法是否与这份说明书一致。",
        "rxcui": normalized_medication.get("rxcui"),
        "category": normalized_medication.get("category"),
        "source_freshness": normalized_medication.get("source_freshness"),
        "route_applicability": _route_applicability(
            normalized_medication, _string_list(openfda.get("routes", []))
        ),
        "route_review_note": "请核对实际给药途径；未填写途径不代表这份产品说明书适用于当前用药。",
        "label_identity": {
            "generic_names": _string_list(openfda.get("generic_names", [])),
            "brand_names": _string_list(openfda.get("brand_names", [])),
            "manufacturer_names": _string_list(openfda.get("manufacturer_names", [])),
            "product_types": _string_list(openfda.get("product_types", [])),
            "routes": _string_list(openfda.get("routes", [])),
            "spl_set_id": openfda.get("set_id"),
            "spl_version": openfda.get("version"),
            "effective_time": openfda.get("effective_time"),
        },
        "source": {
            "source_id": "OPENFDA_LABEL_CURRENT",
            "openfda_query_url": openfda.get("query_url"),
            "dailymed_url": None if missing else openfda.get("dailymed_url"),
            "dailymed_search_url": (
                "https://dailymed.nlm.nih.gov/dailymed/search.cfm?query="
                + quote(str(record["drug_id"]).replace("_", " ")) if missing else None
            ),
            "record_sha256": record.get("record_sha256"),
        },
        "sections": sections,
        "dose_and_course_reference": {
            "available": dosing_section_name is not None,
            "source_section": dosing_section_name,
            "patient_specific_dose_selected": False,
            "treatment_duration_selected": False,
            "interpretation": (
                "这里只展示产品说明书中的一般信息，并未替当前患者选择剂量、疗程或用药方案。"
            ),
        },
        "product_specific_label": True,
        "allows_medication_change": False,
    }


def _ddi_group_index(ddi_database: Mapping[str, Any]) -> dict[str, set[str]]:
    return {
        str(group["group_id"]): {
            _normalize_text(member) for member in _string_list(group.get("members", []))
        }
        for group in ddi_database["drug_groups"]
        if isinstance(group, dict)
    }


def _ddi_member_ids(
    medication: Mapping[str, Any],
    all_members: set[str],
) -> set[str]:
    member_ids: set[str] = set()
    if medication.get("status") == "ambiguous":
        return member_ids
    drug_id = medication.get("drug_id")
    if drug_id:
        for ingredient in [drug_id, *medication.get("ingredient_ids", [])]:
            normalized_id = _normalize_text(ingredient)
            if normalized_id in all_members:
                member_ids.add(normalized_id)
    normalized_input = str(medication.get("normalized_input", ""))
    for member in all_members:
        if _contains_alias(normalized_input, member):
            member_ids.add(member)
    return member_ids


def _route_applicability(medication: Mapping[str, Any], allowed: Sequence[str]) -> str:
    reported = medication.get("reported_routes") or _reported_routes(str(medication.get("input", "")))
    if not reported:
        return "requires_route_confirmation"
    if allowed and not set(reported).issubset(set(allowed)):
        return "outside_reviewed_routes"
    return "confirmed" if allowed else "requires_route_confirmation"


def screen_high_priority_interactions(
    normalized_medications: Sequence[Mapping[str, Any]],
    ddi_database: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    database = ddi_database or _runtime_rules()
    groups = _ddi_group_index(database)
    all_members = set().union(*groups.values()) if groups else set()
    medication_members = [
        _ddi_member_ids(medication, all_members)
        for medication in normalized_medications
    ]
    matches: list[dict[str, Any]] = []
    route_excluded: list[dict[str, Any]] = []
    pairs_evaluated: set[tuple[int, int]] = set()
    seen_matches: set[tuple[str, int, int]] = set()
    # A named product rule takes precedence over a historical group alert
    # for that same pair, including when its product route does not apply.
    product_pairs: set[tuple[int, int]] = set()
    for rule in sorted(database["rules"], key=lambda entry: not entry.get("evidence")):
        if not bool(rule.get("screening_supported")):
            continue
        left_members = groups[str(rule["left_group_id"])]
        right_members = groups[str(rule["right_group_id"])]
        for left_index, left_resolved in enumerate(medication_members):
            if not left_resolved.intersection(left_members):
                continue
            for right_index, right_resolved in enumerate(medication_members):
                if left_index == right_index or not right_resolved.intersection(right_members):
                    continue
                left_medication = normalized_medications[left_index]
                right_medication = normalized_medications[right_index]
                if left_medication.get("drug_id") and left_medication.get("drug_id") == right_medication.get("drug_id"):
                    continue
                pair = tuple(sorted((left_index, right_index)))
                if (rule.get("evidence") or {}).get("source_id") == "DAILYMED_INDEX_V3":
                    product_pairs.add(pair)
                elif not rule.get("evidence") and pair in product_pairs:
                    continue
                key = (str(rule["rule_id"]), pair[0], pair[1])
                if key in seen_matches:
                    continue
                seen_matches.add(key)
                constraints = rule.get("route_constraints", {})
                # Historical rules have no product-specific route mapping. Keep
                # them as a historical review signal, never apply to local routes.
                systemic_routes = ["ORAL", "INTRAVENOUS", "INTRAMUSCULAR", "SUBCUTANEOUS", "SUBLINGUAL", "TRANSDERMAL", "TRANSLINGUAL"]
                left_route = _route_applicability(left_medication, constraints.get("left", systemic_routes))
                right_route = _route_applicability(right_medication, constraints.get("right", systemic_routes))
                if "outside_reviewed_routes" in {left_route, right_route}:
                    route_excluded.append({"rule_id": rule["rule_id"],
                                           "left_input": left_medication["input"],
                                           "right_input": right_medication["input"],
                                           "reason": "outside_reviewed_routes"})
                    continue
                pairs_evaluated.add(pair)
                evidence = rule.get("evidence")
                matches.append(
                    {
                        "rule_id": rule["rule_id"],
                        "source_number": rule["source_number"],
                        "alert_title": rule["alert_title_zh"],
                        "severity": rule.get("severity", "critical_consensus_subset"),
                        "clinical_category": rule.get("clinical_category", "historical_consensus_review"),
                        "mechanism_category": rule.get("mechanism_category"),
                        "left_input": normalized_medications[left_index]["input"],
                        "right_input": normalized_medications[right_index]["input"],
                        "left_members": sorted(left_resolved.intersection(left_members)),
                        "right_members": sorted(right_resolved.intersection(right_members)),
                        "required_action": rule.get("required_action", "urgent_clinician_or_pharmacist_review"),
                        "action_zh": rule.get("action_zh", "请医生或药师结合当前说明书复核这一历史高风险组合，不要自行停药、换药或改剂量。"),
                        "clinical_context_required": rule.get("clinical_context_required", []),
                        "route_applicability": {"left": left_route, "right": right_route},
                        "requires_route_confirmation": "requires_route_confirmation" in {left_route, right_route},
                        "evidence": dict(evidence) if evidence else None,
                        "source_freshness": _reviewed_source(
                            evidence, database,
                        ) if evidence else {"status": "historical_consensus", "refresh_due": True,
                                            "published_date": database.get("published_date")},
                        "allows_automatic_medication_change": False,
                        "evidence_source_ids": (
                            ["DAILYMED_SPL_CURRENT"] if (evidence or {}).get("source_id") == "DAILYMED_INDEX_V3"
                            else ["OPENFDA_LABEL_CURRENT", "DAILYMED_SPL_CURRENT"]
                            if evidence else [str(database["source"]["source_id"])]
                        ),
                    }
                )

    supported_rules = [
        rule for rule in database["rules"] if bool(rule.get("screening_supported"))
    ]
    unsupported_rules = [
        str(rule["rule_id"])
        for rule in database["rules"]
        if not bool(rule.get("screening_supported"))
    ]
    input_count = len(normalized_medications)
    matched_input_count = sum(
        medication.get("status") == "matched" for medication in normalized_medications
    )
    resolved_for_subset_count = sum(
        bool(member_ids) for member_ids in medication_members
    )
    name_resolved_count = sum(
        medication.get("status") == "matched" or bool(member_ids)
        for medication, member_ids in zip(normalized_medications, medication_members)
    )
    missing_route = any(match["requires_route_confirmation"] for match in matches)
    pair_count = sum(
        not a.get("drug_id") or a["drug_id"] != b.get("drug_id")
        for a, b in combinations(normalized_medications, 2)
    )
    performed = pair_count > 0 and len(pairs_evaluated) == pair_count and not route_excluded
    if input_count < 2:
        screening_status = "insufficient_medication_count"
    elif not pair_count:
        screening_status = "no_distinct_medication_pair"
    elif name_resolved_count < input_count:
        screening_status = "incomplete_unresolved_medication_names"
    elif route_excluded:
        screening_status = "incomplete_route_coverage"
    elif resolved_for_subset_count < input_count:
        screening_status = "incomplete_drug_coverage"
    elif len(pairs_evaluated) < pair_count:
        screening_status = "incomplete_pair_coverage"
    elif missing_route:
        screening_status = "completed_for_subset_requires_route_confirmation"
    elif performed:
        screening_status = "completed_for_minimum_subset"
    else:
        screening_status = "incomplete_unresolved_medication_names"
    return {
        "interaction_screening_performed": performed,
        "screening_status": screening_status,
        "screening_scope": ("dailymed_v3_and_label_backed_v2_and_historical_onc_subset"
                            if database.get("dailymed_index", {}).get("available")
                            else "label_backed_v2_and_historical_onc_subset"
                            if database.get("schema_version") == "2.0" else "onc_2012_minimum_high_priority_subset"),
        "comprehensive_interaction_screening_performed": False,
        "negative_result_excludes_other_interactions": False,
        "input_medication_count": input_count,
        "resolved_for_subset_count": resolved_for_subset_count,
        "input_pair_count": pair_count,
        "screened_pair_count": len(pairs_evaluated),
        "uncovered_pair_count": pair_count - len(pairs_evaluated),
        "dailymed_index": database.get("dailymed_index"),
        "pairs_with_applicable_rule_count": len(pairs_evaluated),
        "covered_drugs": [medication["input"] for medication, members in zip(normalized_medications, medication_members) if members],
        "unrecognized_drugs": [medication["input"] for medication in normalized_medications if medication.get("status") != "matched"],
        "drugs_without_ddi_rules": [medication["input"] for medication, members in zip(normalized_medications, medication_members) if not members],
        "route_excluded_matches": route_excluded,
        "requires_route_confirmation": missing_route,
        "normalization_coverage": (
            round(matched_input_count / input_count, 4) if input_count else None
        ),
        "source_rule_count": len(database["rules"]),
        "implemented_rule_count": len(supported_rules),
        "unsupported_rule_ids": unsupported_rules,
        "match_count": len(matches),
        "matches": matches,
        "source": dict(database["source"]),
        "additional_source": database.get("additional_source"),
        "dataset_id": database.get("dataset_id"),
        "load_provenance": database.get("load_provenance"),
        "rule_build_failures": database.get("rule_failures", []),
        "note": (
            "这里只核对了系统收录的有限规则。药名已识别不等于相互作用已完整覆盖；"
            "没有命中不代表安全。请医生或药师结合完整用药清单、给药途径、治疗阶段和当前说明书复核。"
        ),
    }


def _screen_exact_ingredient_allergies(
    normalized_medications: Sequence[Mapping[str, Any]],
    normalized_allergies: Sequence[Mapping[str, Any]],
    *,
    history_provided: bool,
    database_available: bool,
) -> dict[str, Any]:
    def matched(entries: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [item for item in entries if item.get("status") == "matched" and item.get("drug_id")]

    current = matched(normalized_medications)
    allergies = matched(normalized_allergies)
    matches = []
    seen: set[tuple[str, str]] = set()
    for item in current:
        for allergy in allergies:
            pair = (item["drug_id"], allergy["drug_id"])
            overlap = set(item.get("ingredient_ids", [pair[0]])).intersection(
                allergy.get("ingredient_ids", [pair[1]]))
            if not overlap or pair in seen:
                continue
            seen.add(pair)
            matches.append({
                "drug_id": pair[0] if pair[0] == pair[1] else min(overlap),
                "medication_input": item["input"], "allergy_input": allergy["input"],
                "ingredient_ids": sorted(overlap),
                "source_ids": sorted({row.get("identity_source_id", "RXNORM_API_CURRENT")
                                      for row in (item, allergy)}),
                "severity": "urgent_review", "allows_automatic_medication_change": False,
            })
    unresolved_medications = [
        item["input"] for item in normalized_medications if item.get("status") != "matched"
    ]
    unresolved_allergies = [
        item["input"] for item in normalized_allergies if item.get("status") != "matched"
    ]
    # A partial comparison can yield real matches without completing the screen.
    compared = bool(current and allergies)
    if not database_available:
        status = "knowledge_database_unavailable"
    elif not history_provided:
        status = "missing_history"
    elif unresolved_medications or unresolved_allergies:
        status = "partial" if compared else "unresolved"
    elif not compared:
        status = "not_applicable"
    else:
        status = "completed"
    return {
        "screening_status": status,
        "exact_ingredient_screening_performed": status == "completed",
        "class_cross_reactivity_screening_performed": False,
        "match_count": len(matches),
        "matches": matches,
        "unmatched_medication_inputs": unresolved_medications,
        "unmatched_allergy_inputs": unresolved_allergies,
        "negative_result_excludes_allergy_or_cross_reactivity": False,
    }


def build_probiotic_decision_support(
    metadata: Mapping[str, Any],
    probiotic_database: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    database = probiotic_database or load_probiotic_database()
    condition = _normalize_text(metadata.get("suspected_condition", ""))
    condition_code = condition.replace(" ", "_")
    recent_antibiotics = bool(metadata.get("recent_antibiotics") == 1 or metadata.get("recent_antibiotics") is True)
    matched_rule: Mapping[str, Any] | None = None
    for rule in database["rules"]:
        codes = {
            _normalize_text(code).replace(" ", "_")
            for code in _string_list(rule.get("condition_codes", []))
        }
        if condition_code in codes:
            matched_rule = rule
            break

    base = {
        "condition_code": condition_code or None,
        "microbiome_marker_alone_is_an_indication": False,
        "patient_specific_dose_selected": False,
        "treatment_duration_selected": False,
        "allows_automatic_start_or_stop": False,
        "evidence_source_ids": [str(database["source"]["source_id"])],
        "source": dict(database["source"]),
    }
    if matched_rule is None:
        return {
            **base,
            "status": "not_generated_no_supported_indication",
            "stance": "no_rule_for_submitted_context",
            "candidate_count": 0,
            "candidates": [],
            "note": "风险模型或菌群高低本身不能证明需要使用益生菌。",
        }
    if bool(matched_rule.get("requires_recent_antibiotics")) and not recent_antibiotics:
        return {
            **base,
            "status": "withheld_required_context_missing",
            "stance": matched_rule["stance"],
            "rule_id": matched_rule["rule_id"],
            "candidate_count": 0,
            "candidates": [],
            "note": "该指南情境需要先确认患者正在同时接受抗生素治疗。",
        }

    candidates = []
    for candidate in matched_rule.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        candidates.append(
            {
                "candidate_id": candidate["candidate_id"],
                "strains": _string_list(candidate.get("strains", [])),
                "candidate_type": "guideline_option_for_clinician_review",
                "dose_selected": False,
                "duration_selected": False,
                "product_interchangeable": False,
                "requires_clinician_review": True,
                "allows_automatic_start_or_stop": False,
            }
        )
    return {
        **base,
        "status": "guideline_options_available" if candidates else "no_routine_candidate",
        "stance": matched_rule["stance"],
        "rule_id": matched_rule["rule_id"],
        "evidence_scope": matched_rule["evidence_scope_zh"],
        "candidate_count": len(candidates),
        "candidates": candidates,
        "required_safety_review": [
            "先独立确认临床诊断和使用目的，不能只看菌群模型。",
            "核对免疫状态、严重疾病、侵入性器械、年龄、妊娠情况和产品质量。",
            "核对完整菌株或菌株组合；不同产品不能默认互换。",
            "由临床人员根据当前适用指南和具体产品证据选择剂量与疗程。",
        ],
    }


def _source_freshness(retrieved_at: Any, effective_time: Any = None) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    age_days = None
    expires_at = None
    future = False
    try:
        retrieved = datetime.fromisoformat(str(retrieved_at).replace("Z", "+00:00"))
        if retrieved.tzinfo is None:
            retrieved = retrieved.replace(tzinfo=timezone.utc)
        future = retrieved > now + timedelta(days=1)
        age_days = (now - retrieved).days
        expires_at = (retrieved + timedelta(days=35)).isoformat()
    except (ValueError, TypeError):
        pass
    label_age = None
    try:
        effective = datetime.strptime(str(effective_time), "%Y%m%d").replace(tzinfo=timezone.utc)
        label_age = (now - effective).days
    except (ValueError, TypeError):
        pass
    expired = age_days is None or age_days >= 35 or future
    return {
        "retrieved_at": retrieved_at,
        "age_days": age_days,
        "source_age_days": age_days,
        "label_effective_time": effective_time,
        "label_age_days": label_age,
        "label_date_in_future": label_age is not None and label_age < -1,
        "clock_anomaly": future,
        "expires_at": expires_at,
        "expired": expired,
        "refresh_due": expired,
        "status": "date_unknown" if age_days is None else "clock_anomaly" if future else "refresh_due" if expired else "within_refresh_window",
        "recommended_refresh_interval_days": 35,
        "expiry_policy": "local retrieval-review interval, not drug shelf life or proof of clinical validity",
    }


def _reviewed_source(source: Mapping[str, Any], database: Mapping[str, Any]) -> dict[str, Any]:
    freshness = _source_freshness(source.get("retrieved_at"), source.get("effective_time"))
    audit = database.get("base_audit", {}).get(source.get("set_id"))
    if audit and audit.get("http_status") == 404:
        freshness.update(dailymed_verified_at=audit["retrieved_at"], dailymed_version_differs=None,
                         refresh_due=True, dailymed_unavailable=True, status="dailymed_unverified")
        return freshness
    if audit:
        same = (str(source.get("spl_version") or source.get("version")) == str(audit["version"])
                and source.get("effective_time") == audit["effective_time"])
        freshness.update(dailymed_version_differs=not same, dailymed_verified_at=audit["retrieved_at"],
                         dailymed_effective_time=audit["effective_time"], dailymed_version=audit["version"],
                         dailymed_xml_sha256=audit["xml_sha256"])
        if not same:
            freshness.update(refresh_due=True, status="dailymed_version_differs_review_current_label")
    return freshness


def _record_source_freshness(record: Mapping[str, Any], database: Mapping[str, Any]) -> dict[str, Any]:
    inventory = database.get("drug_inventory", {}).get(record["drug_id"], {})
    freshness = _reviewed_source({
        **record.get("openfda", {}),
        "retrieved_at": inventory.get("retrieved_at", record.get("retrieved_at", database.get("generated_at"))),
        "effective_time": record.get("effective_time", record.get("openfda", {}).get("effective_time")),
    }, database)
    if "dailymed_verified_at" in freshness:
        return freshness
    verification = inventory.get("dailymed_verification") or {}
    mismatch = verification.get("matches_openfda_version") is False
    freshness["dailymed_version_differs"] = mismatch
    freshness["dailymed_verified_at"] = verification.get("retrieved_at")
    freshness["dailymed_effective_time"] = verification.get("effective_time")
    if record.get("index_only"):
        freshness["dailymed_verified_at"] = record["retrieved_at"]
        freshness["dailymed_label_updated"] = record["label_updated"]
    if mismatch:
        freshness["refresh_due"] = True
        freshness["status"] = "dailymed_version_differs_review_current_label"
    return freshness


def _database_freshness(label_database: Mapping[str, Any]) -> dict[str, Any]:
    generated = label_database.get("generated_at")
    entries = {
        record["drug_id"]: _record_source_freshness(record, label_database)
        for record in label_database.get("records", [])
    }
    stale = [drug for drug, entry in entries.items() if entry["refresh_due"]]
    freshness = _source_freshness(generated)
    ages = [entry["age_days"] for entry in entries.values() if entry["age_days"] is not None]
    return {**freshness, "generated_at": generated,
            "refresh_due": freshness["refresh_due"] or bool(stale),
            "status": "source_refresh_due" if stale else freshness["status"],
            "source_refresh_due_count": len(stale), "source_refresh_due_drug_ids": stale,
            "dailymed_version_mismatch_drug_ids": [drug for drug, entry in entries.items() if entry["dailymed_version_differs"]],
            "dailymed_unverified_drug_ids": [drug for drug, entry in entries.items() if entry.get("dailymed_unavailable")],
            "oldest_source_age_days": max(ages) if ages else None,
            "snapshot_regeneration_does_not_refresh_sources": True}


def build_drug_knowledge_review(
    *,
    current_medications: Sequence[str] | None,
    drug_allergies: Sequence[str] | None,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        label_database = _runtime_labels()
        label_error = None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        label_database = None
        label_error = str(exc)

    normalized_medications, medication_names = _normalize_name_list(current_medications, label_database)
    normalized_allergies, allergy_names = _normalize_name_list(drug_allergies, label_database)
    allergy_screening = _screen_exact_ingredient_allergies(
        normalized_medications,
        normalized_allergies,
        history_provided=current_medications is not None and drug_allergies is not None,
        database_available=label_database is not None,
    )
    normalization = {
        "input_count": medication_names["input_count"],
        "matched_count": medication_names["matched_count"],
        "coverage": medication_names["coverage"],
        "medications": normalized_medications,
        "allergies": normalized_allergies,
        "medication_names": medication_names,
        "allergy_names": allergy_names,
        "covered_drugs": [item["input"] for item in normalized_medications if item["status"] == "matched"],
        "unrecognized_drugs": allergy_screening["unmatched_medication_inputs"],
        "unrecognized_allergies": allergy_screening["unmatched_allergy_inputs"],
    }
    if label_database is None:
        return {
            "available": False,
            "status": "knowledge_database_unavailable",
            "error": label_error,
            "normalization": normalization,
            "label_lookup": {"performed": False, "records": [], "record_count": 0,
                             "offline_excerpt_count": 0, "index_only_count": 0,
                             "unmatched_inputs": normalization["unrecognized_drugs"],
                             "negative_result_excludes_warning_or_contraindication": False},
            "interaction_screening": {
                "interaction_screening_performed": False,
                "comprehensive_interaction_screening_performed": False,
                "negative_result_excludes_other_interactions": False,
                "screening_status": "knowledge_database_unavailable",
                "match_count": 0, "matches": [],
                "unrecognized_drugs": normalization["unrecognized_drugs"],
                "note": "v2 药品资料无法读取，不能把缺失数据解释为没有相互作用；请医生或药师人工复核。",
            },
            "allergy_screening": allergy_screening,
            "candidate_therapy_support": {
                "medication_candidates_generated": False,
                "patient_specific_dose_selected": False,
                "treatment_duration_selected": False,
            },
            "safety_boundary": {"not_a_prescription": True, "no_match_means_safe": False,
                                "allows_start_stop_or_dose_change": False},
        }

    records = _record_index(label_database)
    special_population_review = any(
        metadata.get(field) == 1 or metadata.get(field) is True
        for field in ("renal_impairment", "hepatic_impairment", "pregnancy")
    )
    label_evidence = [
        _label_evidence_for_record(
            item,
            records[str(item["drug_id"])],
            special_population_review=special_population_review,
        )
        for item in normalized_medications
        if item.get("status") == "matched" and item.get("drug_id") in records
    ]

    try:
        ddi_database = _runtime_rules(label_database)
        interaction_screening = screen_high_priority_interactions(
            normalized_medications, ddi_database
        )
        ddi_sha256 = ddi_database["file_sha256"]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        interaction_screening = {
            "interaction_screening_performed": False,
            "comprehensive_interaction_screening_performed": False,
            "status": "ddi_database_unavailable",
            "screening_status": "ddi_database_unavailable",
            "negative_result_excludes_other_interactions": False,
            "note": "相互作用规则无法读取，不能给出阴性结论；请医生或药师人工复核。",
            "error": str(exc),
            "matches": [],
            "match_count": 0,
        }
        ddi_sha256 = None

    try:
        probiotic_database = load_probiotic_database()
        probiotic_support = build_probiotic_decision_support(
            metadata, probiotic_database
        )
        probiotic_sha256 = probiotic_database["file_sha256"]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        probiotic_support = {
            "status": "probiotic_database_unavailable",
            "error": str(exc),
            "candidate_count": 0,
            "candidates": [],
            "patient_specific_dose_selected": False,
            "treatment_duration_selected": False,
            "allows_automatic_start_or_stop": False,
        }
        probiotic_sha256 = None

    label_provenance = label_database.get("load_provenance", {})
    ddi_provenance = interaction_screening.get("load_provenance") or {}
    index = label_database["dailymed_index"]
    index_count = sum(bool(item.get("index_only")) for item in label_evidence)
    degraded = bool(label_provenance.get("degraded") or ddi_provenance.get("degraded") or ddi_sha256 is None
                    or not label_database.get("base_audit")
                    or not index["available"] or interaction_screening.get("dailymed_index") != index
                    or not label_database.get("coverage", {}).get("complete", False)
                    or interaction_screening.get("rule_build_failures"))
    if degraded:
        interaction_screening["note"] = (
            "药品资料或相互作用规则已降级，覆盖减少；未命中不能排除风险。"
            + interaction_screening.get("note", "")
        )
    return {
        "available": True,
        "status": "degraded_knowledge_coverage" if degraded else "limited_clinical_decision_support",
        "database": {
            "dataset_id": label_database["dataset_id"],
            "file_sha256": label_database["file_sha256"],
            "records_sha256": label_database["records_sha256"],
            "record_count": label_database["coverage"]["label_record_count"],
            "dailymed_index": index,
            "base_audit_available": bool(label_database.get("base_audit")),
            "searchable_product_count": len(records),
            "coverage": dict(label_database["coverage"]),
            "default_version": "v2",
            "load_provenance": label_provenance,
            "ddi_load_provenance": ddi_provenance,
            "degraded": degraded,
            "comprehensive_drug_coverage": False,
            "freshness": _database_freshness(label_database),
            "nlm_attribution": label_database.get("nlm_attribution"),
            "openfda_scope_note": (
                "这里只收录部分具体产品的说明书记录，不能代表所有厂家、剂型、给药途径或当前在售产品。"
            ),
            "ddi_file_sha256": ddi_sha256,
            "probiotic_file_sha256": probiotic_sha256,
        },
        "normalization": normalization,
        "label_lookup": {
            "performed": bool(current_medications),
            "source_scope": "selected_product_specific_openfda_spl_and_dailymed_index" if index["available"] else "selected_product_specific_openfda_spl",
            "record_count": len(label_evidence),
            "offline_excerpt_count": len(label_evidence) - index_count,
            "index_only_count": index_count,
            "records": label_evidence,
            "route_mismatch_inputs": [item["input"] for item in label_evidence if item["route_applicability"] == "outside_reviewed_routes"],
            "unmatched_inputs": normalization["unrecognized_drugs"],
            "negative_result_excludes_warning_or_contraindication": False,
        },
        "interaction_screening": interaction_screening,
        "allergy_screening": allergy_screening,
        "probiotic_decision_support": probiotic_support,
        "candidate_therapy_support": {
            "medication_candidates_generated": False,
            "status": "withheld_without_confirmed_indication_and_required_parameters",
            "official_label_evidence_returned_for_current_medications": bool(label_evidence),
            "patient_specific_dose_selected": False,
            "treatment_duration_selected": False,
            "reason": (
                "现有风险结果和用药背景不足以确认诊断，也不足以安全选择具体药物、剂量或疗程。"
            ),
            "required_before_specific_candidate_review": [
                "已确认的诊断和治疗目的",
                "治疗目标和既往治疗反应",
                "完整的药物、过敏和补充剂清单",
                "年龄、体重以及肝肾功能检验结果",
                "适用时的妊娠或哺乳状态",
                "相关合并疾病、生命体征和检验监测",
                "当前适用指南、医院药品目录和具体产品说明书复核",
            ],
        },
        "safety_boundary": {
            "research_and_clinician_review_only": True,
            "not_a_diagnosis": True,
            "not_a_prescription": True,
            "allows_start_stop_or_dose_change": False,
            "no_match_means_safe": False,
        },
        "evidence_source_ids": [
            "RXNORM_API_CURRENT",
            "OPENFDA_LABEL_CURRENT",
            "DAILYMED_SPL_CURRENT",
            "ONC_HIGH_PRIORITY_DDI_2012",
            "AGA_PROBIOTICS_2020",
        ],
    }
