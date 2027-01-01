from __future__ import annotations

import math
import re
from typing import Any, Dict

from src.model_registry import validate_inference_request
from src.validators import METADATA_BINARY_FIELDS, METADATA_LIST_FIELDS, checked_microbe_name


SMOKING_TRUE = {"yes", "true", "1", "current", "former", "ever"}
FAMILY_HISTORY_TRUE = {"yes", "true", "1", "positive"}
SMOKING_FALSE = {"no", "false", "0", "never"}
FAMILY_HISTORY_FALSE = {"no", "false", "0", "negative"}
GENERAL_TRUE = {"yes", "true", "1", "positive", "present"}
GENERAL_FALSE = {"no", "false", "0", "negative", "absent"}
EXPLICIT_NONE_VALUES = {
    "无",
    "没有",
    "否认",
    "none",
    "no",
    "nil",
    "n/a",
    "na",
    "no known allergies",
    "no current medications",
}


def _to_float(value: Any, *, field_name: str, required: bool = False) -> float | None:
    if value is None or value == "":
        if required:
            raise ValueError(f"{field_name} 缺少数值。")
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 必须是有效数字。")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} 必须是有效数字，当前值为 {value!r}。") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} 不能是 NaN 或 Infinity。")
    return number


def _to_binary(value: Any, truthy: set[str], falsy: set[str], *, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 不能是布尔值，请填写 0 或 1。")
    if isinstance(value, (int, float)) and value in (0, 1):
        return float(value)
    text = str(value).strip().lower()
    if text in truthy:
        return 1.0
    if text in falsy:
        return 0.0
    raise ValueError(f"{field_name} 只能填写明确的是/否、true/false 或 1/0，当前值为 {value!r}。")


def _normalize_microbe_payload(microbe_payload: Any) -> Dict[str, float]:
    microbes: Dict[str, float] = {}
    seen: set[str] = set()
    if isinstance(microbe_payload, dict):
        for raw_name, value in microbe_payload.items():
            name = checked_microbe_name(raw_name, seen, field_path="oral_microbiome")
            microbes[str(name)] = float(
                _to_float(value, field_name=f"oral_microbiome.{name}", required=True)
            )
        return microbes
    if not isinstance(microbe_payload, list):
        raise ValueError("oral_microbiome.taxa 必须是菌群列表或名称到丰度的 JSON 对象。")
    for index, item in enumerate(microbe_payload):
        path = f"oral_microbiome.taxa[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{path} 必须是 JSON 对象。")
        names = [key for key in ("taxon", "name", "node_name") if key in item]
        values = [key for key in ("abundance", "relative_abundance", "value") if key in item]
        if len(names) != 1:
            raise ValueError(f"{path} 必须提供一个菌群名称（taxon、name 或 node_name）。")
        if len(values) != 1:
            raise ValueError(f"{path} 必须提供一个丰度（abundance、relative_abundance 或 value）。")
        name = checked_microbe_name(item[names[0]], seen, field_path=path)
        microbes[name] = float(
            _to_float(item[values[0]], field_name=f"{path}.{values[0]}", required=True)
        )
    return microbes


def _set_optional_number(target: Dict[str, float], key: str, value: Any, field_name: str) -> None:
    parsed = _to_float(value, field_name=field_name)
    if parsed is not None:
        target[key] = parsed


def _set_optional_text(
    target: Dict[str, Any],
    key: str,
    value: Any,
) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"clinical.{key} 必须是非空文本。")
    target[key] = value.strip()


def _set_optional_binary(
    target: Dict[str, float],
    key: str,
    value: Any,
    truthy: set[str],
    falsy: set[str],
    field_name: str,
) -> None:
    if value is None or value == "":
        return
    target[key] = _to_binary(value, truthy, falsy, field_name=field_name)


def _split_unknown_name(text: str) -> list[str]:
    # Keep multi-drug phrases ambiguous, but never absorb a separate "unknown" into a known name.
    parts = [part.strip() for part in re.split(r"[和与及+＋,，]|\band\b", text, flags=re.I)]
    if len(parts) == 2 and all(parts) and any(
        re.fullmatch(r"(?:未知|不详|不明)(?:药物?|过敏原)?|unknown(?: drug| allergen)?", part, re.I)
        for part in parts
    ):
        return parts
    return [text]


def parse_medication_list(value: Any, *, field_name: str) -> list[str] | None:
    """None means not reported; only an explicit negative or empty array means []."""
    if value is None:
        return None
    if isinstance(value, str):
        values = [value]
        separators = r"[,，、;；\r\n]+"
    elif isinstance(value, (list, tuple)):
        if not value:
            return []
        values = value
        # A comma inside a structured item can introduce a dose, route or reaction.
        separators = r"[、;；\r\n]+"
    else:
        raise ValueError(f"{field_name} 必须是字符串列表或逗号分隔文本。")

    result: list[str] = []
    explicit_none = False
    for index, item in enumerate(values):
        if item is None:
            continue
        if not isinstance(item, str):
            raise ValueError(f"{field_name}[{index}] 必须是文本。")
        for part in re.split(separators, item):
            text = part.strip()
            if not text or re.fullmatch(r"[\s,，]+", text):
                continue
            for name in _split_unknown_name(text):
                if name.lower() in EXPLICIT_NONE_VALUES:
                    explicit_none = True
                else:
                    result.append(name)
    return result if result or explicit_none else None


def _object_section(payload: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = payload.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key} 必须是 JSON 对象。")
    return value


def standardize_raw_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("输入必须是 JSON 对象。")
    validate_inference_request(payload)
    demographics = _object_section(payload, "demographics")
    history = _object_section(payload, "history")
    oral_microbiome = _object_section(payload, "oral_microbiome")
    metabolites_raw = _object_section(payload, "metabolites")
    context = _object_section(payload, "clinical_context")
    oncology = _object_section(payload, "oncology")
    medication_context = _object_section(payload, "medication_context")
    supplied_metadata = _object_section(payload, "metadata")

    microbes = _normalize_microbe_payload(oral_microbiome.get("taxa", oral_microbiome))

    clinical: Dict[str, Any] = {}
    _set_optional_number(clinical, "age", demographics.get("age"), "demographics.age")
    _set_optional_number(clinical, "bmi", demographics.get("bmi"), "demographics.bmi")
    _set_optional_text(clinical, "sex", demographics.get("sex"))
    _set_optional_binary(
        clinical,
        "smoking",
        history.get("smoking"),
        SMOKING_TRUE,
        SMOKING_FALSE,
        "history.smoking",
    )
    _set_optional_binary(
        clinical,
        "family_history",
        history.get("family_history_colorectal_or_ibd"),
        FAMILY_HISTORY_TRUE,
        FAMILY_HISTORY_FALSE,
        "history.family_history_colorectal_or_ibd",
    )
    for key in ("stage", "path_t", "path_n", "path_m", "icr_score"):
        _set_optional_number(
            clinical,
            key,
            oncology.get(key, context.get(key)),
            f"oncology.{key}",
        )
    _set_optional_text(
        clinical,
        "tumor_location",
        oncology.get("tumor_location", context.get("tumor_location")),
    )
    _set_optional_text(
        clinical,
        "tumor_morphology",
        oncology.get("tumor_morphology", context.get("tumor_morphology")),
    )

    metabolites: Dict[str, float] = {}
    for key, value in metabolites_raw.items():
        _set_optional_number(metabolites, key, value, f"metabolites.{key}")

    metadata: Dict[str, Any] = {
        "sample_id": str(payload.get("sample_id", context.get("sample_id", supplied_metadata.get("sample_id", "unknown")))),
        "sex": demographics.get("sex", "unknown"),
        "chief_complaint": context.get("chief_complaint", ""),
        "suspected_condition": context.get(
            "suspected_condition", supplied_metadata.get("suspected_condition", "gut_risk_screening")
        ),
    }
    # Preserve structured pharmacy fields when the raw history has no answer.
    for field in ("task", "diagnosis_status", *METADATA_LIST_FIELDS, *METADATA_BINARY_FIELDS):
        if field in supplied_metadata:
            metadata[field] = supplied_metadata[field]

    for field in ("current_medications", "drug_allergies"):
        for section_name, section in (("medication_context", medication_context), ("history", history)):
            entries = parse_medication_list(
                section.get(field), field_name=f"{section_name}.{field}"
            )
            if entries is not None:
                metadata[field] = entries
                break

    binary_fields = {
        "recent_antibiotics": history.get("recent_antibiotics"),
        "recent_probiotics": history.get("recent_probiotics"),
        "renal_impairment": medication_context.get(
            "renal_impairment", history.get("renal_impairment")
        ),
        "hepatic_impairment": medication_context.get(
            "hepatic_impairment", history.get("hepatic_impairment")
        ),
        "pregnancy": medication_context.get("pregnancy", demographics.get("pregnancy")),
    }
    for field, value in binary_fields.items():
        if value is not None and value != "":
            metadata[field] = _to_binary(
                value,
                GENERAL_TRUE,
                GENERAL_FALSE,
                field_name=f"medication_context.{field}",
            )

    return {
        "microbes": microbes,
        "clinical": clinical,
        "metabolites": metabolites,
        "metadata": metadata,
    }
