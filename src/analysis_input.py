"""Transport-independent validation, before any lossy model preprocessing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from config.settings import WEB_MODEL_BACKEND
from src.clinical_standardizer import standardize_raw_payload
from src.model_registry import InferenceRequest, WEB_REQUIRED_CLINICAL_FIELDS, validate_inference_request
from src.validators import METADATA_BINARY_FIELDS, validate_payload


class AnalysisInputError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(" ".join(errors))


@dataclass(frozen=True)
class StandardizationResult:
    source_format: str
    payload: dict[str, Any]
    request: InferenceRequest
    backend: str


def prepare_analysis_input(
    payload: object, *, backend: str = WEB_MODEL_BACKEND,
) -> StandardizationResult:
    if not isinstance(payload, dict):
        raise AnalysisInputError(["输入必须是 JSON 对象。"])

    candidate = deepcopy(payload)
    # A malformed canonical section must not turn the request into an empty raw one.
    canonical = "clinical" in candidate or "microbes" in candidate
    if canonical:
        for key in ("demographics", "oncology", "oral_microbiome", "history",
                    "clinical_context", "medication_context"):
            if key in candidate:
                raise AnalysisInputError([f"请勿混用原始字段 {key} 与标准字段 clinical 或 microbes。"])
    try:
        if not canonical:
            candidate = standardize_raw_payload(candidate)
        request = validate_inference_request(candidate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnalysisInputError([str(exc)]) from exc

    if request.task == "pfs" and backend != "ac_icam_v8":
        raise AnalysisInputError(["显式 PFS 任务需要 ac_icam_v8 后端。"])
    clinical_required = backend == "ac_icam_v8" or request.task == "pharmacy"
    valid, errors = validate_payload(
        candidate,
        require_positive_microbes=not clinical_required,
        required_clinical_fields=WEB_REQUIRED_CLINICAL_FIELDS if clinical_required else (),
    )
    if not valid:
        raise AnalysisInputError(errors)

    candidate["microbes"] = {name.strip(): value for name, value in candidate["microbes"].items()}
    metadata = candidate.get("metadata", {})
    for key in METADATA_BINARY_FIELDS:
        if key in metadata:
            metadata[key] = int(float(metadata[key]))
    return StandardizationResult(
        "canonical" if canonical else "raw_standardized", candidate, request, backend,
    )
