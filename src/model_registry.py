"""Bounded inference policy; archived models are never implicit defaults."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from config import settings


WEB_REQUIRED_CLINICAL_FIELDS = ("age", "sex")
PFS_REQUIRED_ONCOLOGY_FIELDS = (
    "stage", "path_t", "path_n", "path_m", "tumor_location", "tumor_morphology",
)
PFS_REQUIRED_CLINICAL_FIELDS = (
    *WEB_REQUIRED_CLINICAL_FIELDS, *PFS_REQUIRED_ONCOLOGY_FIELDS,
)
PFS_OPTIONAL_CLINICAL_FIELDS = ("icr_score",)
PFS_SUPPORTED_PATH_M_VALUES = (0, 1)
PFS_UNKNOWN_PATH_M_TOKENS = frozenset({"unknown", "mx", "na", "n/a", "未知", "不详"})
DIAGNOSIS_STATUSES = (
    "confirmed_crc", "no_known_crc", "confirmed_no_crc", "suspected_crc", "unknown",
)
INFERENCE_TASKS = ("auto", "pfs", "pharmacy")


def pfs_missing_fields(clinical: Mapping[str, Any]) -> list[str]:
    """Unknown M is missing information, never an observed M0."""
    missing = []
    for field in PFS_REQUIRED_CLINICAL_FIELDS:
        value = clinical.get(field)
        if value is None or (isinstance(value, str) and (
            not value.strip()
            or (field == "path_m" and value.strip().casefold() in PFS_UNKNOWN_PATH_M_TOKENS)
        )):
            missing.append(field)
    return missing


def pfs_input_contract(artifact: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The runtime policy is authoritative; old export declarations are provenance."""
    contract: dict[str, Any] = {
        "policy_source": "src.model_registry",
        "required_clinical_fields": list(PFS_REQUIRED_CLINICAL_FIELDS),
        "optional_clinical_fields": list(PFS_OPTIONAL_CLINICAL_FIELDS),
        "supported_clinical_fields": [*PFS_REQUIRED_CLINICAL_FIELDS, *PFS_OPTIONAL_CLINICAL_FIELDS],
        "path_m_policy": {
            "required": True,
            "supported_values": list(PFS_SUPPORTED_PATH_M_VALUES),
            "unknown_supported": False,
            "unknown_action": "withhold_prediction",
            "unknown_api_representation": "omit_clinical.path_m",
            "imputation_allowed": False,
            "message": (
                "当前模型需要已确认的 M 分期（M0 或 M1）。缺失或未知时暂不计算 PFS，"
                "不会把未知当成 M0，也不会据此判断健康或排除癌症。"
            ),
            "api_message": "通过接口提交时，未知 M 请省略 clinical.path_m；不要填 0 代替未知。",
        },
        "icr_policy": {
            "required_for_variant": "clinical_icr",
            "without_measured_icr_variant": "clinical_core",
            "imputation_allowed": False,
            "message": "ICR 可不提供；只有提供实测肿瘤 RNA ICR 分数时才使用 ICR 版本。",
        },
        "diagnosis_policy": {
            "default": "unknown",
            "required_for_pfs": "confirmed_crc",
            "missing_pathology_implies_healthy": False,
            "message": "未提供诊断状态时按未知处理；病理字段齐全不等于已确认诊断。",
        },
    }
    if artifact is not None:
        declared_required = list(artifact["required_clinical_fields"])
        declared_optional = list(artifact["optional_clinical_fields"])
        matches = (
            set(declared_required) == set(PFS_REQUIRED_CLINICAL_FIELDS)
            and set(declared_optional) == set(PFS_OPTIONAL_CLINICAL_FIELDS)
        )
        contract["artifact_declaration"] = {
            "required_clinical_fields": declared_required,
            "optional_clinical_fields": declared_optional,
            "matches_runtime": matches,
            "runtime_required_but_artifact_optional": [
                field for field in PFS_REQUIRED_CLINICAL_FIELDS if field in declared_optional
            ],
            "authoritative_for_runtime": False,
            "message": (
                "发布文件的字段声明与当前运行规则一致。" if matches else
                "发布文件保留旧版字段声明，当前输入要求以运行规则为准。"
            ),
        }
        if "path_m" in declared_optional:
            contract["artifact_declaration"]["message"] += (
                "旧版将 M 分期列为可选，但数值处理中会按训练中位数补值；"
                "这不能代表患者实际为 M0。"
            )
        contract["numeric_training_ranges"] = deepcopy(artifact["numeric_training_ranges"])
        age = artifact["numeric_training_ranges"]["age"]
        contract["population_message"] = (
            f"当前模型来自已确诊结直肠癌研究队列，训练年龄为 {age['minimum']:g} 至 "
            f"{age['maximum']:g} 岁。超出训练范围时不提供可用预测；"
            "范围内的结果也仅供研究，不代表已完成外部临床验证。"
        )
    return contract


def model_registry() -> dict[str, object]:
    """Return a fresh, serializable description of the one current PFS family."""
    return {
        "model_id": settings.AC_ICAM_V8_RELEASE_NAME,
        "backend": "ac_icam_v8",
        "status": "current_research",
        "task": "pfs",
        "endpoint": "PFS",
        "input_contract": pfs_input_contract(),
        "variants": {
            "clinical_core": {"requires_measured_icr": False},
            "clinical_icr": {"requires_measured_icr": True},
        },
        "units": {
            "risk_score": "reference_percentile_0_100",
            "risk_percentile": "reference_percentile_0_100",
            "raw_model_risk": "calibrated_relative_risk_index_not_probability",
            "pfs_probability": "probability_0_1",
            "progression_probability": "one_minus_pfs_probability_0_1",
            "time_horizon": "months",
        },
        "research_evidence": {
            "data_basis": "AC_ICAM_observed_PFS_outcomes",
            "validation_scope": "internal_out_of_fold_research",
            "formal_metrics_scope": "historical_all_stage_benchmark_not_web_eligible_subset",
            "formal_metrics_note": (
                "原模型指标基于全研究队列，包含超过网页年龄范围及训练时插补 M 分期的病例；"
                "不能视为当前网页可评分人群的表现。"
            ),
            "clinical_validation_established": False,
            "screening_or_diagnostic_model": False,
            "artifact_sha256": settings.AC_ICAM_V8_ARTIFACT_SHA256,
        },
        "eligibility": {
            "population": "diagnosed_AJCC_I_IV_colorectal_cancer",
            "required_clinical_fields": list(PFS_REQUIRED_CLINICAL_FIELDS),
            "optional_clinical_fields": list(PFS_OPTIONAL_CLINICAL_FIELDS),
            "optional_measured_field": "icr_score",
            "diagnosis_status_path": "metadata.diagnosis_status",
            "allowed_diagnosis_statuses": list(DIAGNOSIS_STATUSES),
            "task_path": "metadata.task",
            "allowed_tasks": list(INFERENCE_TASKS),
            "missing_pathology_implies_healthy": False,
            "default_diagnosis_status": "unknown",
            "legacy_policy": "missing_diagnosis_withholds_pfs",
        },
    }


@dataclass(frozen=True)
class InferenceRequest:
    task: str = "auto"
    diagnosis_status: str | None = None


def parse_inference_request(metadata: Mapping[str, Any] | None) -> InferenceRequest:
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise ValueError("附加信息（metadata）必须是一个对象。")
    for field, allowed in (
        ("task", INFERENCE_TASKS), ("diagnosis_status", DIAGNOSIS_STATUSES),
    ):
        if field in metadata:
            value = metadata[field]
            if not isinstance(value, str) or value not in allowed:
                label = "分析任务" if field == "task" else "诊断状态"
                raise ValueError(f"{label}（metadata.{field}）填写无效，可选值：{', '.join(allowed)}。")
    return InferenceRequest(
        task=metadata.get("task", "auto"),
        diagnosis_status=metadata.get("diagnosis_status"),
    )


def validate_inference_request(payload: Mapping[str, Any]) -> InferenceRequest:
    # These controls must not disappear during numeric clinical preprocessing.
    for section, values in (("", payload), ("clinical.", payload.get("clinical", {}))):
        if isinstance(values, Mapping):
            for field in ("task", "diagnosis_status"):
                if field in values:
                    raise ValueError(f"请将该选项填写在 metadata.{field}，不要放在 {section}{field}。")
    clinical = payload.get("clinical", {})
    if isinstance(clinical, Mapping) and isinstance(clinical.get("path_m"), bool):
        raise ValueError(
            "M 分期（clinical.path_m）不能填写 true 或 false；请提供已确认的 0 或 1，未知时省略该字段。"
        )
    return parse_inference_request(payload.get("metadata"))


def pfs_eligibility(
    clinical: Mapping[str, Any], request: InferenceRequest,
) -> dict[str, Any]:
    missing = [f"clinical.{field}" for field in pfs_missing_fields(clinical)]
    reason = None
    if request.task == "pharmacy":
        reason = "task_not_requested"
    elif request.diagnosis_status not in (None, "confirmed_crc"):
        reason = "diagnosis_not_confirmed"
    elif missing:
        reason = "missing_oncology_fields"
    elif request.diagnosis_status is None:
        reason = "diagnosis_not_confirmed"
    return {
        "eligible": reason is None,
        "reason": reason,
        "requested_task": request.task,
        "diagnosis_status": request.diagnosis_status or "unknown",
        "diagnosis_source": "caller" if request.diagnosis_status else "not_provided",
        "assumption": None,
        "missing_fields": missing,
        "missing_pathology_implies_healthy": False,
    }


def pfs_contract(
    risk: Mapping[str, Any], features: Mapping[str, Any], eligibility: Mapping[str, Any],
) -> dict[str, object]:
    registry = model_registry()
    eligibility = dict(eligibility)
    if features.get("out_of_training_range_inputs"):
        eligibility.update(eligible=False, reason="out_of_training_range")
    # A stale score cannot override a failed eligibility check.
    available = eligibility.get("eligible") is True and risk.get("prediction_available") is True
    return {
        "schema_version": 1,
        "task": registry["task"],
        "endpoint": registry["endpoint"],
        "model_id": registry["model_id"],
        "model_variant": risk["model_variant"] if available else "not_calculated",
        "status": "available" if available else "not_available",
        "units": registry["units"],
        "input_contract": features.get("input_contract", registry["input_contract"]),
        "research_evidence": {
            **registry["research_evidence"],
            "formal_metrics": features.get("formal_metrics") if available else None,
        },
        "eligibility": eligibility,
        "research_use_only": True,
        "absolute_cancer_probability": False,
        "screening_result": False,
        "result": {
            "risk_percentile": risk.get("risk_percentile") if available else None,
            "pfs_probability": risk["pfs_probability"] if available else {"36": None, "60": None},
            "progression_probability": (
                risk["progression_probability"] if available else {"36": None, "60": None}
            ),
        },
    }


def get_model_bridge(backend: str) -> Any:
    if backend == "ac_icam_v8":
        from src.ac_icam_v8_bridge import get_ac_icam_v8_model_bridge

        return get_ac_icam_v8_model_bridge()
    if backend not in {"temporal_topology", "legacy_cox"}:
        raise RuntimeError(f"Unsupported GOA_MODEL_BACKEND: {backend!r}.")
    if not settings.ENABLE_SYNTHETIC_RESEARCH_INDEX:
        raise RuntimeError(
            "Archived synthetic research backends require "
            "GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX=1; the current PFS family is ac_icam_v8."
        )
    if backend == "temporal_topology":
        from src.temporal_topology_bridge import get_temporal_topology_model_bridge

        return get_temporal_topology_model_bridge()
    from archive.legacy_web_backends.cox_ensemble_v1 import get_research_model_bridge

    return get_research_model_bridge()
