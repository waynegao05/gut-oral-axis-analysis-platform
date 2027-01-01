from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict
from uuid import uuid4

from config import settings
from config.settings import WEB_MODEL_BACKEND
from src.ac_icam_v8_bridge import ACICAMV8ModelBridge
from src.analysis_input import StandardizationResult, prepare_analysis_input
from src.graph_builder import build_microbe_graph, graph_topology_features
from src.model_registry import get_model_bridge
from src.pharmacy_engine import build_pharmacy_assessment
from src.preprocess import build_structured_input
from src.report import build_report


class PharmacyUnavailableError(RuntimeError):
    """The required rules failed, not an optional knowledge-source downgrade."""


def _get_model_bridge() -> Any:
    return get_model_bridge(WEB_MODEL_BACKEND)


def run_pipeline(payload: object) -> Dict[str, object]:
    return run_prepared_pipeline(prepare_analysis_input(payload, backend=WEB_MODEL_BACKEND))


def run_prepared_pipeline(
    prepared: StandardizationResult, *, model_bridge: Any = None,
) -> Dict[str, object]:
    """Adapters that also return the standardized input can reuse their validated copy."""
    payload = prepared.payload
    request = prepared.request
    submitted_microbes = {name: float(value) for name, value in payload["microbes"].items()}
    metadata = payload.get("metadata", {})
    structured = build_structured_input(payload)
    # V8 and medication review do not consume a graph. Paired GNN inference has
    # its own specimen contract; a five-genus input is not a paired panel.
    graph_features: dict[str, object] = {"graph_computed": False}
    if request.task != "pharmacy" and prepared.backend != "ac_icam_v8":
        graph = build_microbe_graph(structured.microbes)
        graph_features = {"graph_computed": True, **graph_topology_features(graph)}
    if request.task == "pharmacy":
        model_prediction = ACICAMV8ModelBridge.pharmacy_only_prediction(
            microbes=structured.microbes, clinical=structured.clinical, request=request,
        )
    else:
        if model_bridge is None:
            model_bridge = (
                _get_model_bridge() if prepared.backend == WEB_MODEL_BACKEND
                else get_model_bridge(prepared.backend)
            )
        model_prediction = model_bridge.score(
            structured.microbes,
            structured.clinical,
            structured.metabolites,
            **({"metadata": metadata} if prepared.backend == "ac_icam_v8" else {}),
        )
    risk_result = model_prediction.risk_result
    general_risk_result = getattr(
        model_prediction,
        "general_risk_result",
        None,
    )
    general_risk_features = getattr(
        model_prediction,
        "general_risk_features",
        None,
    )
    gnn_features = {**graph_features, **model_prediction.model_features}
    if general_risk_features is not None:
        gnn_features["general_risk_model"] = general_risk_features

    pharmacy_risk_result = risk_result
    pharmacy_model_features = gnn_features
    if (
        settings.ENABLE_SYNTHETIC_RESEARCH_INDEX
        and request.task == "auto"
        and risk_result.get("prediction_available") is False
        and general_risk_result is not None
        and general_risk_result.get("not_available_reason")
        != "incomplete_microbiome_panel"
    ):
        pharmacy_risk_result = general_risk_result
        pharmacy_model_features = {
            **graph_features,
            **(general_risk_features or {}),
        }
    if pharmacy_risk_result.get("prediction_available") is False:
        pharmacy_risk_result = {
            **pharmacy_risk_result,
            "risk_score": None,
            "risk_percentile": None,
            "raw_model_risk": None,
            "risk_level": "not_available",
        }
    try:
        pharmacy_assessment = build_pharmacy_assessment(
            submitted_microbes=submitted_microbes,
            clinical=structured.clinical,
            risk_result=pharmacy_risk_result,
            model_features=pharmacy_model_features,
            metadata=metadata,
        )
    except (OSError, ValueError) as exc:
        raise PharmacyUnavailableError("药学核对暂时不可用，请检查本地药学规则。") from exc
    pharmacy_assessment["inference_context"] = {
        "safety_screening_independent_of_pfs": True,
        "risk_source": (
            pharmacy_risk_result.get("endpoint", "research_risk_index")
            if pharmacy_risk_result.get("prediction_available") is not False else None
        ),
        "synthetic_research_index_used": (
            settings.ENABLE_SYNTHETIC_RESEARCH_INDEX
            and pharmacy_risk_result.get("prediction_available") is not False
            and pharmacy_risk_result.get("endpoint") != "PFS"
        ),
    }
    recommendations = list(pharmacy_assessment["recommendations"])
    report = build_report(
        submitted_microbes,
        gnn_features,
        risk_result,
        recommendations,
        pharmacy_assessment=pharmacy_assessment,
        general_risk_result=general_risk_result,
    )
    if "inference_contract" in risk_result:
        report["inference_contract"] = risk_result["inference_contract"]
    # Persist the values used for this run, not free-text notes or unrelated identifiers.
    report["analysis_id"] = uuid4().hex
    report["analyzed_at"] = datetime.now(timezone.utc).isoformat()
    report["input_snapshot"] = deepcopy({
        "clinical": payload.get("clinical", {}),
        "microbes": submitted_microbes,
        "metabolites": payload.get("metabolites", {}),
        "metadata": {
            key: metadata[key] for key in (
                "sample_id", "task", "diagnosis_status", "suspected_condition",
                "current_medications", "drug_allergies", "recent_antibiotics",
                "recent_probiotics", "renal_impairment", "hepatic_impairment", "pregnancy",
            ) if key in metadata
        },
    })
    return report
