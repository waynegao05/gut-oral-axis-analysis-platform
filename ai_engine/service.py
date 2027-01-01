from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import threading
from typing import Any, Callable, Mapping

from config import settings
from config.settings import (
    AC_ICAM_V8_RELEASE_NAME,
    ENABLE_INTERNAL_ORAL_ADENOMA,
    ORAL_ADENOMA_ARTIFACT_PATH,
    ORAL_ADENOMA_RELEASE_NAME,
    RESEARCH_MODEL_CONFIG_PATH,
    RESEARCH_MODEL_RELEASE_NAME,
    TEMPORAL_TOPOLOGY_FULL_RISK_ROOT,
    TEMPORAL_TOPOLOGY_RELEASE_NAME,
    TEMPORAL_TOPOLOGY_ROOT,
    WEB_MODEL_BACKEND,
)
from src import drug_knowledge, pharmacy_engine
from src.analysis_input import AnalysisInputError, StandardizationResult, prepare_analysis_input
from src.logging_utils import get_logger
from src.model_registry import get_model_bridge, model_registry
from src.pipeline import PharmacyUnavailableError, run_prepared_pipeline

from ai_engine.errors import (
    ArtifactIntegrityError,
    CapabilityUnavailableError,
    EngineError,
    FeatureDisabledError,
    InvalidInputError,
    ModelInferenceError,
    ModelNotLoadedError,
)
from ai_engine.schemas.oral_axis import oral_axis_max_bytes


PipelineRunner = Callable[[dict[str, Any]], dict[str, object]]
ModelLoader = Callable[[], object]


@dataclass(frozen=True)
class CapabilityStatus:
    enabled: bool
    available: bool
    loaded: bool
    reason: str | None = None
    missing_requirements: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "available": self.available,
            "loaded": self.loaded,
            "reason": self.reason,
            "missing_requirements": list(self.missing_requirements),
        }


def _active_release_name(backend: str) -> str:
    return {
        "ac_icam_v8": AC_ICAM_V8_RELEASE_NAME,
        "temporal_topology": TEMPORAL_TOPOLOGY_RELEASE_NAME,
        "legacy_cox": RESEARCH_MODEL_RELEASE_NAME,
    }.get(backend, backend)


def _load_model_for_backend(backend: str) -> object:
    return get_model_bridge(backend)


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


class AIService:
    """Stable service boundary around the existing model and pharmacy pipeline."""

    def __init__(
        self,
        *,
        backend: str = WEB_MODEL_BACKEND,
        pipeline_runner: PipelineRunner | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.backend = backend
        self._pipeline_runner = pipeline_runner
        self._model_loader = model_loader or (
            lambda: _load_model_for_backend(self.backend)
        )
        self._state_lock = threading.Lock()
        self._analysis_lock = threading.Lock()
        self._initialization_attempted = False
        self._model_loaded = False
        self._general_risk_loaded = False
        self._oral_adenoma_loaded = False
        self._paired_gnn_loaded = False
        self._paired_gnn_invalid = False
        self._initialization_error: str | None = None
        self._model: object | None = None
        self._logger = get_logger("gut_oral_axis.ai_engine")

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    @property
    def model_release(self) -> str:
        return _active_release_name(self.backend)

    def initialize(self) -> bool:
        with self._state_lock:
            if self._initialization_attempted:
                return self._model_loaded
            self._initialization_attempted = True
            try:
                self._model = self._model_loader()
                if self._model is None:
                    raise RuntimeError("Primary model loader returned no model.")
            except Exception as exc:
                self._initialization_error = type(exc).__name__
                if isinstance(exc, FileNotFoundError) and settings.EXTERNAL_MODEL_DIR is not None:
                    self._logger.info("Optional V8 model not installed. Pharmacy review remains available.")
                else:
                    self._logger.error("Primary model initialization failed: %s.", self._initialization_error)
                return False
            self._model_loaded = True
            self._initialization_error = None
            return True

    def standardize(self, payload: object) -> StandardizationResult:
        try:
            return prepare_analysis_input(payload, backend=self.backend)
        except AnalysisInputError as exc:
            raise InvalidInputError.from_messages(exc.errors) from exc

    def analyze(self, payload: object) -> dict[str, object]:
        standardized = self.standardize(payload)
        pharmacy_only = standardized.request.task == "pharmacy"
        if not pharmacy_only:
            self._ensure_ready()
        try:
            # Serial execution avoids concurrent loading of the heavyweight fallback
            # and gives the future desktop host a predictable memory ceiling.
            with self._analysis_lock:
                if self._pipeline_runner is not None:
                    report = self._pipeline_runner(standardized.payload)
                else:
                    report = run_prepared_pipeline(
                        standardized, model_bridge=None if pharmacy_only else self._model,
                    )
        except EngineError:
            raise
        except PharmacyUnavailableError as exc:
            raise CapabilityUnavailableError(
                str(exc), details=[{"capability": "pharmacy"}]
            ) from exc
        except ModuleNotFoundError as exc:
            raise CapabilityUnavailableError(
                details=[{"capability": "pharmacy" if pharmacy_only else "general_risk"}]
            ) from exc
        except FileNotFoundError as exc:
            if pharmacy_only:
                raise CapabilityUnavailableError(details=[{"capability": "pharmacy"}]) from exc
            raise ArtifactIntegrityError() from exc
        except ValueError as exc:
            raise InvalidInputError.from_messages([str(exc)]) from exc
        except Exception as exc:
            raise ModelInferenceError() from exc

        if not isinstance(report, dict):
            raise ModelInferenceError("模型返回了无法识别的结果结构。")
        self._record_loaded_capabilities(report)
        return self._analysis_payload(standardized, report)

    def predict(self, payload: object) -> dict[str, object]:
        analysis = self.analyze(payload)
        report = analysis["report"]
        assert isinstance(report, dict)
        return {
            "source_format": analysis["source_format"],
            "standardized_payload": analysis["standardized_payload"],
            "risk_result": analysis["risk_result"],
            "general_risk_result": analysis["general_risk_result"],
            "graph_features": report.get("gnn_features", {}),
            "recommendations": analysis["recommendations"],
            "pharmacy_assessment": analysis["pharmacy_assessment"],
            "model_release": self.model_release,
            "inference_contract": report.get("inference_contract"),
        }

    def oral_adenoma_schema(self) -> dict[str, object]:
        bridge = self._get_oral_adenoma_bridge()
        with self._state_lock:
            self._oral_adenoma_loaded = True
        return {
            "model_release": bridge.release_name,
            "research_only": True,
            "input_unit": "percent",
            "required_sum_range_percent": [bridge.sum_min, bridge.sum_max],
            "feature_count": len(bridge.feature_ids),
            "feature_ids": list(bridge.feature_ids),
            "taxonomies": list(bridge.taxonomies),
            "accepted_sample_types": sorted(bridge.accepted_sample_types),
            "validated_specimen": bridge.validated_specimen,
            "sample_type_note": bridge.sample_type_note,
            "claim_boundary": bridge.artifact["claim_boundary"],
            "source_robustness": bridge.source_robustness,
        }

    def analyze_oral_adenoma(self, payload: Mapping[str, Any]) -> dict[str, object]:
        bridge = self._get_oral_adenoma_bridge()
        with self._state_lock:
            self._oral_adenoma_loaded = True
        try:
            prediction = bridge.score(
                payload.get("oral_abundances"),
                sample_type=payload.get("sample_type"),
            )
        except ValueError as exc:
            raise InvalidInputError.from_messages([str(exc)]) from exc
        except Exception as exc:
            raise ModelInferenceError("内部口腔腺瘤模型运行失败。") from exc
        return {"oral_adenoma_result": prediction.as_dict()}

    def _paired_bridge(self):
        if not settings.ENABLE_INTERNAL_PAIRED_GNN:
            raise FeatureDisabledError("配对菌群研究功能未启用。")
        try:
            from src.paired_gnn_bridge import get_paired_gnn_bridge

            bridge = get_paired_gnn_bridge()
        except (ImportError, OSError, ValueError, TypeError, KeyError) as exc:
            with self._state_lock:
                self._paired_gnn_invalid = True
            raise ArtifactIntegrityError() from exc
        with self._state_lock:
            self._paired_gnn_loaded = True
            self._paired_gnn_invalid = False
        return bridge

    def paired_gnn_schema(self) -> dict[str, object]:
        return {"research_only": True, **self._paired_bridge().schema()}

    def analyze_paired_gnn(self, payload: dict) -> dict[str, object]:
        bridge = self._paired_bridge()
        try:
            with self._analysis_lock:
                return {"paired_gnn_result": bridge.score(payload)}
        except ValueError as exc:
            raise InvalidInputError.from_messages([str(exc)]) from exc
        except Exception as exc:
            raise ModelInferenceError("配对模型运行失败。") from exc

    def _call_oral_axis(self, operation: Callable[[Any], dict[str, object]]) -> dict[str, object]:
        try:
            from src.oral_axis_phase15_bridge import (
                OralAxisInputError,
                OralAxisUnavailable,
                get_oral_axis_bridge,
            )
        except ImportError as exc:
            raise CapabilityUnavailableError("口腔菌群研究模块或依赖未安装。") from exc

        try:
            return operation(get_oral_axis_bridge())
        except OralAxisInputError as exc:
            raise InvalidInputError(str(exc), details=[{"message": str(exc)}]) from exc
        except OralAxisUnavailable as exc:
            raise CapabilityUnavailableError(str(exc)) from exc
        except (ImportError, FileNotFoundError) as exc:
            raise CapabilityUnavailableError("口腔菌群研究模型包或依赖缺失。") from exc
        except Exception as exc:
            self._logger.error("Oral axis request failed: %s.", type(exc).__name__)
            raise ModelInferenceError("口腔菌群研究分析失败，请查看本地技术日志。") from exc

    def oral_axis_schema(self) -> dict[str, object]:
        try:
            return self._call_oral_axis(lambda bridge: bridge.schema())
        except CapabilityUnavailableError as exc:
            return {
                "available": False,
                "message": exc.public_message,
                "model_release": "phase15-oral-research",
                "folds": 25,
                "max_request_bytes": oral_axis_max_bytes(),
                "boundary": "仅供研究，不用于临床筛查或诊断。",
            }

    def oral_axis_examples(self) -> dict[str, object]:
        return self._call_oral_axis(lambda bridge: bridge.examples())

    def analyze_oral_axis(self, payload: dict[str, Any]) -> dict[str, object]:
        with self._analysis_lock:
            return self._call_oral_axis(lambda bridge: bridge.analyze(payload))

    def health(self) -> dict[str, object]:
        pharmacy_version = self._pharmacy_version()
        capabilities = self._capability_statuses(pharmacy_version)
        return {
            "engine_ready": any(capabilities[name].available for name in (
                "primary_model", "pharmacy", "oral_adenoma", "paired_gnn",
            )),
            "model_loaded": self._model_loaded,
            "active_backend": self.backend,
            "model_versions": {
                "primary": self.model_release,
                "pfs": AC_ICAM_V8_RELEASE_NAME,
                "general_risk": TEMPORAL_TOPOLOGY_RELEASE_NAME,
                "oral_adenoma": ORAL_ADENOMA_RELEASE_NAME,
                "paired_gnn": settings.PAIRED_GNN_RELEASE_NAME,
                "pharmacy": pharmacy_version,
            },
            "capabilities": {
                name: status.as_dict() for name, status in capabilities.items()
            },
            "initialization_error": self._initialization_error,
            "model_registry": model_registry(),
        }

    def _ensure_ready(self) -> None:
        if not self.initialize():
            if self.backend == "ac_icam_v8":
                raise ModelNotLoadedError("V8 模型未安装或校验未通过，请配置匹配的模型后重新启动。也可单独核对用药。")
            raise ModelNotLoadedError()

    @staticmethod
    def _analysis_payload(
        standardized: StandardizationResult,
        report: dict[str, object],
    ) -> dict[str, object]:
        return {
            "source_format": standardized.source_format,
            "standardized_payload": standardized.payload,
            "report": report,
            "risk_result": report.get("risk_result", {}),
            "general_risk_result": report.get("general_risk_result", {}),
            "recommendations": report.get("recommendations", []),
            "pharmacy_assessment": report.get("pharmacy_assessment", {}),
            "top_microbes": report.get("top_microbes", []),
            "inference_contract": report.get("inference_contract"),
        }

    def _record_loaded_capabilities(self, report: Mapping[str, object]) -> None:
        general_risk = report.get("general_risk_result")
        if not isinstance(general_risk, Mapping):
            return
        if settings.ENABLE_SYNTHETIC_RESEARCH_INDEX and general_risk.get("prediction_available") is True:
            with self._state_lock:
                self._general_risk_loaded = True

    @staticmethod
    def _get_oral_adenoma_bridge() -> Any:
        if not ENABLE_INTERNAL_ORAL_ADENOMA:
            raise FeatureDisabledError("内部口腔腺瘤研究功能当前未启用。")
        try:
            from src.oral_adenoma_bridge import get_oral_adenoma_bridge

            return get_oral_adenoma_bridge()
        except FileNotFoundError as exc:
            raise ArtifactIntegrityError() from exc
        except ValueError as exc:
            raise ArtifactIntegrityError() from exc

    def _capability_statuses(self, pharmacy_version: str) -> dict[str, CapabilityStatus]:
        general_enabled = settings.ENABLE_SYNTHETIC_RESEARCH_INDEX
        general_requirements = ("torch", "torch_geometric", "xgboost") if general_enabled else ()
        missing_modules = tuple(
            name for name in general_requirements if not _module_available(name)
        )
        required_general_paths = {
            "research_model_config": Path(RESEARCH_MODEL_CONFIG_PATH),
            "temporal_topology_artifacts": Path(TEMPORAL_TOPOLOGY_ROOT),
            "full_risk_artifacts": Path(TEMPORAL_TOPOLOGY_FULL_RISK_ROOT),
        }
        missing_paths = tuple(
            name for name, path in required_general_paths.items()
            if general_enabled and not path.exists()
        )
        general_available = general_enabled and (
            self._general_risk_loaded or (not missing_modules and not missing_paths)
        )
        general_missing = (*missing_modules, *missing_paths)

        primary_reason = (
            None if self._model_loaded else
            "initialization_failed" if self._initialization_error else "not_initialized"
        )
        pfs_enabled = self.backend == "ac_icam_v8"
        oral_available = (
            ENABLE_INTERNAL_ORAL_ADENOMA and (
                self._oral_adenoma_loaded or Path(ORAL_ADENOMA_ARTIFACT_PATH).is_file()
            )
        )

        paired_enabled = settings.ENABLE_INTERNAL_PAIRED_GNN
        paired_available = paired_enabled and not self._paired_gnn_invalid and (
            self._paired_gnn_loaded or settings.PAIRED_GNN_ARTIFACT_PATH.is_file()
        )
        return {
            "paired_gnn": CapabilityStatus(
                enabled=paired_enabled,
                available=paired_available,
                loaded=paired_enabled and self._paired_gnn_loaded,
                reason=(None if paired_available else "feature_disabled" if not paired_enabled
                        else "artifact_invalid" if self._paired_gnn_invalid else "artifact_missing"),
            ),
            "primary_model": CapabilityStatus(
                enabled=True,
                available=self._model_loaded,
                loaded=self._model_loaded,
                reason=primary_reason,
            ),
            "pfs": CapabilityStatus(
                enabled=pfs_enabled,
                available=pfs_enabled and self._model_loaded,
                loaded=pfs_enabled and self._model_loaded,
                reason=primary_reason if pfs_enabled else "inactive_backend",
            ),
            "general_risk": CapabilityStatus(
                enabled=general_enabled,
                available=general_available,
                loaded=general_enabled and self._general_risk_loaded,
                reason=(
                    "synthetic_research_disabled" if not general_enabled
                    else None if general_available else "dependency_or_artifact_missing"
                ),
                missing_requirements=general_missing,
            ),
            "pharmacy": self._pharmacy_status(pharmacy_version),
            "oral_adenoma": CapabilityStatus(
                enabled=ENABLE_INTERNAL_ORAL_ADENOMA,
                available=oral_available,
                loaded=self._oral_adenoma_loaded,
                reason=(
                    None
                    if oral_available
                    else (
                        "feature_disabled"
                        if not ENABLE_INTERNAL_ORAL_ADENOMA
                        else "artifact_missing"
                    )
                ),
            ),
        }

    @staticmethod
    def _pharmacy_version() -> str:
        try:
            return str(pharmacy_engine.load_pharmacy_knowledge_base()["engine_version"])
        except Exception:
            return "unavailable"

    @staticmethod
    def _pharmacy_status(version: str) -> CapabilityStatus:
        if version == "unavailable":
            return CapabilityStatus(True, False, False, "knowledge_base_unavailable")

        # Optional sources can fall back or disappear without disabling the rules.
        missing = []
        for name, loader in (
            ("label_database", drug_knowledge.load_label_database),
            ("ddi_database", drug_knowledge.load_ddi_database),
            ("probiotic_database", drug_knowledge.load_probiotic_database),
        ):
            try:
                source = loader()
            except (OSError, ValueError, KeyError, TypeError):
                missing.append(name)
                continue
            if source.get("load_provenance", {}).get("degraded"):
                missing.append(f"{name}_v2")
            if name == "label_database" and not drug_knowledge.supplement(source)["provenance"]["available"]:
                missing.append("dailymed_index_v3")
            if name == "label_database" and not drug_knowledge.base_audit(source):
                missing.append("dailymed_base_audit")
            if source.get("rule_failures") or source.get("coverage", {}).get("complete") is False:
                missing.append(f"{name}_coverage")
        return CapabilityStatus(
            enabled=True, available=True, loaded=True,
            reason="degraded_knowledge_coverage" if missing else None,
            missing_requirements=tuple(missing),
        )
