from __future__ import annotations

import errno

from flask import Blueprint, Flask, jsonify, render_template, request

from ai_engine.errors import EngineError
from ai_engine.schemas.oral_axis import check_oral_axis_size, oral_axis_max_bytes, oral_axis_payload
from ai_engine.service import AIService
from config.settings import (
    AC_ICAM_V8_ARTIFACT_PATH,
    AC_ICAM_V8_RELEASE_NAME,
    APP_NAME,
    DEBUG,
    ENABLE_INTERNAL_ORAL_ADENOMA,
    ENABLE_INTERNAL_PAIRED_GNN,
    HOST,
    PORT,
    RESEARCH_MODEL_RELEASE_NAME,
    TEMPORAL_TOPOLOGY_RELEASE_NAME,
    USE_RELOADER,
    WEB_MODEL_BACKEND,
)
from src.analysis_input import AnalysisInputError, prepare_analysis_input
from src.export_utils import export_report
from src.logging_utils import get_logger
from src.pipeline import PharmacyUnavailableError, run_prepared_pipeline as run_pipeline

app = Flask(__name__)
logger = get_logger("gut_oral_axis")


def _analysis_input():
    return prepare_analysis_input(
        request.get_json(force=True, silent=True), backend=WEB_MODEL_BACKEND,
    )


def _active_release_name() -> str:
    return {
        "ac_icam_v8": AC_ICAM_V8_RELEASE_NAME,
        "temporal_topology": TEMPORAL_TOPOLOGY_RELEASE_NAME,
        "legacy_cox": RESEARCH_MODEL_RELEASE_NAME,
    }.get(WEB_MODEL_BACKEND, WEB_MODEL_BACKEND)


@app.route('/', methods=['GET'])
def index():
    return render_template(
        'index.html',
        app_name=APP_NAME,
        web_model_backend=WEB_MODEL_BACKEND,
        pfs_installed=WEB_MODEL_BACKEND != "ac_icam_v8" or AC_ICAM_V8_ARTIFACT_PATH.is_file(),
        model_release=_active_release_name(),
        internal_oral_adenoma_enabled=ENABLE_INTERNAL_ORAL_ADENOMA,
        internal_paired_gnn_enabled=ENABLE_INTERNAL_PAIRED_GNN,
    )


@app.route('/internal/oral-adenoma/schema', methods=['GET'])
def oral_adenoma_schema():
    if not ENABLE_INTERNAL_ORAL_ADENOMA:
        return jsonify({"ok": False, "errors": ["内部口腔腺瘤模型未启用。"]}), 404

    try:
        from src.oral_adenoma_bridge import get_oral_adenoma_bridge

        bridge = get_oral_adenoma_bridge()
    except Exception:
        logger.exception("Unable to load the oral adenoma release.")
        return jsonify(
            {"ok": False, "errors": ["内部口腔腺瘤模型暂时不可用。"]}
        ), 503

    return jsonify(
        {
            "ok": True,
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
    )


@app.route('/internal/oral-adenoma/analyze', methods=['POST'])
def analyze_oral_adenoma():
    if not ENABLE_INTERNAL_ORAL_ADENOMA:
        return jsonify({"ok": False, "errors": ["内部口腔腺瘤模型未启用。"]}), 404

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "errors": ["输入必须是 JSON 对象。"]}), 400

    try:
        from src.oral_adenoma_bridge import get_oral_adenoma_bridge

        bridge = get_oral_adenoma_bridge()
    except Exception as exc:
        logger.error("Oral release unavailable: %s.", type(exc).__name__)
        return jsonify({"ok": False, "errors": ["内部口腔腺瘤模型暂时不可用。"]}), 503

    try:
        prediction = bridge.score(
            payload.get("oral_abundances"),
            sample_type=payload.get("sample_type"),
        )
    except ValueError as exc:
        logger.warning("Invalid oral adenoma input.")
        return jsonify({"ok": False, "errors": [str(exc)]}), 400
    except Exception:
        logger.exception("Oral adenoma analysis failed.")
        return jsonify(
            {"ok": False, "errors": ["内部口腔腺瘤模型运行失败。"]}
        ), 503

    return jsonify({"ok": True, "oral_adenoma_result": prediction.as_dict()})


@app.get("/internal/paired-gnn/schema")
@app.post("/internal/paired-gnn/analyze")
def paired_gnn():
    if not ENABLE_INTERNAL_PAIRED_GNN:
        return jsonify({"ok": False, "errors": ["配对菌群研究功能未启用。"]}), 404
    try:
        from src.paired_gnn_bridge import get_paired_gnn_bridge

        bridge = get_paired_gnn_bridge()
    except Exception as exc:
        logger.error("Paired release unavailable: %s.", type(exc).__name__)
        return jsonify({"ok": False, "errors": ["配对模型文件缺失或校验失败。"]}), 503
    if request.method != "POST":
        return jsonify({"ok": True, "research_only": True, **bridge.schema()})
    if (request.content_length or 0) > 2 * 1024 * 1024:
        return jsonify({"ok": False, "errors": ["配对数据超过 2 MB。"]}), 413
    try:
        result = bridge.score(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify({"ok": False, "errors": [str(exc)]}), 400
    except Exception as exc:
        logger.error("Paired inference failed: %s.", type(exc).__name__)
        return jsonify({"ok": False, "errors": ["配对模型运行失败。"]}), 503
    return jsonify({"ok": True, "paired_gnn_result": result})


oral_axis = Blueprint("oral_axis", __name__, url_prefix="/research/oral-axis")
oral_axis_service = AIService()


@oral_axis.after_request
def oral_axis_no_store(response):
    response.cache_control.no_store = True
    return response


@oral_axis.errorhandler(EngineError)
def oral_axis_error(exc: EngineError):
    return jsonify({"ok": False, "errors": [exc.public_message]}), exc.http_status


@oral_axis.get("/schema")
def oral_axis_schema():
    return jsonify({"ok": True, **oral_axis_service.oral_axis_schema()})


@oral_axis.get("/examples")
def oral_axis_examples():
    return jsonify({"ok": True, **oral_axis_service.oral_axis_examples()})


@oral_axis.post("/analyze")
def analyze_oral_axis():
    limit = oral_axis_max_bytes()
    check_oral_axis_size(request.content_length or 0, limit)
    body = request.stream.read(limit + 1)
    check_oral_axis_size(len(body), limit)
    payload = oral_axis_payload(body, request.mimetype)
    return jsonify({"ok": True, **oral_axis_service.analyze_oral_axis(payload)})


app.register_blueprint(oral_axis)


@app.route('/standardize', methods=['POST'])
def standardize():
    try:
        prepared = _analysis_input()
    except AnalysisInputError as exc:
        return jsonify({"ok": False, "errors": exc.errors}), 400

    return jsonify(
        {
            "ok": True,
            "source_format": prepared.source_format,
            "standardized_payload": prepared.payload,
        }
    )


@app.route('/analyze', methods=['POST'])
def analyze():
    needs_model = False
    try:
        prepared = _analysis_input()
        needs_model = prepared.request.task != "pharmacy" and WEB_MODEL_BACKEND == "ac_icam_v8"
        report = run_pipeline(prepared)
        needs_model = False
        output_path = export_report(report)
        logger.info("Analysis completed. Report saved to %s", output_path)
    except AnalysisInputError as exc:
        return jsonify({"ok": False, "errors": exc.errors}), 400
    except PharmacyUnavailableError as exc:
        return jsonify({"ok": False, "errors": [str(exc)]}), 503
    except FileNotFoundError:
        if needs_model and not AC_ICAM_V8_ARTIFACT_PATH.is_file():
            return jsonify({
                "ok": False,
                "error_code": "MODEL_NOT_LOADED",
                "errors": ["此环境未安装 V8 预后模型。可选择「仅核对用药」，或配置获准的模型后重试。"],
            }), 503
        logger.error("Analysis resource or report directory missing.")
        return jsonify({"ok": False, "errors": ["本地分析资源或报告目录缺失。"]}), 500
    except ValueError as exc:
        logger.warning("Analysis rejected invalid input.")
        return jsonify({"ok": False, "errors": [str(exc)]}), 400
    except Exception as exc:
        logger.error("Analysis failed: %s.", type(exc).__name__)
        return jsonify({"ok": False, "errors": ["分析或报告保存失败，请检查本地服务状态。"]}), 500
    return jsonify(
        {
            "ok": True,
            "source_format": prepared.source_format,
            "standardized_payload": prepared.payload,
            "report": report,
            "risk_result": report.get("risk_result", {}),
            "general_risk_result": report.get("general_risk_result", {}),
            "recommendations": report.get("recommendations", []),
            "pharmacy_assessment": report.get("pharmacy_assessment", {}),
            "top_microbes": report.get("top_microbes", []),
            "saved_to": output_path,
        }
    )


def _is_bind_error(exc: OSError) -> bool:
    return getattr(exc, "winerror", None) == 10013 or getattr(exc, "errno", None) in {
        errno.EACCES,
        errno.EADDRINUSE,
    }


def _run_app() -> None:
    candidate_ports = [PORT, 8765, 8000, 8080]
    tried_ports: list[int] = []
    last_error: OSError | None = None

    for candidate_port in candidate_ports:
        if candidate_port in tried_ports:
            continue
        tried_ports.append(candidate_port)
        try:
            print(f"Starting web app at http://{HOST}:{candidate_port}", flush=True)
            app.run(host=HOST, port=candidate_port, debug=DEBUG, use_reloader=USE_RELOADER)
            return
        except OSError as exc:
            if not _is_bind_error(exc):
                raise
            last_error = exc
            print(f"Port {candidate_port} unavailable: {exc}", flush=True)

    if last_error is not None:
        raise RuntimeError(
            "Unable to start Flask app because all candidate ports were blocked. "
            "Set GOA_PORT to an allowed port, for example: set GOA_PORT=8765"
        ) from last_error


if __name__ == '__main__':
    _run_app()
