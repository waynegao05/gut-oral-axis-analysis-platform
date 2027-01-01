import json
import os
import sys
from pathlib import Path

APP_NAME = "Gut-Oral Axis Prototype"
HOST = os.getenv("GOA_HOST", "127.0.0.1")
PORT = int(os.getenv("GOA_PORT", "8765"))
DEBUG = os.getenv("GOA_DEBUG", "0").strip().lower() in {"1", "true", "yes", "on"}
USE_RELOADER = os.getenv("GOA_RELOADER", "0").strip().lower() in {"1", "true", "yes", "on"}
WEB_MODEL_BACKEND = os.getenv("GOA_MODEL_BACKEND", "ac_icam_v8").strip().lower()
# Explicit research opt-in only; synthetic ranks are not clinical probabilities.
ENABLE_SYNTHETIC_RESEARCH_INDEX = os.getenv(
    "GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX", "0"
).strip() == "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def desktop_model_directory(executable: Path) -> Path | None:
    """The public engine never picks up a previous install's embedded model."""
    engine = executable.resolve().parent
    manifest = engine / "ai-engine-artifacts.json"
    if manifest.is_file():
        features = json.loads(manifest.read_text(encoding="utf-8"))["features"]
        if features.get("external_models") is not True:
            return None
    app = engine.parent.parent if engine.parent.name.lower() == "runtime" else engine
    return app / "Models"


EXTERNAL_MODEL_DIR = desktop_model_directory(Path(sys.executable)) if getattr(sys, "frozen", False) else None
AC_ICAM_V8_RELEASE_NAME = "ac_icam_real_outcome_pfs_v8"
AC_ICAM_V8_ARTIFACT_PATH = (EXTERNAL_MODEL_DIR or PROJECT_ROOT / "config" / "releases") / f"{AC_ICAM_V8_RELEASE_NAME}.json"
AC_ICAM_V8_ARTIFACT_SHA256 = (
    "2ce50dacebfb755d8f519dadeb4d82c9f9eb26ba389a1acee3686078c5dff907"
)
AC_ICAM_V8_RELEASE_NOTE = (
    "Five-seed AC-ICAM real-outcome PFS release. The default clinical-core "
    "variant uses age, sex, AJCC stage, pathological T/N/M, tumor location, "
    "and morphology. A measured tumor-RNA ICR score activates the expanded "
    "variant; microbiome and treatment fields do not alter the deployed PFS score."
)

# Independent oral-only adenoma research endpoint. It is disabled by default
# and never changes the AC-ICAM V8 PFS score.
ENABLE_INTERNAL_ORAL_ADENOMA = os.getenv(
    "GOA_ENABLE_INTERNAL_ORAL_ADENOMA", "0"
).strip().lower() in {"1", "true", "yes", "on"}
ORAL_ADENOMA_RELEASE_NAME = "oral_adenoma_internal_v3"
ORAL_ADENOMA_ARTIFACT_PATH = (
    PROJECT_ROOT / "config" / "releases" / "oral_adenoma_internal_v3.json"
)
ORAL_ADENOMA_ARTIFACT_SHA256 = (
    "71e855e5123fe0d0d3f31f0d13ea1c85bb3e7e0e4d192d24abb30d6638ba1994"
)
# Independent paired samples only. This never replaces or adjusts the PFS model.
ENABLE_INTERNAL_PAIRED_GNN = os.getenv(
    "GOA_ENABLE_INTERNAL_PAIRED_GNN", "0"
).strip().lower() in {"1", "true", "yes", "on"}
PAIRED_GNN_RELEASE_NAME = "ohsu_buccal_stool_gnn_v1"
PAIRED_GNN_ARTIFACT_PATH = PROJECT_ROOT / "config" / "releases" / f"{PAIRED_GNN_RELEASE_NAME}.json"
PAIRED_GNN_ARTIFACT_SHA256 = "bed9cd1d00cf921bfabcf36c3c95318fc862b132ef8560b3b37024ea3763d685"
RESEARCH_MODEL_CONFIG_PATH = PROJECT_ROOT / "config" / "releases" / "temporal_topology_v6.yaml"
RESEARCH_MODEL_RELEASE_NAME = "cox_fixed_split_ensemble_v1"
RESEARCH_MODEL_RELEASE_NOTE = (
    "Locked web release for the conservative GNN + Cox mainline using the "
    "5-seed fixed-split ensemble."
)
RESEARCH_MODEL_CHECKPOINT_GLOB = "outputs/current_mainline_v2/cox_fixed_split_repeat/research_seed*/best_model.pt"
RESEARCH_MODEL_EXPECTED_ENSEMBLE_SIZE = 5
RESEARCH_MODEL_ALLOW_FALLBACK = os.getenv("GOA_ALLOW_SINGLE_CHECKPOINT_FALLBACK", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
RESEARCH_MODEL_FALLBACK_CHECKPOINT = PROJECT_ROOT / "outputs/current_mainline_v2/research/best_model.pt"
RESEARCH_MODEL_MAX_REFERENCE_BATCH = 64
RESEARCH_MODEL_REFERENCE_CACHE = PROJECT_ROOT / "outputs" / "current_mainline_v2" / "web_research_model_reference_cache.json"
RESEARCH_MODEL_RELEASE_METRICS = {
    "split_seed": 42,
    "single_model_mean_c_index": 0.7387742292571311,
    "single_model_std_c_index": 0.002903875316886964,
    "ensemble_c_index": 0.7409744768991116,
    "tabular_best_c_index": 0.7395456853805641,
    "graph_perturbation_gap_min": 0.023192755616166405,
    "graph_perturbation_gap_max": 0.025424957062076037,
}

# Previous formal web backend retained for local comparison and rollback.
# The older Cox bridge also remains available under archive/legacy_web_backends/.
TEMPORAL_TOPOLOGY_RELEASE_NAME = "temporal_topology_aft_cross_split_consensus_v1"
TEMPORAL_TOPOLOGY_RELEASE_NOTE = (
    "Cross-split consensus of the structure-aware GNN mainline and the "
    "five-seed temporal-topology AFT expert. Web topology is inferred from "
    "the submitted abundances, clinical variables, and metabolites."
)
TEMPORAL_TOPOLOGY_ROOT = PROJECT_ROOT / "outputs" / "current_mainline_v2" / "temporal_independent_v3"
TEMPORAL_TOPOLOGY_FULL_RISK_ROOT = PROJECT_ROOT / "outputs" / "current_mainline_v2" / "full_risk_head_refiner_v2"
TEMPORAL_TOPOLOGY_SPLIT_SEEDS = (42, 43)
TEMPORAL_TOPOLOGY_MODEL_SEEDS = (7, 21, 42, 123, 2026)
TEMPORAL_TOPOLOGY_DEVICE = os.getenv("GOA_TEMPORAL_DEVICE", "cpu").strip().lower()
TEMPORAL_TOPOLOGY_RELEASE_METRICS = {
    "evaluation_protocol": "mean_of_two_split_specific_held_out_tests",
    "selection_uses_test_labels": False,
    "consensus_alpha": 0.63,
    "mean_reference_test_c_index": 0.740333369578418,
    "mean_selected_test_c_index": 0.7570563484482322,
    "mean_test_c_index_delta": 0.01672297886981422,
    "mean_test_calibrated_cox_loss_delta": -0.013212326324814505,
    "split42_selected_test_c_index": 0.760865719845024,
    "split43_selected_test_c_index": 0.7532469770514404,
    "metric_scope_note": (
        "These are the mean split-specific held-out results, not a direct "
        "validation score for the deployment-time average of both splits."
    ),
    "deployment_scope_note": (
        "Held-out metrics used research-table topology and deterministic eight-sample "
        "evaluation batches. Web inference uses inferred topology and a fixed calibration "
        "anchor, so the held-out C-index must not be presented as direct web validation."
    ),
    "dataset_note": "topology_v6 is synthetic/noisy augmented research data.",
}
TEMPORAL_TOPOLOGY_INFERENCE_METRICS = {
    "protocol": "strict_split_train_ridge_evaluated_on_validation_and_test",
    "split42": {
        "function_score_mae": 0.1277855247282125,
        "function_score_r2": 0.33959964297996426,
        "edge_weight_mae": 0.15440188178524603,
        "edge_weight_r2": 0.31242098908295723,
    },
    "split43": {
        "function_score_mae": 0.1282800074900478,
        "function_score_r2": 0.3372923994984766,
        "edge_weight_mae": 0.15270936192840592,
        "edge_weight_r2": 0.3257498418334567,
    },
    "scope_note": (
        "This measures reconstruction of research-table topology from web-available "
        "inputs; inferred values are not laboratory measurements."
    ),
}

DEFAULT_MICROBE_WEIGHTS = {
    "Fusobacterium": 0.9,
    "Porphyromonas": 0.8,
    "Prevotella": 0.4,
    "Streptococcus": 0.2,
    "Lactobacillus": -0.5,
}

DEFAULT_CLINICAL_WEIGHTS = {
    "age": 0.008,
    "bmi": 0.015,
    "smoking": 0.25,
    "family_history": 0.3,
}

DEFAULT_METABOLITE_WEIGHTS = {
    "bile_acids": 0.10,
    "scfa": -0.15,
    "tryptophan_metabolism": 0.08,
}

RISK_THRESHOLDS = {
    "low": 1.4,
    "medium": 2.4,
}
