"""Read-only checks for a local engine cache. SHA-256 detects drift, not authorship."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator, TypedDict

if __package__:
    from scripts.generate_release_manifest import build_manifest, hash_file
else:
    from generate_release_manifest import build_manifest, hash_file


ARTIFACT_MANIFEST = Path("desktop/packaging/ai-engine-artifacts.json")
LIGHTWEIGHT_RUNTIME = "lightweight"
PHASE15_RUNTIME = "phase15-oral-cpu"
# Model JSON and compressed sidecars are not identifiable by filename alone.
# Only known runtime data may use these formats in an external-model build.
RESTRICTED_DATA_SUFFIXES = {".json", ".zip", ".rar", ".7z", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".zst"}
BUILD_INPUTS = (
    "scripts/build_ai_engine_bundle.py",
    "scripts/verify_desktop_bundle.py",
    "scripts/generate_release_manifest.py",
    "scripts/generate_python_dependency_inventory.py",
    "requirements-desktop-build.txt",
    "requirements-ai-engine.txt",
    "requirements.txt",
    "requirements-research.txt",
)

# External builds only ship these resources. New internal artifacts must not
# implicitly become public, even when they have no feature gate.
PHARMACY_ARTIFACTS = (
    "data/pharmacy_rules_v3.json",
    "data/pharmacy_knowledge/openfda_label_evidence_v1.json",
    "data/pharmacy_knowledge/openfda_label_evidence_v2.json",
    "data/pharmacy_knowledge/high_priority_ddi_v1.json",
    "data/pharmacy_knowledge/high_priority_ddi_v2.json",
    "data/pharmacy_knowledge/probiotic_guidance_v1.json",
    "data/pharmacy_knowledge/dailymed_index_v3.json",
    "data/pharmacy_knowledge/dailymed_base_audit_v3.json",
)

# An alternate --artifact-manifest may not widen the release policy or bypass a gate.
ARTIFACT_POLICY = {
    "config/releases/ac_icam_real_outcome_pfs_v8.json": None,
    **dict.fromkeys(PHARMACY_ARTIFACTS),
    "config/releases/oral_adenoma_internal_v3.json": "enable_internal_oral_adenoma",
    "config/oral_adenoma_internal_v3_audit.json": "enable_internal_oral_adenoma",
    "config/releases/ohsu_buccal_stool_gnn_v1.json": "enable_internal_paired_gnn",
}


class ArtifactEntry(TypedDict):
    source: Path
    destination: str
    kind: str


def engine_features(
    *, enable_internal_oral_adenoma: bool = False, enable_internal_paired_gnn: bool = False,
    external_models: bool = False,
) -> dict[str, bool]:
    features = {
        "enable_internal_oral_adenoma": enable_internal_oral_adenoma,
        "enable_internal_paired_gnn": enable_internal_paired_gnn,
    }
    if external_models:
        if any(features.values()):
            raise ValueError("--external-models cannot be combined with internal model flags.")
        features["external_models"] = True
    return features


def check_artifacts(
    root: Path, entries: list[ArtifactEntry], *, external_models: bool = False,
) -> set[str]:
    """Validate resolved files even when callers supply the PyInstaller entries directly."""
    root = root.resolve()
    names = set()
    gates = set()
    for entry in entries:
        source = entry["source"]
        if not isinstance(source, Path) or entry["kind"] != "file":
            raise ValueError("Only individual artifact files are allowed.")
        name = source.relative_to(root).as_posix()
        if external_models and name not in PHARMACY_ARTIFACTS:
            raise ValueError(f"Artifact forbidden with --external-models: {name}")
        if name not in ARTIFACT_POLICY or name in names or source.resolve() != source:
            raise ValueError(f"Unapproved, redirected or duplicate artifact: {name}")
        if entry["destination"] != Path(name).parent.as_posix():
            raise ValueError(f"Artifact destination escapes the bundle allowlist: {name}")
        if not source.is_file():
            raise FileNotFoundError(f"Required AI Engine artifact is missing: {source}")
        names.add(name)
        gate = ARTIFACT_POLICY[name]
        if gate:
            gates.add(gate)
    expected = set(PHARMACY_ARTIFACTS) if external_models else {
        name for name, gate in ARTIFACT_POLICY.items() if not gate or gate in gates
    }
    if names != expected:
        raise ValueError("Incomplete AI Engine artifact selection.")
    return gates


def load_artifact_entries(
    repository_root: Path,
    manifest_path: Path,
    *,
    enable_internal_oral_adenoma: bool = False,
    enable_internal_paired_gnn: bool = False,
    external_models: bool = False,
) -> list[ArtifactEntry]:
    root = repository_root.resolve()
    features = engine_features(
        enable_internal_oral_adenoma=enable_internal_oral_adenoma,
        enable_internal_paired_gnn=enable_internal_paired_gnn, external_models=external_models,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or payload.get("schema_version") != 1
            or not isinstance(payload.get("entries"), list)):
        raise ValueError("Unsupported AI Engine artifact manifest.")

    remaining = ARTIFACT_POLICY.copy()
    entries: list[ArtifactEntry] = []
    for item in payload["entries"]:
        if not isinstance(item, dict) or item.get("kind") != "file" or item.get("required") is not True:
            raise ValueError("Only required individual files are allowed in the artifact manifest.")
        name = item.get("source")
        if not isinstance(name, str) or name not in remaining:
            raise ValueError(f"Unapproved or duplicate artifact source: {name}")
        destination = Path(name).parent.as_posix()
        if item.get("destination") != destination:
            raise ValueError(f"Artifact destination escapes the bundle allowlist: {item.get('destination')}")
        gate = remaining.pop(name)
        if item.get("feature") != gate:
            raise ValueError(f"Wrong feature gate for {name}")
        if external_models and name not in PHARMACY_ARTIFACTS:
            continue
        if gate and not features[gate]:
            continue
        entries.append({"source": root / name, "destination": destination, "kind": "file"})
    if remaining:
        raise ValueError(f"Incomplete artifact allowlist: {', '.join(remaining)}")
    check_artifacts(root, entries, external_models=external_models)
    return entries


def _files(path: Path) -> Iterator[Path]:
    # Check directories before descent: a Windows junction can redirect a whole tree.
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        raise ValueError(f"Links are not allowed in bundle inputs or outputs: {path}")
    if path.is_dir():
        for child in path.iterdir():
            yield from _files(child)
    elif path.is_file():
        yield path
    else:
        raise ValueError(f"Not a regular file or directory: {path}")


def bundle_inputs(
    repository_root: Path,
    artifact_manifest: Path,
    *,
    enable_internal_oral_adenoma: bool = False,
    enable_internal_paired_gnn: bool = False,
    external_models: bool = False,
) -> tuple[list[ArtifactEntry], dict]:
    root = repository_root.resolve()
    features = engine_features(
        enable_internal_oral_adenoma=enable_internal_oral_adenoma,
        enable_internal_paired_gnn=enable_internal_paired_gnn, external_models=external_models,
    )
    entries = load_artifact_entries(root, artifact_manifest, **features)
    resources = [
        {
            **entry,
            "source": entry["source"].relative_to(root).as_posix(),
            "required": True,
            "sha256": hash_file(entry["source"]),
        }
        for entry in entries
    ]
    sources = {name: hash_file(root / name) for name in BUILD_INPUTS}
    sources[ARTIFACT_MANIFEST.as_posix()] = hash_file(artifact_manifest)
    for directory in ("src", "ai_engine", "config"):
        for path in _files(root / directory):
            if path.suffix.lower() == ".py":
                sources[path.relative_to(root).as_posix()] = hash_file(path)
    # Only the dependency profile affects the engine. The external package is
    # neither a build input nor a resource; the bridge authenticates it at runtime.
    deploy = root / "outputs/phase15_outer_final/deploy_bundle"
    record = {
        "schema_version": 1, "features": features, "entries": resources,
        "runtime_profile": PHASE15_RUNTIME if external_models or deploy.is_dir() else LIGHTWEIGHT_RUNTIME,
    }
    encoded = json.dumps([sources, record], sort_keys=True, separators=(",", ":")).encode()
    record["input_sha256"] = sha256(encoded).hexdigest()
    return entries, record


def is_research_payload(relative: Path, *, external_models: bool = False) -> bool:
    suffix = relative.suffix.casefold()
    if suffix in {
        ".pt", ".pth", ".ckpt", ".safetensors", ".joblib", ".pkl", ".pickle", ".r",
        ".npz", ".npy", ".onnx",
    } or any(part.casefold() in {
        "outputs", "phase15_outer_final", "deploy_bundle", "models", "experiments",
    } for part in relative.parts):
        return True
    return external_models and (
        suffix in {".pdb", ".bin", ".model", ".weights", ".h5", ".hdf5", ".keras", ".pb",
                   ".tflite", ".ubj", ".xgb", ".ptl", ".rds", ".rdata"}
        or any(part.casefold() in {"releases", "model", "weights", "checkpoints", "external_models"}
               for part in relative.parts)
    )


def _runtime_data(relative: Path) -> bool:
    return relative.as_posix() in {
        "_internal/base_library.zip",
        "_internal/dateutil/zoneinfo/dateutil-zoneinfo.tar.gz",
        "_internal/networkx/generators/atlas.dat.gz",
        "_internal/torch/_dynamo/graph_break_registry.json",
        "_internal/setuptools/config/distutils.schema.json",
        "_internal/setuptools/config/setuptools.schema.json",
    } or any(relative.match(pattern) for pattern in (
        "_internal/*.dist-info/scm_file_list.json",
        "_internal/*.dist-info/scm_version.json",
        "_internal/*.dist-info/sboms/*.cyclonedx.json",
    ))


def check_layout(bundle: Path, record: dict) -> None:
    if not bundle.is_dir():
        raise ValueError(f"Not an AI Engine bundle directory: {bundle}")
    external = record.get("features", {}).get("external_models", False)
    required = {"_internal/" + item["source"] for item in record["entries"]}
    if external and (record.get("runtime_profile") != PHASE15_RUNTIME
                     or required != {"_internal/" + name for name in PHARMACY_ARTIFACTS}):
        raise ValueError("Unexpected external-model runtime or artifact selection.")
    required.update({"goa-ai-engine.exe", "ai-engine-artifacts.json", "python-dependencies.json"})
    blocked = {
        "config", "data", "archive", "legacy", "legacy_web_backends",
        "research", "training", "torch_geometric", "xgboost", "sklearn",
    }
    if record.get("runtime_profile") == PHASE15_RUNTIME:
        required.add("_internal/torch/lib/torch_cpu.dll")
    else:
        blocked.update({"torch", "torch.libs", "scipy", "scipy.libs", "sympy", "threadpoolctl", "threadpoolctl.py"})
    for path in _files(bundle):
        name = path.relative_to(bundle)
        relative = name.as_posix()
        if relative in required:
            if not path.stat().st_size:
                raise ValueError(f"Empty AI Engine file: {relative}")
            required.remove(relative)
            continue
        if relative == "runtime-integrity.json":
            continue
        top, _, tail = relative.partition("/")
        package = tail.split("/", 1)[0].casefold()
        if (top != "_internal" or not tail or package in blocked
                or is_research_payload(name, external_models=external)
                or (external and name.suffix.casefold() in RESTRICTED_DATA_SUFFIXES and not _runtime_data(name))):
            raise ValueError(f"Unexpected AI Engine file: {relative}")
    if required:
        raise ValueError(f"Missing AI Engine files: {', '.join(sorted(required))}")


def verify_bundle(
    repository_root: Path,
    bundle: Path,
    artifact_manifest: Path | None = None,
    *,
    external_models: bool = False,
    **features: bool,
) -> None:
    manifest = artifact_manifest or repository_root / ARTIFACT_MANIFEST
    _, record = bundle_inputs(repository_root, manifest, external_models=external_models, **features)
    check_layout(bundle, record)
    integrity = bundle / "runtime-integrity.json"
    stored = json.loads(integrity.read_text(encoding="utf-8"))
    packaged = json.loads((bundle / "ai-engine-artifacts.json").read_text(encoding="utf-8"))
    if not isinstance(stored, dict) or stored.get("versions") != record or packaged != record:
        raise ValueError("Stale AI Engine inputs, feature flags or artifact manifest.")
    if external_models and any(
        item["features"]["external_models"] is not True for item in (stored["versions"], packaged)
    ):
        raise ValueError("Expected boolean features.external_models in AI Engine manifests.")

    # Enumerate from disk, never open a path supplied by an untrusted cache manifest.
    actual = build_manifest(bundle, integrity, None)
    for key in ("schema_version", "file_count", "total_bytes", "files"):
        if stored.get(key) != actual[key]:
            raise ValueError(f"AI Engine runtime integrity mismatch: {key}")
    hashes = {item["path"]: item["sha256"] for item in actual["files"]}
    for item in record["entries"]:
        name = "_internal/" + item["source"]
        if hashes.get(name) != item["sha256"]:
            raise ValueError(f"Bundled resource SHA-256 differs from source: {name}")
