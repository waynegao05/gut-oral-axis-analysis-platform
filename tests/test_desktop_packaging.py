from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from scripts.build_ai_engine_bundle import (
    RUNTIME_DISTRIBUTIONS,
    build_bundle,
    build_pyinstaller_arguments,
    load_artifact_entries,
)
from scripts.generate_release_manifest import write_manifest
from scripts.verify_desktop_bundle import ARTIFACT_MANIFEST, ARTIFACT_POLICY, BUILD_INPUTS


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "desktop" / "packaging" / "ai-engine-artifacts.json"
PRODUCTION = {
    "config/releases/ac_icam_real_outcome_pfs_v8.json",
    "data/pharmacy_rules_v3.json",
    "data/pharmacy_knowledge/openfda_label_evidence_v1.json",
    "data/pharmacy_knowledge/openfda_label_evidence_v2.json",
    "data/pharmacy_knowledge/high_priority_ddi_v1.json",
    "data/pharmacy_knowledge/high_priority_ddi_v2.json",
    "data/pharmacy_knowledge/probiotic_guidance_v1.json",
    "data/pharmacy_knowledge/dailymed_index_v3.json",
    "data/pharmacy_knowledge/dailymed_base_audit_v3.json",
}


@pytest.fixture
def build_root(tmp_path):
    """Test internal packaging plans without copying any private weights."""
    root = tmp_path / "source"
    for name in (*BUILD_INPUTS, ARTIFACT_MANIFEST):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, root / name)
    for name in ARTIFACT_POLICY:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"{}")
    for name in ("src", "config", "ai_engine"):
        (root / name).mkdir(exist_ok=True)
    return root


def test_desktop_sqlite_native_bundle_is_pinned_above_vulnerable_release() -> None:
    versions_root = ET.parse(ROOT / "desktop" / "Directory.Packages.props").getroot()
    versions = {
        item.attrib["Include"]: item.attrib["Version"]
        for item in versions_root.findall(".//PackageVersion")
    }
    assert versions["SQLitePCLRaw.bundle_e_sqlite3"] == "2.1.12"

    project_root = ET.parse(
        ROOT
        / "desktop"
        / "src"
        / "GutOralAxis.Persistence"
        / "GutOralAxis.Persistence.csproj"
    ).getroot()
    references = {
        item.attrib["Include"] for item in project_root.findall(".//PackageReference")
    }
    assert "SQLitePCLRaw.bundle_e_sqlite3" in references


@pytest.mark.parametrize("oral", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_pyinstaller_plan_uses_only_declared_artifacts(tmp_path: Path, build_root: Path, oral: bool, paired: bool) -> None:
    expected = PRODUCTION.copy()
    if oral:
        expected.update({"config/releases/oral_adenoma_internal_v3.json", "config/oral_adenoma_internal_v3_audit.json"})
    if paired:
        expected.add("config/releases/ohsu_buccal_stool_gnn_v1.json")
    entries = load_artifact_entries(
        build_root, build_root / ARTIFACT_MANIFEST, enable_internal_oral_adenoma=oral, enable_internal_paired_gnn=paired,
    )
    arguments = build_pyinstaller_arguments(build_root, tmp_path / "dist", tmp_path / "work", entries)
    data = [arguments[i + 1] for i, arg in enumerate(arguments) if arg == "--add-data"]
    assert len(data) == len(expected)
    assert set(data) == {f"{build_root / name}{os.pathsep}{Path(name).parent.as_posix()}" for name in expected}
    assert not {"--clean", "--noconfirm", "--collect-all", "--collect-submodules"}.intersection(arguments)
    hidden = {arguments[i + 1] for i, arg in enumerate(arguments) if arg == "--hidden-import"}
    assert all(module.startswith("uvicorn.") for module in hidden)
    excluded = {arguments[i + 1] for i, arg in enumerate(arguments) if arg == "--exclude-module"}
    assert {"archive", "outputs", "experiments", "research", "src.temporal_topology_bridge",
            "torch", "torch_geometric", "xgboost", "scipy", "sklearn"} <= excluded
    assert ("src.oral_adenoma_bridge" in excluded) == (not oral)
    assert ("src.paired_gnn_bridge" in excluded) == (not paired)
    assert not excluded.intersection(RUNTIME_DISTRIBUTIONS)
    assert {"networkx", "numpy", "pandas"} <= set(RUNTIME_DISTRIBUTIONS)


def test_plan_cli_defaults_are_read_only_and_ignore_environment(tmp_path: Path, build_root: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-S", str(build_root / "scripts/build_ai_engine_bundle.py"),
         "--plan-only", "--output-dir", str(tmp_path / "dist"), "--work-dir", str(tmp_path / "work")],
        env={**os.environ, "GOA_ENABLE_INTERNAL_ORAL_ADENOMA": "1", "GOA_ENABLE_INTERNAL_PAIRED_GNN": "1"},
        check=True, capture_output=True, text=True,
    )
    plan = json.loads(result.stdout)
    assert plan["artifact_count"] == 9
    assert not any(plan["features"].values())
    assert len(plan["input_sha256"]) == 64
    assert list(tmp_path.iterdir()) == [build_root]


def test_existing_engine_is_never_replaced(tmp_path: Path) -> None:
    (tmp_path / "goa-ai-engine").mkdir()
    with pytest.raises(FileExistsError):
        build_bundle(ROOT, tmp_path, tmp_path / "work", MANIFEST, plan_only=True)


@pytest.mark.parametrize("change", [
    {"kind": "directory"}, {"source": ROOT / "data"}, {"destination": "../outside"},
    {"source": ROOT.parent / "outside.json"},
])
def test_argument_builder_rechecks_modified_entries(tmp_path: Path, change: dict, build_root: Path) -> None:
    entries = load_artifact_entries(build_root, build_root / ARTIFACT_MANIFEST)
    entries[0].update(change)
    with pytest.raises(ValueError):
        build_pyinstaller_arguments(build_root, tmp_path / "dist", tmp_path / "work", entries)


@pytest.mark.parametrize("change", [
    {"kind": "directory"}, {"required": False}, {"feature": "enable_internal_paired_gnn"},
    {"source": "data/pharmacy_knowledge/medication_seed_v1.json"},
    {"source": "../outside.json"}, {"source": "config/releases/../settings.py"},
    {"source": r"C:\private.json"}, {"destination": r"..\escape"},
    {"destination": "C:escape"}, {"destination": "//server/share"},
    {"destination": "data"}, {"destination": "config/releases:extra"},
])
def test_custom_manifest_cannot_expand_or_redirect_allowlist(tmp_path: Path, change: dict) -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payload["entries"][0].update(change)
    manifest = tmp_path / "unsafe.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_artifact_entries(ROOT, manifest)


def test_artifact_destination_cannot_escape_bundle(tmp_path: Path) -> None:
    manifest = tmp_path / "unsafe.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "source": "config/releases/ac_icam_real_outcome_pfs_v8.json",
                        "destination": "../outside",
                        "kind": "file",
                        "required": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes the bundle"):
        load_artifact_entries(ROOT, manifest)


def test_release_manifest_hashes_files_and_excludes_itself(tmp_path: Path) -> None:
    (tmp_path / "application.exe").write_bytes(b"application")
    output = tmp_path / "release-integrity.json"
    manifest = write_manifest(tmp_path, output)
    assert manifest["file_count"] == 1
    assert manifest["files"][0]["path"] == "application.exe"
    assert len(manifest["files"][0]["sha256"]) == 64
