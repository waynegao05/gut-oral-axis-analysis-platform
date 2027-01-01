from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from scripts import build_ai_engine_bundle as builder
from scripts.generate_release_manifest import write_manifest
from scripts.verify_desktop_bundle import ARTIFACT_MANIFEST, BUILD_INPUTS, bundle_inputs, verify_bundle


ROOT = Path(__file__).resolve().parents[1]
V8 = "config/releases/ac_icam_real_outcome_pfs_v8.json"
ORAL = "config/releases/oral_adenoma_internal_v3.json"
AUDIT = "config/oral_adenoma_internal_v3_audit.json"
PAIRED = "config/releases/ohsu_buccal_stool_gnn_v1.json"


def _put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    manifest = (ROOT / ARTIFACT_MANIFEST).read_bytes()
    _put(root / ARTIFACT_MANIFEST, manifest)
    for name in (*BUILD_INPUTS, "src/pipeline.py", "config/settings.py", "ai_engine/api/app.py"):
        _put(root / name, b"# input")
    for entry in json.loads(manifest)["entries"]:
        if "feature" not in entry:
            _put(root / entry["source"], b"{}")
    return root


def _refresh_manifest(cache: Path) -> None:
    write_manifest(cache, cache / "runtime-integrity.json", cache / "ai-engine-artifacts.json")


def _cache(repo: Path, *, omit: str = "", **flags: bool) -> Path:
    _, record = bundle_inputs(repo, repo / ARTIFACT_MANIFEST, **flags)
    cache = repo.parent / "cached engine"
    files = {
        "goa-ai-engine.exe": b"stub",
        "python-dependencies.json": b"{}",
        "ai-engine-artifacts.json": json.dumps(record).encode(),
        "_internal/python.dll": b"runtime",
    }
    for entry in record["entries"]:
        files["_internal/" + entry["source"]] = (repo / entry["source"]).read_bytes()
    for name, content in files.items():
        if name != omit:
            _put(cache / name, content)
    _refresh_manifest(cache)
    return cache


def test_verify_cli_is_read_only_and_requires_matching_flags(repo: Path, monkeypatch, capsys) -> None:
    for name in (ORAL, AUDIT, PAIRED):
        _put(repo / name, b"{}")
    cache = _cache(repo, enable_internal_oral_adenoma=True, enable_internal_paired_gnn=True)
    before = {p: p.stat().st_mtime_ns for p in cache.rglob("*")}
    script = str(repo / "scripts/build_ai_engine_bundle.py")
    monkeypatch.setattr(builder, "__file__", script)
    args = [script, "--verify-bundle", str(cache), "--enable-internal-oral-adenoma"]
    monkeypatch.setattr(sys, "argv", [*args, "--enable-internal-paired-gnn"])
    builder.main()
    assert "verified" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        builder.main()
    assert error.value.code != 0
    assert {p: p.stat().st_mtime_ns for p in cache.rglob("*")} == before


def test_disabled_resources_are_not_required_or_hashed(repo: Path) -> None:
    cache = _cache(repo)
    _put(repo / ORAL, b"disabled")
    verify_bundle(repo, cache)
    with pytest.raises(FileNotFoundError, match="audit"):
        bundle_inputs(repo, repo / ARTIFACT_MANIFEST, enable_internal_oral_adenoma=True)
    with pytest.raises(FileNotFoundError, match="ohsu"):
        bundle_inputs(repo, repo / ARTIFACT_MANIFEST, enable_internal_paired_gnn=True)
    _put(repo / AUDIT, b"{}")
    with pytest.raises(ValueError):
        verify_bundle(repo, cache, enable_internal_oral_adenoma=True)


def test_redirected_resource_and_linked_cache_directory_fail(repo: Path, monkeypatch) -> None:
    cache = _cache(repo)
    # Simulate redirected paths without requiring Windows symlink privileges.
    resolve = Path.resolve
    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", lambda path: repo.parent / "outside" if path == repo / V8 else resolve(path))
        with pytest.raises(ValueError, match="redirected"):
            bundle_inputs(repo, repo / ARTIFACT_MANIFEST)
    monkeypatch.setattr(Path, "is_junction", lambda path: path == cache / "_internal", raising=False)
    with pytest.raises(ValueError, match="Links"):
        verify_bundle(repo, cache)


def test_missing_integrity_file_is_not_regenerated(repo: Path) -> None:
    cache = _cache(repo)
    integrity = cache / "runtime-integrity.json"
    integrity.rename(cache.parent / "saved-manifest.json")
    with pytest.raises(FileNotFoundError):
        verify_bundle(repo, cache)
    assert not integrity.exists()


@pytest.mark.parametrize("name", [
    "src/pipeline.py", "src/new.py", "ai_engine/api/app.py", "config/settings.py",
    "scripts/build_ai_engine_bundle.py", "scripts/verify_desktop_bundle.py",
    "requirements-desktop-build.txt", ARTIFACT_MANIFEST, V8, "data/pharmacy_rules_v3.json",
])
def test_input_drift_invalidates_cache(repo: Path, name: str | Path) -> None:
    cache = _cache(repo)
    source = repo / name
    _put(source, (source.read_bytes() if source.exists() else b"") + b" ")
    with pytest.raises(ValueError, match="Stale"):
        verify_bundle(repo, cache)


@pytest.mark.parametrize("missing", ["goa-ai-engine.exe", "python-dependencies.json", "_internal/" + V8])
def test_required_files_cannot_be_omitted_from_integrity_manifest(repo: Path, missing: str) -> None:
    with pytest.raises(ValueError, match="Missing"):
        verify_bundle(repo, _cache(repo, omit=missing))


@pytest.mark.parametrize("name", ["goa-ai-engine.exe", "_internal/python.dll", "_internal/extra.dll"])
def test_changed_or_unlisted_runtime_file_fails(repo: Path, name: str) -> None:
    cache = _cache(repo)
    _put(cache / name, b"edit")
    with pytest.raises(ValueError, match="integrity"):
        verify_bundle(repo, cache)


def test_rehashed_resource_must_match_source_bytes(repo: Path) -> None:
    cache = _cache(repo)
    _put(cache / "_internal" / V8, b"[]")
    _refresh_manifest(cache)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_bundle(repo, cache)


@pytest.mark.parametrize("name", [
    ORAL, AUDIT, PAIRED, "data/pharmacy_knowledge/extra.json", "archive/raw.csv",
    "outputs/weights.pt", "legacy/model.json", "other/model.pth", "other/plot.R",
])
def test_rehashed_extra_artifacts_are_still_forbidden(repo: Path, name: str) -> None:
    cache = _cache(repo)
    _put(cache / "_internal" / name, b"{}")
    _refresh_manifest(cache)
    with pytest.raises(ValueError, match="Unexpected"):
        verify_bundle(repo, cache)


def test_old_manifest_without_build_identity_fails(repo: Path) -> None:
    cache = _cache(repo)
    write_manifest(cache, cache / "runtime-integrity.json")
    with pytest.raises(ValueError, match="Stale"):
        verify_bundle(repo, cache)


@pytest.mark.parametrize("field", ["file_count", "total_bytes", "files"])
def test_inconsistent_manifest_fails_without_following_its_paths(repo: Path, field: str) -> None:
    cache = _cache(repo)
    path = cache / "runtime-integrity.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if field == "files":
        manifest["files"][0]["path"] = "../outside"
    else:
        manifest[field] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        verify_bundle(repo, cache)
