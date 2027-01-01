"""External-model packaging checks with inert inputs and no build tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts import build_ai_engine_bundle as builder
from scripts import build_desktop_web as web
from scripts import verify_desktop_bundle as bundle
from scripts import verify_desktop_release as release
from scripts.generate_release_manifest import write_manifest
from config.settings import desktop_model_directory


def test_public_engine_looks_beside_the_app_not_in_old_embedded_files(tmp_path):
    engine = tmp_path / "Runtime" / "Engine"
    engine.mkdir(parents=True)
    exe = engine / "goa-ai-engine.exe"
    manifest = engine / "ai-engine-artifacts.json"
    assert desktop_model_directory(exe) == tmp_path / "Models"
    manifest.write_text('{"features":{"external_models":true}}', encoding="utf-8")
    assert desktop_model_directory(exe) == tmp_path / "Models"
    manifest.write_text('{"features":{}}', encoding="utf-8")
    assert desktop_model_directory(exe) is None


ROOT = Path(__file__).resolve().parents[1]
V8 = "config/releases/ac_icam_real_outcome_pfs_v8.json"
DESKTOP_FLAGS = {"enable_internal_oral_adenoma": False, "enable_internal_paired_gnn": False}
ENGINE_FLAGS = {**DESKTOP_FLAGS, "external_models": True}
SHELL = shutil.which("pwsh") or shutil.which("powershell")


def _put(path: Path, data: bytes = b"stub") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "weight free checkout"
    for name in (*bundle.BUILD_INPUTS, bundle.ARTIFACT_MANIFEST, "package.json"):
        _put(root / name, (ROOT / name).read_bytes())
    for name in ("src/bridge.py", "ai_engine/__main__.py", "config/settings.py"):
        _put(root / name, b"# stub")
    for name in bundle.ARTIFACT_POLICY:
        if name.startswith("data/"):
            _put(root / name, b"{}")
    return root


def _cli(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", "-S", "scripts/build_ai_engine_bundle.py", "--external-models", *args],
        cwd=repo, capture_output=True, text=True, check=check,
    )


def test_plan_without_models_is_independent_of_private_files_and_outputs(repo: Path) -> None:
    args = ("--plan-only", "--output-dir", "dist", "--work-dir", "work")
    plan = json.loads(_cli(repo, *args).stdout)
    entries, record = bundle.bundle_inputs(repo, repo / bundle.ARTIFACT_MANIFEST, external_models=True)
    assert plan["features"] == record["features"] == ENGINE_FLAGS
    assert record["features"]["external_models"] is True
    assert plan["runtime_profile"] == record["runtime_profile"] == bundle.PHASE15_RUNTIME
    assert plan["artifact_count"] == len(entries) == 8
    assert all(item["source"].startswith("data/pharmacy") for item in record["entries"])
    arguments = plan["arguments"]
    assert arguments == builder.build_pyinstaller_arguments(
        repo, repo / "dist", repo / "work", entries, external_models=True,
    )

    def values(option: str) -> set[str]:
        return {arguments[i + 1] for i, arg in enumerate(arguments) if arg == option}

    assert values("--add-data") == {f"{e['source']}{os.pathsep}{e['destination']}" for e in entries}
    assert {"torch", "scipy.sparse", "scipy.optimize", "scipy.special", "threadpoolctl"} <= values("--hidden-import")
    assert {"outputs", "experiments", "deploy_bundle", "src.oral_adenoma_bridge",
            "src.paired_gnn_bridge"} <= values("--exclude-module")
    assert not (repo / "dist").exists() and not (repo / "work").exists()

    _put(repo / "outputs/phase15_outer_final/deploy_bundle/predict.py", b"raise AssertionError")
    for name in bundle.ARTIFACT_POLICY:
        if name.startswith("config/"):
            _put(repo / name)
    assert json.loads(_cli(repo, *args).stdout) == plan
    _, internal = bundle.bundle_inputs(repo, repo / bundle.ARTIFACT_MANIFEST)
    assert internal["runtime_profile"] == record["runtime_profile"]
    assert internal["input_sha256"] != record["input_sha256"]
    assert len(internal["entries"]) == 9 and "external_models" not in internal["features"]


@pytest.mark.parametrize("flag", DESKTOP_FLAGS)
def test_external_rejects_private_switches_before_build_or_verification(repo: Path, flag: str) -> None:
    option = "--" + flag.replace("_", "-")
    for args in (("--plan-only", "--output-dir", "dist", "--work-dir", "work"), ("--verify-bundle", "cache")):
        result = _cli(repo, *args, option, check=False)
        assert result.returncode == 2 and "--external-models cannot be combined" in result.stderr
    with pytest.raises(ValueError, match="cannot be combined"):
        release.verify_release(repo, external_models=True, **{flag: True})


def test_direct_arguments_cannot_reintroduce_internal_resources(repo: Path) -> None:
    entries = bundle.load_artifact_entries(repo, repo / bundle.ARTIFACT_MANIFEST, external_models=True)
    for private in (name for name in bundle.ARTIFACT_POLICY if name.startswith("config/")):
        _put(repo / private)
        extra = {"source": repo / private, "destination": Path(private).parent.as_posix(), "kind": "file"}
        with pytest.raises(ValueError, match="forbidden"):
            builder.build_pyinstaller_arguments(
                repo, repo / "dist", repo / "work", [*entries, extra], external_models=True,
            )
    with pytest.raises(ValueError, match="Incomplete"):
        bundle.check_artifacts(repo, entries[:-1], external_models=True)


def _seal_engine(engine: Path) -> None:
    write_manifest(engine, engine / "runtime-integrity.json", engine / "ai-engine-artifacts.json")


@pytest.fixture
def engine(repo: Path) -> Path:
    root = repo.parent / "public release/Runtime/Engine"
    _, record = bundle.bundle_inputs(repo, repo / bundle.ARTIFACT_MANIFEST, external_models=True)
    _put(root / "goa-ai-engine.exe")
    _put(root / "python-dependencies.json", b"{}")
    _put(root / "ai-engine-artifacts.json", json.dumps(record).encode())
    for entry in record["entries"]:
        _put(root / "_internal" / entry["source"], b"{}")
    for name in (
        "torch/lib/torch_cpu.dll", "torch/_dynamo/graph_break_registry.json", "base_library.zip",
        "dateutil/zoneinfo/dateutil-zoneinfo.tar.gz", "networkx/generators/atlas.dat.gz",
        "scipy.libs/libscipy_openblas.dll", "pydantic_core-1.dist-info/sboms/core.cyclonedx.json",
    ):
        _put(root / "_internal" / name)
    _seal_engine(root)
    return root


def test_verify_requires_explicit_matching_mode_and_boolean_marker(repo: Path, engine: Path) -> None:
    assert "verified" in _cli(repo, "--verify-bundle", str(engine)).stdout
    _put(repo / V8)
    with pytest.raises(ValueError):
        bundle.verify_bundle(repo, engine)
    metadata = engine / "ai-engine-artifacts.json"
    record = json.loads(metadata.read_bytes())
    record["features"]["external_models"] = 1
    _put(metadata, json.dumps(record).encode())
    _seal_engine(engine)
    with pytest.raises(ValueError, match="boolean"):
        bundle.verify_bundle(repo, engine, external_models=True)


@pytest.mark.parametrize("name", [
    V8, "config/releases/oral_adenoma_internal_v3.json", "torch/renamed.json",
    "other/ohsu_buccal_stool_gnn_v1.JSON", "outputs/phase15_outer_final/deploy_bundle/predict.py",
    "extra/anchor.NPZ", "other/weights.bin", "symbols/engine.PDB", "other/deploy_bundle.zip",
])
def test_rehashed_engine_cannot_hide_models_or_debug_symbols(repo: Path, engine: Path, name: str) -> None:
    _put(engine / "_internal" / name)
    _seal_engine(engine)
    with pytest.raises(ValueError, match="Unexpected"):
        bundle.verify_bundle(repo, engine, external_models=True)


@pytest.fixture
def staged(repo: Path, engine: Path, monkeypatch) -> Path:
    monkeypatch.setattr(release, "ROOT", repo)
    monkeypatch.setattr(web, "WEB_MODEL_BACKEND", "ac_icam_v8")
    root = engine.parent.parent
    web.build_desktop_web(root / "WebUI", internal_oral_adenoma_enabled=False, internal_paired_gnn_enabled=False)
    for name in release.REQUIRED:
        if not (root / name).exists():
            _put(root / name)
    for name in ("Assets/AppIcon.ico", "Assets/AppIcon.png", "version-manifest.json"):
        shutil.copyfile(release.PROJECT / name, root / name)
    settings = {**DESKTOP_FLAGS, "allow_development_engine_fallback": False}
    _put(root / "desktop-settings.json", json.dumps(settings).encode())
    _put(root / "workloads.qnn.json", b"{}")
    write_manifest(root, root / "release-integrity.json", root / "version-manifest.json")
    return root


def test_external_release_and_zip_require_matching_engine_and_no_private_files(staged: Path, monkeypatch) -> None:
    archive = staged.parent / "fixture.zip"
    with ZipFile(archive, "x") as out:
        for path in staged.rglob("*"):
            if path.is_file():
                out.write(path, path.relative_to(staged).as_posix())
    monkeypatch.setattr(sys, "argv", [
        "verify_desktop_release.py", "--root", str(staged), "--zip", str(archive), "--external-models",
    ])
    release.main()
    with pytest.raises(ValueError, match="feature mismatch"):
        release.verify_release(staged)
    with ZipFile(archive, "a") as out:
        out.writestr(V8, b"{}")
    with pytest.raises(ValueError, match="ZIP"):
        release.verify_release(staged, external_models=True, archive=archive)


@pytest.mark.parametrize("name", [
    V8, "Assets/other.json", "Runtime/Engine/_internal/renamed.json", "GutOralAxis.Infrastructure.pdb",
    "deploy_bundle.zip", "extra/models.tar.gz",
])
def test_rehashed_public_release_rejects_misplaced_files(staged: Path, name: str) -> None:
    _put(staged / name)
    write_manifest(staged, staged / "release-integrity.json", staged / "version-manifest.json")
    with pytest.raises(ValueError, match="outside the desktop release|Unexpected"):
        release.verify_release(staged, external_models=True)


@pytest.mark.skipif(not SHELL, reason="PowerShell unavailable")
@pytest.mark.parametrize("cached", [False, True])
def test_windows_external_build_forwards_only_engine_option_and_omits_symbols(tmp_path: Path, cached: bool) -> None:
    script = Path("scripts/build_windows_desktop.ps1")
    _put(tmp_path / script, (ROOT / script).read_bytes())
    _put(tmp_path / "desktop/src/GutOralAxis.Desktop/version-manifest.json",
         (release.PROJECT / "version-manifest.json").read_bytes())
    _put(tmp_path / "cache/probe.txt")
    # Isolate every native command and deliberately stop before ZIP creation.
    probe = r"""
$ErrorActionPreference = 'Stop'
$env:PATH = ''
function npm.cmd { $global:LASTEXITCODE = 0 }
function dotnet { Write-Output "dotnet $args"; $global:LASTEXITCODE = 0 }
function MockPython {
    Write-Output "python $args"
    if ($args -contains 'scripts/build_ai_engine_bundle.py' -and $args -contains '--output-dir') {
        $dist = $args[$args.IndexOf('--output-dir') + 1]
        New-Item -ItemType Directory -Path (Join-Path $dist 'goa-ai-engine') -Force | Out-Null
    }
    $global:LASTEXITCODE = [int]($args -contains 'scripts/verify_desktop_release.py' -and $args -contains '--root')
}
foreach ($key in @('EnableInternalPairedGnn', 'EnableInternalOralAdenoma')) {
    $conflict = @{}
    $conflict[$key] = $true
    try {
        & ./scripts/build_windows_desktop.ps1 -Python MockPython -ExternalModels @conflict
        throw 'missing conflict'
    } catch {
        if ($_.Exception.Message -notlike '-ExternalModels cannot be combined*') { throw }
    }
}
try {
    & ./scripts/build_windows_desktop.ps1 -Python MockPython -ExternalModels CACHE_ARGS
    throw 'missing stop'
} catch {
    if ($_.Exception.Message -ne 'Desktop release verification failed.') { throw }
}
exit 0
"""
    result = subprocess.run(
        [SHELL, "-NoProfile", "-NonInteractive", "-Command",
         probe.replace("CACHE_ARGS", "-AiEngineBundle cache" if cached else "")],
        cwd=tmp_path, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    engines = [line for line in lines if "build_ai_engine_bundle.py" in line]
    assert len(engines) == 2 and ("--verify-bundle" in engines[0]) is cached
    assert "--verify-bundle" in engines[1]
    checks, = [line for line in lines if "verify_desktop_release.py" in line and "--root" in line]
    assert all("--external-models" in line and "--enable-internal" not in line for line in [*engines, checks])
    web_call, = [line for line in lines if "build_desktop_web.py" in line]
    assert "--external-models" not in web_call
    assert "--disable-internal-oral-adenoma --disable-internal-paired-gnn" in web_call
    publish, = [line for line in lines if line.startswith("dotnet publish")]
    assert "-p:DebugSymbols=false" in publish and "-p:DebugType=None" in publish
    settings, = tmp_path.glob("artifacts/windows/*/desktop-settings.json")
    assert json.loads(settings.read_text(encoding="utf-8-sig")) == {
        **DESKTOP_FLAGS, "allow_development_engine_fallback": False,
    }
    assert not list(tmp_path.rglob("*.zip*"))
