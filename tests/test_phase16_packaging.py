from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import build_ai_engine_bundle as builder
from scripts import generate_python_dependency_inventory as inventory
from scripts import verify_desktop_bundle as verifier
from scripts import verify_desktop_release as release
from scripts.generate_release_manifest import write_manifest


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = Path("outputs/phase15_outer_final/deploy_bundle")
IMPORTS = {"torch", "scipy.sparse", "scipy.optimize", "scipy.special", "threadpoolctl"}
CPU_DLL = "torch/lib/torch_cpu.dll"


def _put(path: Path, data: bytes = b"stub") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "local checkout"
    for name in (*verifier.BUILD_INPUTS, verifier.ARTIFACT_MANIFEST):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, root / name)
    for name in verifier.ARTIFACT_POLICY:
        _put(root / name, b"{}")
    for name in ("src/bridge.py", "ai_engine/__main__.py", "config/settings.py"):
        _put(root / name, b"# stub")
    return root


def _cli(repo: Path, *args: str) -> str:
    return subprocess.run(
        [sys.executable, "-B", "-S", "scripts/build_ai_engine_bundle.py", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout


def _values(arguments: list[str], option: str) -> set[str]:
    return {arguments[i + 1] for i, arg in enumerate(arguments) if arg == option}


@pytest.mark.parametrize("internal", [False, True])
def test_plan_only_changes_dependencies_and_cache_identity(repo: Path, internal: bool) -> None:
    args = ["--plan-only", "--output-dir", "dist", "--work-dir", "work"]
    if internal:
        args += ["--enable-internal-oral-adenoma", "--enable-internal-paired-gnn"]
    _put(repo / "outputs/other/deploy_bundle/predict.py")
    light = json.loads(_cli(repo, *args))
    _put(repo / DEPLOY / "predict.py", b"raise AssertionError('do not execute')")
    research = json.loads(_cli(repo, *args))
    assert light["runtime_profile"] == verifier.LIGHTWEIGHT_RUNTIME
    assert research["runtime_profile"] == verifier.PHASE15_RUNTIME
    assert light["input_sha256"] != research["input_sha256"]
    assert light["features"] == research["features"] == {
        "enable_internal_oral_adenoma": internal, "enable_internal_paired_gnn": internal,
    }
    entries = builder.load_artifact_entries(repo, repo / verifier.ARTIFACT_MANIFEST, **light["features"])
    assert light["artifact_count"] == research["artifact_count"] == (12 if internal else 9)
    assert light["arguments"] == builder.build_pyinstaller_arguments(repo, repo / "dist", repo / "work", entries)
    assert not IMPORTS.intersection(_values(light["arguments"], "--hidden-import"))
    assert {"torch", "scipy", "sympy"} <= _values(light["arguments"], "--exclude-module")
    plan = research["arguments"]
    assert IMPORTS <= _values(plan, "--hidden-import")
    excluded = _values(plan, "--exclude-module")
    assert not {"torch", "scipy", "sympy", "threadpoolctl"}.intersection(excluded)
    assert {"outputs", "deploy_bundle", "experiments", "research", "training", "torch_geometric",
            "src.temporal_topology_bridge", "sklearn", "xgboost"} <= excluded
    assert not {"--collect-all", "--collect-submodules", "--collect-data", "--add-binary"}.intersection(plan)
    assert _values(plan, "--paths") == {str(repo)}
    assert _values(plan, "--add-data") == {
        f"{entry['source']}{os.pathsep}{entry['destination']}" for entry in entries
    }
    _put(repo / DEPLOY / "predict.py", b"# different external content")
    assert json.loads(_cli(repo, *args)) == research
    assert not (repo / "dist").exists() and not (repo / "work").exists()


def test_inventory_requires_the_desktop_cpu_wheel_only_for_research(monkeypatch) -> None:
    version = "2.8.0+cu126"

    def fake_inventory(names):
        return {
            "direct_distributions": names, "missing_distributions": [],
            "packages": [{"name": "torch", "version": version}],
        }

    monkeypatch.setattr(inventory, "build_inventory", fake_inventory)
    assert builder.runtime_inventory()["direct_distributions"] == builder.RUNTIME_DISTRIBUTIONS
    with pytest.raises(RuntimeError, match="CPU torch"):
        builder.runtime_inventory(runtime_profile=verifier.PHASE15_RUNTIME)
    version = "2.8.0+cpu"
    research = builder.runtime_inventory(runtime_profile=verifier.PHASE15_RUNTIME)
    assert set(research["direct_distributions"]) == set(builder.RUNTIME_DISTRIBUTIONS) | {
        "torch", "scipy", "threadpoolctl",
    }


def _cache(repo: Path, name: str, *runtime_files: str) -> Path:
    _, record = verifier.bundle_inputs(repo, repo / verifier.ARTIFACT_MANIFEST)
    cache = repo.parent / name
    _put(cache / "goa-ai-engine.exe")
    _put(cache / "python-dependencies.json", b"{}")
    _put(cache / "ai-engine-artifacts.json", json.dumps(record).encode())
    for entry in record["entries"]:
        _put(cache / "_internal" / entry["source"], b"{}")
    for relative in runtime_files:
        _put(cache / "_internal" / relative)
    write_manifest(cache, cache / "runtime-integrity.json", cache / "ai-engine-artifacts.json")
    return cache


def test_verify_cli_detects_profile_and_accepts_windows_hook_layout(repo: Path) -> None:
    light = _cache(repo, "light engine")
    assert "verified" in _cli(repo, "--verify-bundle", str(light))
    _put(repo / DEPLOY / "SHA256SUMS")
    with pytest.raises(ValueError):
        verifier.verify_bundle(repo, light)
    research = _cache(
        repo, "local engine", CPU_DLL, "torch/__init__.py",
        "scipy/sparse/_sparsetools.pyd", "scipy.libs/libscipy_openblas-123.dll",
    )
    assert "verified" in _cli(repo, "--verify-bundle", str(research))
    with pytest.raises(ValueError, match="torch_cpu.dll"):
        verifier.verify_bundle(repo, _cache(repo, "incomplete", "torch/lib/torch.dll"))


def test_lightweight_checkout_does_not_trust_profile_from_research_cache(repo: Path) -> None:
    light = shutil.copytree(repo, repo.parent / "no external package")
    _put(repo / DEPLOY / "SHA256SUMS")
    cache = _cache(repo, "research engine", CPU_DLL)
    verifier.verify_bundle(repo, cache)
    with pytest.raises(ValueError, match="Unexpected"):
        verifier.verify_bundle(light, cache)


@pytest.mark.parametrize("name", [CPU_DLL, "scipy/special/_ufuncs.pyd", "scipy.libs/blas.dll"])
def test_lightweight_layout_still_rejects_research_dependencies(repo: Path, name: str) -> None:
    with pytest.raises(ValueError, match="Unexpected"):
        verifier.verify_bundle(repo, _cache(repo, "light", name))


@pytest.mark.parametrize("name", [
    "outputs/phase15_outer_final/axes.json", "Deploy_Bundle/predict.py",
    "torch/experiments/example.py", "models/fold/anchor.npz", "other/residual.NPZ", "torch/model.pt",
])
def test_rehashed_engine_and_staged_release_reject_external_files(repo: Path, name: str) -> None:
    _put(repo / DEPLOY / "metadata.json", b"{}")
    cache = _cache(repo, "engine", CPU_DLL, name)
    with pytest.raises(ValueError, match="Unexpected"):
        verifier.verify_bundle(repo, cache)
    staged = repo.parent / "release"
    _put(staged / name)
    with pytest.raises(ValueError, match="outside the desktop release"):
        release.verify_release(staged)
