from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from scripts import build_desktop_web as web
from scripts import verify_desktop_release as release
from scripts.generate_release_manifest import write_manifest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/build_windows_desktop.ps1"
SHELL = shutil.which("pwsh") or shutil.which("powershell")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _refresh(root: Path) -> None:
    write_manifest(root, root / "release-integrity.json", root / "version-manifest.json")


@pytest.fixture
def staged(tmp_path: Path, monkeypatch) -> Path:
    """Small, inert test files only. Never invoke npm, PyInstaller or dotnet."""
    root = tmp_path / "release"
    monkeypatch.setattr(web, "WEB_MODEL_BACKEND", "ac_icam_v8")
    web.build_desktop_web(
        tmp_path / "web", internal_oral_adenoma_enabled=False, internal_paired_gnn_enabled=True,
    )
    shutil.copytree(tmp_path / "web", root / "WebUI")
    for name in release.REQUIRED:
        path = root / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"stub")
    for name in ("Assets/AppIcon.ico", "Assets/AppIcon.png", "version-manifest.json"):
        shutil.copyfile(release.PROJECT / name, root / name)
    flags = {"enable_internal_oral_adenoma": False, "enable_internal_paired_gnn": True}
    _write_json(root / "desktop-settings.json", {**flags, "allow_development_engine_fallback": False})
    _write_json(root / "Runtime/Engine/ai-engine-artifacts.json", {"features": flags})
    _refresh(root)
    return root


def test_version_sources_and_web_directory(monkeypatch, tmp_path: Path) -> None:
    versions = release.check_versions()
    assert versions["application"] == "0.5.0"
    assert versions["ai_engine"] == "0.1.0"
    project = ET.parse(release.PROJECT / "GutOralAxis.Desktop.csproj")
    directory = project.find("./PropertyGroup/WebUIDirectory")
    assert directory is not None and directory.text.endswith("/frontend/dist")
    assert directory.get("Condition") == "'$(WebUIDirectory)' == ''"
    assert project.find(".//Content[@Include='$(WebUIDirectory)/**/*']") is not None
    monkeypatch.setattr(release, "ROOT", tmp_path)
    _write_json(tmp_path / "package.json", {"version": "0.0.0"})
    with pytest.raises(ValueError, match="frontend"):
        release.check_versions()


def test_published_settings_match_web_and_engine(staged: Path) -> None:
    release.verify_release(staged, web_dir=staged.parent / "web", enable_internal_paired_gnn=True)
    with pytest.raises(ValueError, match="enable_internal_paired_gnn"):
        release.verify_release(staged)


@pytest.mark.parametrize(("name", "change", "reason"), [
    ("desktop-settings.json", {"allow_development_engine_fallback": True}, "fallback"),
    ("version-manifest.json", {"application": "0.4.0"}, "version manifest"),
    ("WebUI/manifest.json", {"frontend_version": "old"}, "WebUI manifest"),
    ("WebUI/manifest.json", {"web_model_backend": "legacy_cox"}, "WebUI manifest"),
    ("WebUI/manifest.json", {"internal_paired_gnn_enabled": False}, "WebUI feature"),
    ("Runtime/Engine/ai-engine-artifacts.json", {"features": {}}, "Engine feature"),
])
def test_regenerated_manifest_cannot_hide_drift(staged: Path, name: str, change: dict, reason: str) -> None:
    path = staged / name
    _write_json(path, {**json.loads(path.read_bytes()), **change})
    _refresh(staged)
    with pytest.raises(ValueError, match=reason):
        release.verify_release(staged, enable_internal_paired_gnn=True)


@pytest.mark.parametrize(("name", "reason"), [
    ("App.xbf", "empty release resource"), ("Assets/AppIcon.png", "icon"),
    ("WebUI/assets/app.js", "asset integrity"), ("unlisted.dll", "Release integrity"),
])
def test_real_file_changes_are_detected(staged: Path, name: str, reason: str) -> None:
    (staged / name).write_bytes(b"" if name == "App.xbf" else b"changed")
    with pytest.raises(ValueError, match=reason):
        release.verify_release(staged, enable_internal_paired_gnn=True)


def test_stale_dist_cannot_substitute_for_isolated_web(staged: Path) -> None:
    _write_json(staged.parent / "web/manifest.json", {"unexpected": True})
    with pytest.raises(ValueError, match="isolated WebUI"):
        release.verify_release(staged, web_dir=staged.parent / "web", enable_internal_paired_gnn=True)


@pytest.mark.parametrize("case", ["ok", "same-size", "missing", "extra", "escape"])
def test_zip_entries_are_verified_without_extraction(staged: Path, case: str) -> None:
    archive = staged.parent / "fixture.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as output:
        for path in staged.rglob("*"):
            if not path.is_file():
                continue
            name = path.relative_to(staged).as_posix()
            if case == "missing" and name == "release-integrity.json":
                continue
            data = path.read_bytes()
            if case == "same-size" and name == "GutOralAxis.Desktop.exe":
                data = b"edit"
            output.writestr(name, data)
        if case in ("extra", "escape"):
            output.writestr("extra.txt" if case == "extra" else "../unsafe", b"unexpected")
    if case == "ok":
        release.verify_release(staged, archive=archive, enable_internal_paired_gnn=True)
    else:
        with pytest.raises(ValueError, match="ZIP"):
            release.verify_release(staged, archive=archive, enable_internal_paired_gnn=True)


@pytest.mark.skipif(not SHELL, reason="PowerShell unavailable")
@pytest.mark.parametrize("stage", ["fresh", "cached", "smoke"])
def test_powershell_flags_fail_fast_and_restore_environment(tmp_path: Path, stage: str) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(SCRIPT, scripts / SCRIPT.name)
    project = tmp_path / "desktop/src/GutOralAxis.Desktop"
    project.mkdir(parents=True)
    shutil.copyfile(release.PROJECT / "version-manifest.json", project / "version-manifest.json")
    (tmp_path / "cached engine").mkdir()
    (tmp_path / "cached engine/probe.txt").write_bytes(b"inert")
    (scripts / "smoke_windows_desktop.ps1").write_text(
        'param([string]$ApplicationDirectory, [int]$TimeoutSeconds)\n'
        'if ($TimeoutSeconds -ne 420) { throw "unexpected timeout" }\n'
        """'{"status":"failed","process_exit_code":1}'\n""",
        encoding="utf-8",
    )
    # Only stubs run, with no native build tool on PATH.
    probe = r"""
$ErrorActionPreference = 'Stop'
$env:PATH = ''
$smokeFailure = SIMULATE_SMOKE
$env:GOA_MODEL_BACKEND = 'old'
$env:GOA_ENABLE_INTERNAL_ORAL_ADENOMA = '1'
$env:GOA_ENABLE_INTERNAL_PAIRED_GNN = '0'
$env:GOA_DESKTOP_ENGINE_ROOT = 'outside'
$env:PYINSTALLER_CONFIG_DIR = 'original'
function npm.cmd {
    Write-Output "npm $args"
    $global:LASTEXITCODE = 0
}
function dotnet {
    if (-not $smokeFailure) { throw 'unexpected dotnet call' }
    Write-Output "dotnet $args"
    $global:LASTEXITCODE = 0
}
function MockPython {
    if ($env:GOA_MODEL_BACKEND -ne 'ac_icam_v8' -or $env:GOA_DESKTOP_ENGINE_ROOT) { throw 'bad isolation' }
    if ($env:GOA_ENABLE_INTERNAL_ORAL_ADENOMA -ne [string][int]$smokeFailure -or $env:GOA_ENABLE_INTERNAL_PAIRED_GNN -ne '1') {
        throw 'bad feature environment'
    }
    Write-Output "python $args"
    $global:LASTEXITCODE = [int](-not $smokeFailure -and $args -contains 'scripts/build_ai_engine_bundle.py')
}
try {
    & ./scripts/build_windows_desktop.ps1 -Python MockPython -EnableInternalPairedGnn CACHE_ARGS
    throw 'missing failure'
} catch {
    if ($_.Exception.Message -notin @('Cached AI Engine verification failed.', 'Standalone AI Engine build failed.',
                                    'Packaged desktop smoke test failed.')) {
        throw
    }
    Write-Output $_.Exception.Message
}
if ($env:GOA_MODEL_BACKEND -ne 'old' -or $env:GOA_DESKTOP_ENGINE_ROOT -ne 'outside' -or
    $env:GOA_ENABLE_INTERNAL_ORAL_ADENOMA -ne '1' -or $env:GOA_ENABLE_INTERNAL_PAIRED_GNN -ne '0' -or
    $env:PYINSTALLER_CONFIG_DIR -ne 'original') { throw 'environment not restored' }
# The mock deliberately left LASTEXITCODE nonzero. Only the expected exception gets here.
exit 0
"""
    arguments = "" if stage == "fresh" else "-AiEngineBundle 'cached engine'"
    if stage == "smoke":
        arguments += " -EnableInternalOralAdenoma -RunSmoke"
    probe = probe.replace("CACHE_ARGS", arguments).replace("SIMULATE_SMOKE", "$true" if stage == "smoke" else "$false")
    result = subprocess.run(
        [SHELL, "-NoProfile", "-NonInteractive", "-Command", probe],
        cwd=tmp_path, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    engines = [line for line in result.stdout.splitlines() if "build_ai_engine_bundle.py" in line]
    assert len(engines) == (2 if stage == "smoke" else 1)
    for engine in engines:
        assert ("--verify-bundle" in engine) == (stage != "fresh")
        assert "--enable-internal-paired-gnn" in engine
        assert ("--enable-internal-oral-adenoma" in engine) == (stage == "smoke")
    if stage == "smoke":
        assert "Packaged desktop smoke test failed." in result.stdout
        assert "dotnet publish" in result.stdout and "-p:WebUIDirectory=" in result.stdout
        settings, = tmp_path.glob("artifacts/windows/CTM-Desktop-*-win-x64-*/desktop-settings.json")
        assert json.loads(settings.read_text(encoding="utf-8-sig")) == {
            "enable_internal_oral_adenoma": True, "enable_internal_paired_gnn": True,
            "allow_development_engine_fallback": False,
        }
        assert (settings.parent / "Runtime/Engine/probe.txt").read_bytes() == b"inert"
        assert not list(tmp_path.rglob("*.zip*"))
        return
    if stage == "cached":
        assert "Cached AI Engine verification failed." in result.stdout
        assert "npm run" not in result.stdout
    else:
        assert "Standalone AI Engine build failed." in result.stdout
        assert "npm run test:frontend" in result.stdout and "npm run build" in result.stdout
        assert "--disable-internal-oral-adenoma --enable-internal-paired-gnn" in result.stdout
    assert not (tmp_path / "artifacts").exists()


def test_published_engine_and_smoke_are_checked_before_zip() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    assert "-p:WebUIDirectory=$webDirectory" in script
    verify = script.index("--verify-bundle $engineDestination @featureArguments")
    smoke = script.index("-TimeoutSeconds 420")
    assert verify < smoke < script.index("$smoke.status") < script.index("::CreateFromDirectory")
    assert script.index("::CreateFromDirectory") < script.index("--zip $pendingArchive") < script.index("::Move(")
