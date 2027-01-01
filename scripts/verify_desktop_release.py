"""Read-only consistency checks for the Windows desktop release and portable ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import stat
import sys
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine import AI_ENGINE_VERSION
from config.settings import AC_ICAM_V8_RELEASE_NAME
from scripts.generate_release_manifest import build_manifest, hash_file
from scripts.verify_desktop_bundle import (
    RESTRICTED_DATA_SUFFIXES, _files, engine_features, is_research_payload, verify_bundle,
)


PROJECT = ROOT / "desktop/src/GutOralAxis.Desktop"
WEB_FILES = {"index.html", "assets/app.css", "assets/oral-axis.css", "assets/app.js"}
REQUIRED = {
    "GutOralAxis.Desktop.exe", "GutOralAxis.Desktop.pri", "App.xbf", "MainWindow.xbf",
    "Assets/AppIcon.png", "Assets/AppIcon.ico", "desktop-settings.json", "version-manifest.json",
    "Runtime/Engine/goa-ai-engine.exe", "Runtime/Engine/ai-engine-artifacts.json",
    "Runtime/Engine/python-dependencies.json", "Runtime/Engine/runtime-integrity.json",
    "WebUI/manifest.json", *("WebUI/" + name for name in WEB_FILES),
}
DESKTOP_JSON = {
    "version-manifest.json", "desktop-settings.json", "release-integrity.json", "WebUI/manifest.json",
    "GutOralAxis.Desktop.runtimeconfig.json", "GutOralAxis.Desktop.deps.json", "workloads.json",
}


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def check_versions() -> dict:
    versions = _json(PROJECT / "version-manifest.json")
    project = ET.parse(PROJECT / "GutOralAxis.Desktop.csproj")
    application = project.findtext("./PropertyGroup/Version")
    if not application or project.findtext("./PropertyGroup/InformationalVersion") != application:
        raise ValueError("Inconsistent desktop project version.")
    binary_version = application + ".0"
    identity = ET.parse(PROJECT / "app.manifest").find("{urn:schemas-microsoft-com:asm.v1}assemblyIdentity")
    if identity is None or identity.get("version") != binary_version:
        raise ValueError(f"app.manifest identity must be {binary_version}.")
    for field in ("AssemblyVersion", "FileVersion"):
        if project.findtext(f"./PropertyGroup/{field}") != binary_version:
            raise ValueError(f"{field} must be {binary_version}.")
    expected = {
        "application": application,
        "frontend": _json(ROOT / "package.json").get("version"),
        "ai_engine": AI_ENGINE_VERSION,
        "model": AC_ICAM_V8_RELEASE_NAME,
    }
    for key, value in expected.items():
        if not value or versions.get(key) != value:
            raise ValueError(f"version-manifest.json: {key} must be {value!r}.")
    return versions


def _check_web(root: Path, web_dir: Path | None, versions: dict, features: dict) -> None:
    web = root / "WebUI"
    manifest = _json(web / "manifest.json")
    expected = {
        "schema_version": 1, "entrypoint": "index.html", "web_model_backend": "ac_icam_v8",
        "frontend_version": versions["frontend"], "model_release": versions["model"],
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("WebUI manifest version, entrypoint or backend mismatch.")
    if web_dir and hash_file(web_dir / "manifest.json") != hash_file(web / "manifest.json"):
        raise ValueError("Published WebUI does not match this build's isolated WebUI.")
    if {p.relative_to(web).as_posix() for p in _files(web)} != WEB_FILES | {"manifest.json"}:
        raise ValueError("Unexpected WebUI file set.")
    if manifest.get("files") != {name: hash_file(web / name) for name in WEB_FILES}:
        raise ValueError("WebUI asset integrity mismatch.")
    html = (web / "index.html").read_text(encoding="utf-8")
    for feature in ("oral_adenoma", "paired_gnn"):
        enabled = features[f"enable_internal_{feature}"]
        panel = f'id="{feature.replace("_", "-")}-panel"'
        if manifest.get(f"internal_{feature}_enabled") is not enabled or (panel in html) != enabled:
            raise ValueError(f"WebUI feature mismatch: {feature}")


def _check_zip(archive: Path, manifest: Path, files: list[dict]) -> None:
    remaining = {item["path"]: (item["size"], item["sha256"]) for item in files}
    remaining[manifest.name] = (manifest.stat().st_size, hash_file(manifest))
    with ZipFile(archive) as package:
        for info in package.infolist():
            name = info.filename.replace("\\", "/")
            if (PureWindowsPath(name).anchor or ".." in name.split("/")
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f"Unsafe ZIP entry: {name}")
            if name.endswith("/") and info.file_size == 0:
                continue
            expected = remaining.pop(name, None)
            if not expected or info.file_size != expected[0]:
                raise ValueError(f"Unexpected, duplicate or wrong-sized ZIP entry: {name}")
            with package.open(info) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected[1]:
                    raise ValueError(f"ZIP content mismatch: {name}")
    if remaining:
        raise ValueError(f"Missing ZIP entry: {next(iter(remaining))}")


def verify_release(
    root: Path,
    *,
    web_dir: Path | None = None,
    archive: Path | None = None,
    enable_internal_oral_adenoma: bool = False,
    enable_internal_paired_gnn: bool = False,
    external_models: bool = False,
) -> None:
    features = {
        "enable_internal_oral_adenoma": enable_internal_oral_adenoma,
        "enable_internal_paired_gnn": enable_internal_paired_gnn,
    }
    expected_engine = engine_features(**features, external_models=external_models)
    versions = check_versions()
    # Reject links before reading any manifest or recursively hashing the release.
    files = {}
    for path in _files(root):
        relative = path.relative_to(root)
        name = relative.as_posix()
        if is_research_payload(relative, external_models=external_models):
            raise ValueError(f"Research files must remain outside the desktop release: {relative}")
        if (external_models and relative.suffix.casefold() in RESTRICTED_DATA_SUFFIXES
                and not name.startswith("Runtime/Engine/") and name not in DESKTOP_JSON
                and not (len(relative.parts) == 1 and relative.match("workloads.*.json"))):
            raise ValueError(f"Unexpected data file in external-model release: {relative}")
        files[name] = path
    for name in sorted(REQUIRED):
        if name not in files or not files[name].stat().st_size:
            raise ValueError(f"Missing or empty release resource: {name}")
    for name in ("Assets/AppIcon.ico", "Assets/AppIcon.png"):
        if hash_file(files[name]) != hash_file(PROJECT / name):
            raise ValueError(f"Published icon differs from project: {name}")
    if _json(root / "version-manifest.json") != versions:
        raise ValueError("Published version manifest differs from project.")
    settings = _json(root / "desktop-settings.json")
    if "external_models" in settings:
        raise ValueError("external_models is a build option, not a desktop setting.")
    for key, value in {**features, "allow_development_engine_fallback": False}.items():
        if settings.get(key) is not value:
            raise ValueError(f"Invalid desktop setting: {key}")
    engine = _json(root / "Runtime/Engine/ai-engine-artifacts.json")
    if engine.get("features") != expected_engine:
        raise ValueError("AI Engine feature mismatch.")
    if external_models:
        # Do not trust the staged engine's own declaration that it contains no models.
        verify_bundle(ROOT, root / "Runtime/Engine", **expected_engine)
    _check_web(root, web_dir, versions, features)

    integrity = root / "release-integrity.json"
    recorded = _json(integrity)
    actual = build_manifest(root, integrity, root / "version-manifest.json")
    for key in ("schema_version", "versions", "file_count", "total_bytes", "files"):
        if recorded.get(key) != actual[key]:
            raise ValueError(f"Release integrity mismatch: {key}")
    if archive:
        _check_zip(archive, integrity, actual["files"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--versions-only", action="store_true")
    mode.add_argument("--root", type=Path)
    parser.add_argument("--web-dir", type=Path)
    parser.add_argument("--zip", dest="archive", type=Path)
    parser.add_argument("--enable-internal-oral-adenoma", action="store_true")
    parser.add_argument("--enable-internal-paired-gnn", action="store_true")
    parser.add_argument("--external-models", action="store_true",
                        help="Require a model-free engine, desktop release and portable ZIP.")
    args = vars(parser.parse_args())
    try:
        if args.pop("versions_only"):
            if any(args.values()):
                parser.error("--versions-only does not take release arguments")
            check_versions()
        else:
            verify_release(**args)
    except (OSError, ValueError, BadZipFile, ET.ParseError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
