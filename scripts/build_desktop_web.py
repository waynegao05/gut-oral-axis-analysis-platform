from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import (
    AC_ICAM_V8_RELEASE_NAME,
    APP_NAME,
    ENABLE_INTERNAL_ORAL_ADENOMA,
    ENABLE_INTERNAL_PAIRED_GNN,
    RESEARCH_MODEL_RELEASE_NAME,
    TEMPORAL_TOPOLOGY_RELEASE_NAME,
    WEB_MODEL_BACKEND,
)


DEFAULT_OUTPUT = ROOT / "frontend" / "dist"

# 桌面 GUI 与浏览器 WebUI 共用同一份 HTML 与 JS，但刻意使用不同的视觉语言：
# - static/app.desktop.css : Windows 11 Fluent Design，供 WebView2 桌面外壳使用
# - static/app.css         : 浏览器端 WebUI 自身的视觉风格
# 两份样式表的类名契约完全一致，因此可以直接互换。缺少桌面样式表时回退到 Web 样式表，
# 保证构建不会因为样式文件缺失而中断。
DESKTOP_STYLESHEET_NAME = "app.desktop.css"
WEB_STYLESHEET_NAME = "app.css"


@dataclass(frozen=True)
class DesktopWebBuild:
    output_directory: Path
    index_file: Path
    manifest_file: Path
    stylesheet_source: Path


def resolve_stylesheet_source(root: Path = ROOT) -> Path:
    """返回打包进桌面 WebUI 的样式表：优先 Fluent 桌面样式，缺失时回退 Web 样式。"""
    desktop_stylesheet = root / "static" / DESKTOP_STYLESHEET_NAME
    if desktop_stylesheet.is_file():
        return desktop_stylesheet
    return root / "static" / WEB_STYLESHEET_NAME


def _active_release_name() -> str:
    return {
        "ac_icam_v8": AC_ICAM_V8_RELEASE_NAME,
        "temporal_topology": TEMPORAL_TOPOLOGY_RELEASE_NAME,
        "legacy_cox": RESEARCH_MODEL_RELEASE_NAME,
    }.get(WEB_MODEL_BACKEND, WEB_MODEL_BACKEND)


def _asset_url(_: str, *, filename: str) -> str:
    mappings = {
        "app.css": "assets/app.css",
        "oral-axis.css": "assets/oral-axis.css",
        "generated/app.js": "assets/app.js",
    }
    try:
        return mappings[filename]
    except KeyError as exc:
        raise ValueError(f"Desktop WebUI does not allow unknown asset: {filename}") from exc


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build_desktop_web(
    output_directory: Path = DEFAULT_OUTPUT,
    *,
    app_name: str = APP_NAME,
    model_release: str | None = None,
    internal_oral_adenoma_enabled: bool = ENABLE_INTERNAL_ORAL_ADENOMA,
    internal_paired_gnn_enabled: bool = ENABLE_INTERNAL_PAIRED_GNN,
    stylesheet_source: Path | None = None,
) -> DesktopWebBuild:
    template_file = ROOT / "templates" / "index.html"
    frontend_version = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["version"]
    if not isinstance(frontend_version, str) or not frontend_version.strip():
        raise ValueError("package.json must declare a frontend version.")
    css_source = stylesheet_source or resolve_stylesheet_source()
    javascript_source = ROOT / "static" / "generated" / "app.js"
    axis_source = ROOT / "static" / "oral-axis.css"
    for source in (template_file, css_source, axis_source, javascript_source):
        if not source.is_file():
            raise FileNotFoundError(f"Required WebUI source is missing: {source}")

    output_directory = output_directory.resolve()
    assets_directory = output_directory / "assets"
    assets_directory.mkdir(parents=True, exist_ok=True)

    environment = Environment(
        loader=FileSystemLoader(str(template_file.parent)),
        autoescape=select_autoescape(("html",)),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
    )
    environment.globals["url_for"] = _asset_url
    rendered = environment.get_template(template_file.name).render(
        app_name=app_name,
        model_release=model_release or _active_release_name(),
        web_model_backend=WEB_MODEL_BACKEND,
        internal_oral_adenoma_enabled=internal_oral_adenoma_enabled,
        internal_paired_gnn_enabled=internal_paired_gnn_enabled,
    )
    if "{{" in rendered or "{%" in rendered or "{#" in rendered:
        raise RuntimeError("Desktop HTML still contains unresolved Jinja syntax.")

    index_file = output_directory / "index.html"
    css_target = assets_directory / "app.css"
    axis_target = assets_directory / "oral-axis.css"
    javascript_target = assets_directory / "app.js"
    index_file.write_text(rendered, encoding="utf-8", newline="\n")
    shutil.copyfile(css_source, css_target)
    shutil.copyfile(axis_source, axis_target)
    shutil.copyfile(javascript_source, javascript_target)

    manifest = {
        "schema_version": 1,
        "application_name": app_name,
        "frontend_version": frontend_version,
        "model_release": model_release or _active_release_name(),
        "web_model_backend": WEB_MODEL_BACKEND,
        "internal_oral_adenoma_enabled": internal_oral_adenoma_enabled,
        "internal_paired_gnn_enabled": internal_paired_gnn_enabled,
        "stylesheet_source": css_source.name,
        "entrypoint": "index.html",
        "files": {
            "index.html": _digest(index_file),
            "assets/app.css": _digest(css_target),
            "assets/oral-axis.css": _digest(axis_target),
            "assets/app.js": _digest(javascript_target),
        },
    }
    manifest_file = output_directory / "manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return DesktopWebBuild(output_directory, index_file, manifest_file, css_source)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the existing WebUI as offline WebView2 assets.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--app-name", default=APP_NAME)
    parser.add_argument("--model-release", default=None)
    parser.add_argument(
        "--stylesheet",
        type=Path,
        default=None,
        help=(
            "覆盖打包进桌面 WebUI 的样式表路径；"
            f"默认使用 static/{DESKTOP_STYLESHEET_NAME}，缺失时回退 static/{WEB_STYLESHEET_NAME}。"
        ),
    )
    oral_group = parser.add_mutually_exclusive_group()
    oral_group.add_argument(
        "--enable-internal-oral-adenoma",
        action="store_true",
        dest="oral_enabled",
    )
    oral_group.add_argument(
        "--disable-internal-oral-adenoma",
        action="store_false",
        dest="oral_enabled",
    )
    parser.set_defaults(oral_enabled=ENABLE_INTERNAL_ORAL_ADENOMA)
    paired_group = parser.add_mutually_exclusive_group()
    paired_group.add_argument("--enable-internal-paired-gnn", action="store_true", dest="paired_enabled")
    paired_group.add_argument("--disable-internal-paired-gnn", action="store_false", dest="paired_enabled")
    parser.set_defaults(paired_enabled=ENABLE_INTERNAL_PAIRED_GNN)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_desktop_web(
        args.output_dir,
        app_name=args.app_name,
        model_release=args.model_release,
        internal_oral_adenoma_enabled=args.oral_enabled,
        internal_paired_gnn_enabled=args.paired_enabled,
        stylesheet_source=args.stylesheet,
    )
    print(f"Desktop WebUI written to {result.output_directory}")
    print(f"Desktop stylesheet: {result.stylesheet_source.name}")


if __name__ == "__main__":
    main()
