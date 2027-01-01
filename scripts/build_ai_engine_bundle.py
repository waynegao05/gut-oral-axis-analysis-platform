from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if __package__:
    from scripts.generate_release_manifest import write_manifest
    from scripts.verify_desktop_bundle import (
        ARTIFACT_MANIFEST, LIGHTWEIGHT_RUNTIME, PHASE15_RUNTIME, ArtifactEntry,
        bundle_inputs, check_artifacts, check_layout, load_artifact_entries, verify_bundle,
    )
else:
    from generate_release_manifest import write_manifest
    from verify_desktop_bundle import (
        ARTIFACT_MANIFEST, LIGHTWEIGHT_RUNTIME, PHASE15_RUNTIME, ArtifactEntry,
        bundle_inputs, check_artifacts, check_layout, load_artifact_entries, verify_bundle,
    )


# Uvicorn selects these implementations by import string, unlike the static V8 imports.
HIDDEN_IMPORTS = (
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
)

RUNTIME_DISTRIBUTIONS = ("fastapi", "uvicorn", "pydantic", "numpy", "networkx", "pandas")

# The external predictor is invisible to PyInstaller. Its imports activate the
# standard torch and scipy hooks, including their Windows DLL collection.
PHASE15_HIDDEN_IMPORTS = (
    "torch", "torch.nn", "torch.nn.functional",
    "scipy.sparse", "scipy.optimize", "scipy.special", "threadpoolctl",
)
PHASE15_DISTRIBUTIONS = ("torch", "scipy", "threadpoolctl")

EXCLUDED_MODULES = (
    "archive",
    "legacy",
    "legacy_web_backends",
    "outputs",
    "deploy_bundle",
    "research",
    "experiments",
    "training",
    "src.temporal_topology_bridge",
    "torch",
    "torch_geometric",
    "torchvision",
    "xgboost",
    "sklearn",
    "scipy",
    "sympy",
    "threadpoolctl",
    "pyarrow",
    "numba",
    "flask",
    "yaml",
    "matplotlib",
    "IPython",
    "notebook",
    "jupyter",
    "jupyterlab",
    "streamlit",
    "tkinter",
    "_tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
)


def runtime_inventory(*, runtime_profile: str = LIGHTWEIGHT_RUNTIME) -> dict:
    if __package__:
        from scripts.generate_python_dependency_inventory import build_inventory
    else:
        from generate_python_dependency_inventory import build_inventory

    distributions = RUNTIME_DISTRIBUTIONS
    if runtime_profile == PHASE15_RUNTIME:
        distributions += PHASE15_DISTRIBUTIONS
    inventory = build_inventory(distributions)
    if inventory["missing_distributions"]:
        missing = ", ".join(inventory["missing_distributions"])
        raise RuntimeError(f"Runtime dependency inventory is incomplete: {missing}")
    if runtime_profile == PHASE15_RUNTIME and not any(
        package["name"].lower() == "torch" and package["version"].endswith("+cpu")
        for package in inventory["packages"]
    ):
        raise RuntimeError("Use the CPU torch wheel from requirements-desktop-build.txt for Phase 15.")
    return inventory


def build_pyinstaller_arguments(
    repository_root: Path,
    output_root: Path,
    work_root: Path,
    artifact_entries: list[ArtifactEntry],
    *,
    runtime_profile: str = LIGHTWEIGHT_RUNTIME,
    external_models: bool = False,
) -> list[str]:
    arguments = [
        str(repository_root / "ai_engine" / "__main__.py"),
        "--name",
        "goa-ai-engine",
        "--onedir",
        "--contents-directory",
        "_internal",
        "--console",
        "--noupx",
        "--distpath",
        str(output_root),
        "--workpath",
        str(work_root / "work"),
        "--specpath",
        str(work_root / "spec"),
        "--paths",
        str(repository_root),
    ]
    excluded = EXCLUDED_MODULES
    hidden = HIDDEN_IMPORTS
    if external_models or runtime_profile == PHASE15_RUNTIME:
        # SymPy is a transitive dependency of the CPU torch wheel.
        excluded = tuple(name for name in excluded if name not in (*PHASE15_DISTRIBUTIONS, "sympy"))
        hidden += PHASE15_HIDDEN_IMPORTS
    for module in excluded:
        arguments.extend(["--exclude-module", module])
    gates = check_artifacts(repository_root, artifact_entries, external_models=external_models)
    if "enable_internal_oral_adenoma" not in gates:
        arguments.extend(["--exclude-module", "src.oral_adenoma_bridge"])
    if "enable_internal_paired_gnn" not in gates:
        arguments.extend(["--exclude-module", "src.paired_gnn_bridge"])
    for module in hidden:
        arguments.extend(["--hidden-import", module])
    for entry in artifact_entries:
        arguments.extend(
            [
                "--add-data",
                f"{entry['source']}{os.pathsep}{entry['destination']}",
            ]
        )
    return arguments


def build_bundle(
    repository_root: Path,
    output_root: Path,
    work_root: Path,
    artifact_manifest: Path,
    *,
    plan_only: bool = False,
    enable_internal_oral_adenoma: bool = False,
    enable_internal_paired_gnn: bool = False,
    external_models: bool = False,
) -> Path:
    repository_root = repository_root.resolve()
    output_root = output_root.resolve()
    work_root = work_root.resolve()
    artifact_manifest = artifact_manifest.resolve()
    bundle_root = output_root / "goa-ai-engine"
    if os.path.lexists(bundle_root):
        raise FileExistsError(
            f"AI Engine bundle already exists; choose a new output directory: {bundle_root}"
        )

    entries, record = bundle_inputs(
        repository_root, artifact_manifest, external_models=external_models,
        enable_internal_oral_adenoma=enable_internal_oral_adenoma,
        enable_internal_paired_gnn=enable_internal_paired_gnn,
    )
    features = record["features"]
    profile = record["runtime_profile"]
    arguments = build_pyinstaller_arguments(
        repository_root, output_root, work_root, entries, runtime_profile=profile,
        external_models=external_models,
    )
    if plan_only:
        print(json.dumps({
            "arguments": arguments, "artifact_count": len(entries),
            "features": features, "runtime_profile": profile, "input_sha256": record["input_sha256"],
        }, indent=2))
        return bundle_root

    for path in (work_root / "spec" / "goa-ai-engine.spec", work_root / "work" / "goa-ai-engine"):
        if os.path.lexists(path):
            raise FileExistsError(f"Choose a fresh AI Engine work directory: {path}")
    if os.name != "nt":
        raise RuntimeError("The Windows AI Engine bundle must be built on Windows.")
    try:
        import PyInstaller.__main__
    except ImportError as error:
        raise RuntimeError(
            "PyInstaller is not installed. Install requirements-desktop-build.txt first."
        ) from error

    inventory = runtime_inventory(runtime_profile=profile)
    output_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    PyInstaller.__main__.run(arguments)
    executable = bundle_root / "goa-ai-engine.exe"
    if bundle_root.resolve() != bundle_root or not executable.is_file():
        raise RuntimeError(f"PyInstaller did not produce the expected executable: {executable}")

    integrity = bundle_root / "runtime-integrity.json"
    if os.path.lexists(integrity):
        raise FileExistsError(f"Refusing to overwrite an existing engine manifest: {integrity}")
    for name, data in (("ai-engine-artifacts.json", record), ("python-dependencies.json", inventory)):
        with (bundle_root / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    check_layout(bundle_root, record)
    write_manifest(bundle_root, integrity, bundle_root / "ai-engine-artifacts.json")
    verify_bundle(repository_root, bundle_root, artifact_manifest, **features)
    return bundle_root


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build or verify a Windows AI Engine bundle.", allow_abbrev=False)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument(
        "--artifact-manifest",
        type=Path,
        default=repository_root / ARTIFACT_MANIFEST,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--verify-bundle", type=Path, metavar="DIR", help="Check an existing engine without building.")
    parser.add_argument("--enable-internal-oral-adenoma", action="store_true")
    parser.add_argument("--enable-internal-paired-gnn", action="store_true")
    parser.add_argument("--external-models", action="store_true",
                        help="Omit all trained models and include the Phase 15 CPU runtime.")
    args = parser.parse_args()
    features = {
        "enable_internal_oral_adenoma": args.enable_internal_oral_adenoma,
        "enable_internal_paired_gnn": args.enable_internal_paired_gnn,
        "external_models": args.external_models,
    }
    try:
        if args.verify_bundle is not None:
            if args.output_dir or args.work_dir:
                parser.error("--verify-bundle does not take --output-dir or --work-dir")
            verify_bundle(repository_root, args.verify_bundle, args.artifact_manifest, **features)
            print(f"AI Engine bundle verified: {args.verify_bundle}")
            return
        if not args.output_dir or not args.work_dir:
            parser.error("--output-dir and --work-dir are required to build or plan")
        bundle = build_bundle(
            repository_root, args.output_dir, args.work_dir, args.artifact_manifest,
            plan_only=args.plan_only, **features,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if not args.plan_only:
        print(f"Standalone AI Engine written to {bundle}")


if __name__ == "__main__":
    main()
