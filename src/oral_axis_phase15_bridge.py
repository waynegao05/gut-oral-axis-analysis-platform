"""Read-only Phase 15 research adapter shared by Flask and the desktop AI engine."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from threading import RLock
from types import ModuleType

import numpy as np

from config.settings import EXTERNAL_MODEL_DIR, PROJECT_ROOT
from .oral_axis_tables import MAX_SAMPLES, OralAxisInputError, PanelAxes, parse_measurements

MAX_REQUEST_BYTES = 16 * 1024 * 1024
MODEL_RELEASE = "phase15-oral-research"
BOUNDARY = (
    "Phase 15 横断面与外层留折研究接口：票数与标准化边界距离仅用于研究队列相对风险排序，"
    "不代表个体患癌概率或临床筛查/诊断结论；多部位同管混合口腔拭子仍需独立临床队列验证。"
)
NOT_READY = "本地研究推理包未就绪"
BUNDLE_RELATIVE = Path("outputs/phase15_outer_final/deploy_bundle")
# Pin the approved executable sources and axis metadata, not a caller-supplied package.
MANIFEST_SHA256 = "006944520bbc69114799e6fd675f85f0d56dacb077db6dd5b523c8995dfc5ea9"
MODULES = ("neural", "anchor_predict", "oral_features", "paired_predict", "portable", "predict")


class OralAxisUnavailable(RuntimeError):
    pass


def _bundle_dir():
    if EXTERNAL_MODEL_DIR is not None:
        return EXTERNAL_MODEL_DIR / "deploy_bundle"
    if getattr(sys, "frozen", False):
        engine = Path(sys.executable).resolve().parent
        app = engine.parent.parent if engine.parent.name.casefold() == "runtime" else engine
        local = app / BUNDLE_RELATIVE
        # A checkout build lives at artifacts/windows/<build>. Never copy the
        # research bundle into redistributable artifacts or search the user's cwd.
        if not local.exists() and app.parent.parts[-2:] == ("artifacts", "windows"):
            checkout = app.parents[2]
            if (checkout / "enhanced_app.py").is_file() and (checkout / BUNDLE_RELATIVE).is_dir():
                return checkout / BUNDLE_RELATIVE
        return local
    return PROJECT_ROOT / BUNDLE_RELATIVE


def _verified_sources(root):
    manifest = (root / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise OralAxisUnavailable("本地研究推理包版本不匹配，请恢复 Phase 15 冻结包。")
    hashes = {name: value for value, name in (s.split("  ", 1) for s in manifest.decode().splitlines())}
    sources = {}
    for name in ("axes.json", "metadata.json", *(module + ".py" for module in MODULES)):
        content = (root / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != hashes[name]:
            raise OralAxisUnavailable("研究面板或推理文件校验失败，请恢复完整冻结包。")
        sources[name] = content
    return sources


class _FrozenSource(SourceFileLoader):
    """Compile only verified bytes. Never read or create a pyc in the sealed directory."""

    def __init__(self, name, path, source):
        super().__init__(name, str(path))
        self.source = source

    def get_code(self, fullname):
        return self.source_to_code(self.source, self.path)


def _predictor(root, sources):
    # The standalone package uses relative imports. No writable directory on sys.path.
    namespace = "_goa_frozen_phase15"
    package = ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    for module in MODULES:
        path = root / (module + ".py")
        name = f"{namespace}.{module}"
        loader = _FrozenSource(name, path, sources[path.name])
        spec = importlib.util.spec_from_file_location(name, path, loader=loader)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        setattr(package, module, mod)
        loader.exec_module(mod)
    # Predictor checks both parameter hashes for each of the 25 members once.
    return package.predict.Predictor(root)


def _synthetic_stat(seed):
    rng = np.random.default_rng(seed)
    # Independent numeric fixtures, no subject data or predicted labels as inputs.
    shared = rng.gamma(.18, 1, 140)
    shared[shared < .01] = 0
    fine = rng.gamma(.015, 1, 3827)
    fine[fine < .01] = 0
    return np.round(shared / shared.sum() * .94, 8), np.round(fine / fine.sum() * .85, 8)


def _examples(axes):
    def stat(seed):
        genus = np.zeros(axes.widths["genus"])
        shared, fine = _synthetic_stat(seed)
        genus[axes.common["stat_columns"]] = shared
        return {"genus": genus.tolist(), "fine": fine.tolist()}

    def example(key, label, **payload):
        return {"id": key, "label": label,
                "payload": dict(payload, sample_id="demo-" + key, synthetic=True, example_id=key)}

    native = np.zeros(axes.widths["native"])
    z = axes.groups["Z"]
    native[:z:7] = 1.
    native /= native.sum()
    y = np.zeros(len(axes.local["Y"]), dtype=int)
    y[::53] = 7
    return [
        example("stat_low", "STAT 低风险对照", **stat(4)),
        example("stat_high", "STAT 高风险警示", **stat(134)),
        example("native", "原生拭子 OTU", strict140=_synthetic_stat(8)[0].tolist(),
                native=native.tolist(), available=(np.arange(len(native)) < z).tolist()),
        example("paired", "口腔与粪便配对", **stat(54), site="Y", same_subject=True,
                local=np.roll(y, 54).tolist(), stool_genus=stat(154)["genus"],
                stool_local=np.roll(y, 63).tolist()),
    ]


def _summarize(axes, index, values, strict):
    counts = {}
    for name, matrix in values.items():
        if name in ("site", "available"):
            continue
        row = matrix[index]
        measured = int(values["available"][index].sum()) if name == "native" else len(row)
        counts[name] = dict(measured=measured, total=len(row), detected=int(np.count_nonzero(row)))
    common = strict[index]
    top = [{"genus": axes.common["genera"][int(j)], "abundance": float(common[j])}
           for j in np.argsort(-common, kind="stable")[:8] if common[j] > 0]
    coverage = dict(strict_detected=int(np.count_nonzero(common)), strict_total=len(common),
                    panels=counts, **{key: sum(c[key] for c in counts.values())
                                     for key in ("measured", "detected", "total")})
    return coverage, top


class OralAxisBridge:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder is not None else _bundle_dir()
        self._lock = RLock()
        self._axes = None
        self._model = None

    def _present(self):
        return (self.folder / "models").is_dir() and (self.folder / "SHA256SUMS").is_file()

    def schema(self):
        ready = False
        message = NOT_READY
        if self._present():
            try:
                self._panels()
                ready = True
                message = "研究推理包已就绪"
            except OralAxisUnavailable as exc:
                message = str(exc)
        return {
            "available": ready, "message": message,
            "model_release": MODEL_RELEASE, "folds": 25, "majority": 13,
            "max_request_bytes": MAX_REQUEST_BYTES, "max_samples": MAX_SAMPLES,
            "boundary": BOUNDARY, "formats": ["json", "csv", "tsv"],
            "modes": {
                "stat": {"genus": 1777, "fine": 3827, "optional_local": {
                    "C": 8413, "U": 13751, "X": 10987, "Y": 25128}},
                "native": {"strict140": 140, "native": 4287, "available": 4287, "Z": 2181, "W": 2106},
                "paired": {"site": "Y", "genus": 1777, "fine": 3827, "local": 25128,
                           "stool_genus": 1777, "stool_local": 25128, "same_subject": True},
            },
        }

    def _panels(self):
        with self._lock:
            if not self._present():
                raise OralAxisUnavailable(NOT_READY)
            if self._axes is None:
                try:
                    self._sources = _verified_sources(self.folder)
                    folds = json.loads(self._sources.pop("metadata.json"))["folds"]
                    for fold in folds:
                        directory = self.folder / "models" / f"{fold['seed']}_{fold['fold']}"
                        if not all((directory / name).is_file() for name in ("anchor.npz", "residual.npz")):
                            raise OralAxisUnavailable(NOT_READY)
                    self._axes = PanelAxes(json.loads(self._sources.pop("axes.json")))
                except OSError as exc:
                    raise OralAxisUnavailable(NOT_READY) from exc
            return self._axes

    def examples(self):
        axes = self._panels()
        source = axes.axes
        # One ID list per axis. Share it between samples and the two sides of Y.
        feature_ids = {
            "genus": source["stat_genus"], "fine": source["stat_fine"],
            "strict140": axes.common["genera"], "local": source["local"]["Y"],
            "native": [f"{k}:{v}" for k in source["native_order"] for v in source["native"][k]],
        }
        return {"examples": _examples(axes), "feature_ids": feature_ids,
                "model_release": MODEL_RELEASE, "boundary": BOUNDARY}

    def _predict(self, values):
        with self._lock:
            try:
                import torch
                if self._model is None:
                    self._model = _predictor(self.folder, self._sources)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                raise OralAxisUnavailable(
                    "本地研究推理包未就绪，请检查冻结文件和 PyTorch、SciPy 运行依赖。"
                ) from exc
            threads = torch.get_num_threads()
            try:
                if threads != 1:
                    torch.set_num_threads(1)
                return self._model.predict(**values)
            finally:
                if threads != 1:
                    torch.set_num_threads(threads)

    def analyze(self, payload):
        axes = self._panels()
        mode, ids, values, strict, synthetic = parse_measurements(axes, payload)
        predictions = self._predict(values)
        samples = []
        for i, sample_id in enumerate(ids):
            coverage, top = _summarize(axes, i, values, strict)
            models = {name: {field: vector[i] for field, vector in scores.items()}
                      for name, scores in predictions.items()}
            samples.append(dict(sample_id=sample_id, models=models, coverage=coverage, top_genera=top))
        return {"oral_axis_result": dict(
            model_release=MODEL_RELEASE, manifest_sha256=MANIFEST_SHA256, folds=25, majority=13,
            mode=mode, site=values.get("site"), synthetic=synthetic, samples=samples, boundary=BOUNDARY,
        )}


_BRIDGE = OralAxisBridge()


def get_oral_axis_bridge():
    return _BRIDGE
