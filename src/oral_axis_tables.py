"""Phase 15 file adapters: place measured values on frozen axes; never impute missing IDs."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import PurePath

import numpy as np


class OralAxisInputError(ValueError):
    """Safe to display to the person uploading a panel."""


FIVE_MARKERS = (
    "五项标志菌不能代替完整测序面板。请上传 STAT 属级和精细特征全表，"
    "或原生拭子 OTU、公共属及测量掩码。可下载合成模板查看格式；临床 JSON 请从右侧入口导入。"
)
MAX_SAMPLES = 32
FRACTIONS = ("genus", "fine", "native", "strict140", "stool_genus")
PANELS = (*FRACTIONS, "available", "local", "stool_local")
MARKERS = {"fusobacterium", "porphyromonas", "prevotella", "streptococcus", "lactobacillus"}
ID_HEADERS = {"taxon", "tax_id", "taxid", "feature", "feature_id", "otu_id", "asv", "菌属", "特征"}
SAMPLE_HEADERS = {"sample_id", "sample", "id", "样本", "样本编号"}
UNITS = {"abundance": "abundance", "relative_abundance": "abundance", "丰度": "abundance",
         "count": "count", "counts": "count", "计数": "count"}


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise OralAxisInputError("JSON 中有重复的字段或特征编号。")
        result[key] = value
    return result


def _json(content):
    try:
        obj = json.loads(content.lstrip("\ufeff"), object_pairs_hook=_unique)
    except OralAxisInputError:
        raise
    except (ValueError, RecursionError) as exc:
        raise OralAxisInputError("无法解析 JSON。请检查引号、逗号和括号。") from exc
    if not isinstance(obj, dict):
        raise OralAxisInputError("请用 JSON 对象提交同一测量模式的一批样本。")
    return obj


def _as_number(cell, line):
    if cell.casefold() in ("true", "false"):
        return cell.casefold() == "true"
    try:
        value = float(cell)
    except (ValueError, OverflowError) as exc:
        raise OralAxisInputError(f"第 {line} 行有空值或非数值。请明确填写实测值。") from exc
    if not math.isfinite(value) or value < 0:
        raise OralAxisInputError(f"第 {line} 行含负数或非有限值。")
    return value


def _table(content, fmt):
    delim = "\t" if fmt == "tsv" else ","
    rows = csv.reader(io.StringIO(content.lstrip("\ufeff"), newline=""), delimiter=delim, strict=True)
    head = [s.strip() for s in next(rows, ())]
    if len(head) < 2 or not all(head[1:]) or len(set(head)) != len(head):
        raise OralAxisInputError("表头缺失、重复或分隔符不匹配，请使用 CSV 或 TSV。")
    first = head[0].casefold()
    features_first = first in ID_HEADERS
    unit = UNITS.get(head[1].casefold()) if features_first and len(head) == 2 else None
    if features_first and not unit and len(head) - 1 > MAX_SAMPLES:
        raise OralAxisInputError(f"每批最多 {MAX_SAMPLES} 个样本。")
    keys, values = [], []
    for row in rows:
        if not row:
            continue
        if len(row) != len(head) or not row[0].strip():
            raise OralAxisInputError(f"第 {rows.line_num} 行缺少编号或列数与表头不同。")
        keys.append(row[0].strip())
        values.append([_as_number(s.strip(), rows.line_num) for s in row[1:]])
        if not features_first and len(keys) > MAX_SAMPLES:
            raise OralAxisInputError(f"每批最多 {MAX_SAMPLES} 个样本。")
    if not keys or len(set(keys)) != len(keys):
        raise OralAxisInputError("表中没有数据，或存在重复的样本或特征编号。")
    if features_first:
        return keys, ["sample-1"] if unit else head[1:], zip(*values), unit
    if first not in SAMPLE_HEADERS and first:
        raise OralAxisInputError("首列请用 taxon / feature_id（特征按行）或 sample_id（样本按行）。")
    return head[1:], keys, values, None


class PanelAxes:
    def __init__(self, axes):
        self.axes = axes
        self.common = axes["strict140"]
        self.groups = {k: len(axes["native"][k]) for k in axes["native_order"]}
        self.widths = {
            "genus": len(axes["stat_genus"]), "fine": len(axes["stat_fine"]),
            "strict140": len(self.common["genera"]), "native": sum(self.groups.values()),
        }
        self.widths.update(stool_genus=self.widths["genus"], available=self.widths["native"])
        self.lookup = {}
        for key in ("genus", "fine"):
            self.lookup[key] = {str(v): i for i, v in enumerate(axes["stat_" + key])}
        self.lookup["strict140"] = {str(v): i for i, v in enumerate(self.common["tax_ids"])}
        for i, name in enumerate(self.common["genera"]):
            self.lookup["strict140"][name.casefold()] = i
            self.lookup["genus"][name.casefold()] = self.common["stat_columns"][i]
        self.lookup["stool_genus"] = self.lookup["genus"]
        self.marker_columns = [self.lookup["genus"][name] for name in MARKERS if name in self.lookup["genus"]]
        self.marker_strict = [i for i, name in enumerate(self.common["genera"]) if name.casefold() in MARKERS]
        # The two native panels share some OTU names. Never collapse them by suffix.
        native = [f"{k}:{v}".casefold() for k in axes["native_order"] for v in axes["native"][k]]
        self.lookup["available"] = self.lookup["native"] = {v: i for i, v in enumerate(native)}
        self.local = {k: {v.casefold(): i for i, v in enumerate(vs)} for k, vs in axes["local"].items()}

    def widths_for(self, site):
        if site is None:
            return self.widths
        if not isinstance(site, str) or site not in self.local:
            raise OralAxisInputError("局部计数需要指定来源面板 site：C、U、X 或 Y。")
        return dict(self.widths, local=len(self.local[site]), stool_local=len(self.local[site]))

    def _resolve(self, feature, default, site):
        name = feature.strip().casefold()
        prefix, sep, rest = name.partition(":")
        if sep and prefix in PANELS:
            key, name = prefix, rest
        elif default:
            key = default
        elif name in self.lookup["genus"]:
            key = "genus"
        elif name in self.lookup["fine"]:
            key = "fine"
        elif name in self.lookup["native"]:
            key = "native"
        else:
            raise OralAxisInputError("未知特征。请按 axes.json 使用 STAT 分类 ID 或带面板前缀的特征编号。")
        if key in ("local", "stool_local"):
            if site not in self.local:
                raise OralAxisInputError("局部计数表必须指定 site，不同面板的 ASV 不能混用。")
            index = self.local[site].get(name)
        else:
            index = self.lookup[key].get(name)
        if index is None:
            hint = "，OTU 需带 Z: 或 W: 前缀" if key in ("native", "available") else ""
            raise OralAxisInputError(f"{key} 中有未匹配的特征编号，请核对 axes.json{hint}。")
        return key, index

    def _align(self, features, default, site):
        if len(features) <= 5 and (default == "genus" or (not default and any(
                name.casefold().split(":")[-1] in MARKERS for name in features))):
            raise OralAxisInputError(FIVE_MARKERS)
        widths = self.widths_for(site)
        columns = {}
        for position, feature in enumerate(features):
            key, index = self._resolve(feature, default, site)
            mapping = columns.setdefault(key, {})
            if index in mapping:
                raise OralAxisInputError(f"{key} 有重复特征，可能同时使用了分类编号与名称。")
            mapping[index] = position
        for key, mapping in columns.items():
            if len(mapping) != widths[key]:
                raise OralAxisInputError(f"{key} 仅匹配 {len(mapping)} / {widths[key]} 列，请提交完整面板，不能补零。")
        return {key: [mapping[i] for i in range(len(mapping))] for key, mapping in columns.items()}

    def _read_tables(self, files, settings):
        data, units, ids = {}, {}, None
        self.widths_for(settings.get("site"))
        for file in files:
            name = PurePath(file["name"].lower())
            fmt = name.suffix[1:]
            if fmt not in ("csv", "tsv"):
                raise OralAxisInputError("请提交一个 JSON，或同一次测量的 CSV / TSV 表格。")
            default = name.stem if name.stem in PANELS else None
            try:
                features, samples, rows, unit = _table(file["content"], fmt)
            except csv.Error as exc:
                raise OralAxisInputError("表格解析失败，请检查引号与分隔符。") from exc
            if ids is not None and samples != ids:
                raise OralAxisInputError("各表的样本编号及行序必须完全一致。")
            ids = samples
            columns = self._align(features, default, settings.get("site"))
            if data.keys() & columns.keys():
                raise OralAxisInputError("多个文件包含同一面板，请勿重复上传。")
            block = list(rows)
            for key, order in columns.items():
                data[key] = [[row[i] for i in order] for row in block]
                if key in FRACTIONS:
                    units[key] = unit or settings.get("units", "auto")
        return dict(settings, **data, sample_ids=ids, units=units)

    def unpack(self, payload):
        if not isinstance(payload, dict):
            raise OralAxisInputError("请提交 JSON 对象或完整面板文件。")
        if "files" in payload or "content" in payload:
            if set(payload) - {"files", "content", "format", "site", "same_subject", "units", "synthetic"}:
                raise OralAxisInputError("上传文件时请勿同时填写测量数组或其他字段。")
            files = payload.get("files")
            if "content" in payload:
                if files is not None or not isinstance(payload.get("format"), str):
                    raise OralAxisInputError("请指定唯一的 JSON、CSV 或 TSV 文件格式。")
                files = [{"name": "panel." + payload["format"], "content": payload["content"]}]
            if not isinstance(files, list) or not 1 <= len(files) <= len(PANELS) or any(
                not isinstance(f, dict) or not isinstance(f.get("name"), str)
                or not isinstance(f.get("content"), str) for f in files
            ):
                raise OralAxisInputError("请选择同一批次的有效面板文件。")
            if len(files) == 1 and files[0]["name"].lower().endswith(".json"):
                payload = _json(files[0]["content"])
            else:
                settings = {k: v for k, v in payload.items() if k not in ("files", "content", "format")}
                payload = self._read_tables(files, settings)
        data = dict(payload)
        self.widths_for(data.get("site"))
        for key in PANELS:
            if isinstance(data.get(key), dict):
                row = data[key]
                mapping = self._align(list(row), key, data.get("site"))
                if set(mapping) != {key}:
                    raise OralAxisInputError(f"{key} 中混入了其他面板。")
                values = list(row.values())
                data[key] = [values[i] for i in mapping[key]]
        return data


def _matrix(key, raw, width, unit, depths):
    if not isinstance(raw, list) or not raw:
        raise OralAxisInputError(f"{key} 必须是非空测量数组。")
    rows = raw if isinstance(raw[0], list) else [raw]
    if len(rows) > MAX_SAMPLES:
        raise OralAxisInputError(f"每批最多 {MAX_SAMPLES} 个样本。")
    for row in rows:
        if not isinstance(row, list) or len(row) != width:
            if key == "genus" and isinstance(row, list) and len(row) <= 5:
                raise OralAxisInputError(FIVE_MARKERS)
            raise OralAxisInputError(f"{key} 每行必须有 {width} 列，请按完整模板填写。")
        if any(type(v) not in (int, float) and not (key == "available" and isinstance(v, bool))
               for v in row):
            raise OralAxisInputError(f"{key} 有非数值或空值。")
    try:
        a = np.asarray(rows, dtype=np.float64)
    except (ValueError, OverflowError) as exc:
        raise OralAxisInputError(f"{key} 含无法处理的数字。") from exc
    if not np.isfinite(a).all() or (a < 0).any():
        raise OralAxisInputError(f"{key} 含负数或非有限值。")
    if key == "available":
        if not np.isin(a, (0, 1)).all():
            raise OralAxisInputError("available 掩码只能使用 0 / 1 或 false / true。")
        return a.astype(bool)
    if (a > 2**53 - 1).any():
        raise OralAxisInputError(f"{key} 的数值超出可精确处理的范围。")
    total = a.sum(axis=1, keepdims=True)
    if (total <= 0).any() or (total > 2**53 - 1).any():
        raise OralAxisInputError(f"{key} 的总量必须为正，且不能超出有效范围。")
    if key not in FRACTIONS:
        unit = "count"
    if unit == "auto":
        unit = "count" if (total > 1.00001).all() and (a == np.floor(a)).all() else "abundance"
    if unit == "count":
        if not (a == np.floor(a)).all():
            raise OralAxisInputError(f"{key} 的原始计数必须为非负整数。")
        # The common genera are a subset of the assay, not a separate library.
        if key == "strict140":
            depth = depths.get("native" if "native" in depths else "genus")
            if depth is None or total.shape != depth.shape or (total > depth).any():
                raise OralAxisInputError("公共属计数需对应完整 OTU 或属计数表，总量不得超过该表；也可直接提供相对丰度。")
            return a / depth
        if key in ("native", "genus"):
            depths[key] = total
        return a / total if key in FRACTIONS else a
    if unit != "abundance" or (total > 1.00001).any():
        raise OralAxisInputError(f"{key} 相对丰度总量不得超过 1；原始计数请指定 count。")
    return a


def parse_measurements(axes, payload):
    data = axes.unpack(payload)
    if {"microbes", "microbiome", "oral_microbiome", "microbial_abundance"} & data.keys() or any(
            str(k).casefold() in MARKERS for k in data):
        raise OralAxisInputError(FIVE_MARKERS)
    panels = data.keys() & set(PANELS)
    extra = data.keys() - panels - {
        "site", "sample_id", "sample_ids", "stool_sample_ids", "units", "same_subject",
        "synthetic", "example_id",
    }
    if extra:
        raise OralAxisInputError("请只提交测序面板和样本编号，不要加入病理、用药或其他字段。")
    site = data.get("site")
    widths = axes.widths_for(site)
    if "native" in panels or "available" in panels:
        mode = "native"
        if panels != {"strict140", "native", "available"} or site:
            raise OralAxisInputError("原生拭子需同时提供 strict140、native 和 available，不可混用 STAT 或局部表。")
    else:
        if not {"genus", "fine"} <= panels:
            raise OralAxisInputError(FIVE_MARKERS)
        if ("local" in panels) != bool(site):
            raise OralAxisInputError("局部计数 local 和来源 site 必须同时提供。")
        mode = "paired" if {"stool_genus", "stool_local"} & panels else "stat"
        if mode == "paired" and (site != "Y" or not {"stool_genus", "stool_local"} <= panels):
            raise OralAxisInputError("双输入需 Y 口腔全表、local、同人 stool_genus 和 stool_local。")
    units = data.get("units", "abundance")
    if isinstance(units, dict) and units.keys() - panels:
        raise OralAxisInputError("units 只能为本次提交的面板声明单位。")
    values, depths = {}, {}
    for key in PANELS:
        if key in panels:
            unit = units.get(key, "abundance") if isinstance(units, dict) else units
            values[key] = _matrix(key, data[key], widths[key], unit, depths)
    sizes = {len(v) for v in values.values()}
    if len(sizes) != 1:
        raise OralAxisInputError("所有面板的样本数必须相同。")
    n = sizes.pop()
    if "sample_ids" in data and "sample_id" in data:
        raise OralAxisInputError("请只使用 sample_id 或 sample_ids。")
    ids = data.get("sample_ids", [data["sample_id"]] if "sample_id" in data else
                   [f"sample-{i+1}" for i in range(n)])
    if not isinstance(ids, list) or len(ids) != n or not all(
            isinstance(x, str) and x.strip() and x.isprintable() and len(x) <= 100 for x in ids) or len(set(ids)) != n:
        raise OralAxisInputError("样本编号必须是非空、不重复的短文本，且与样本数一致。")
    if mode == "paired":
        paired_ids = data.get("stool_sample_ids")
        if paired_ids is not None and paired_ids != ids:
            raise OralAxisInputError("粪便与口腔样本编号或顺序不一致，无法同人配对。")
        matched = paired_ids == ids and bool({"sample_id", "sample_ids"} & data.keys())
        if data.get("same_subject", matched) is not True:
            raise OralAxisInputError("请确认口腔和粪便来自同一人并逐行对应，设置 same_subject 为 true。")
    elif "same_subject" in data or "stool_sample_ids" in data:
        raise OralAxisInputError("提交配对信息时请一并提供 Y 口腔和粪便面板。")
    if mode == "native":
        mask = values["available"]
        split = axes.groups["Z"]
        if not (((mask[:, :split].all(1) & ~mask[:, split:].any(1))
                 | (~mask[:, :split].any(1) & mask[:, split:].all(1))).all()):
            raise OralAxisInputError("掩码必须按实测平台标记完整 Z 或 W 区段，不能用非零丰度代替测量掩码。")
        if values["native"][~mask].any():
            raise OralAxisInputError("未测 OTU 槽位必须为 0 且 available 为 false。")
        strict = values["strict140"]
        if (np.count_nonzero(strict, axis=1) == np.count_nonzero(strict[:, axes.marker_strict], axis=1)).any():
            raise OralAxisInputError(FIVE_MARKERS)
    else:
        genus = values["genus"]
        only_markers = np.count_nonzero(genus, axis=1) == np.count_nonzero(genus[:, axes.marker_columns], axis=1)
        if only_markers.any():
            raise OralAxisInputError(FIVE_MARKERS)
        strict = values["genus"][:, axes.common["stat_columns"]]
        if "strict140" in values and not np.array_equal(strict, values["strict140"]):
            raise OralAxisInputError("strict140 与 STAT 公共属丰度不一致，无需再次归一化。")
        if (strict.sum(1) <= 0).any():
            raise OralAxisInputError("未检出任何公共属，请确认 STAT 属级面板的列序与测量质量。")
        values.pop("strict140", None)
        if site:
            values["site"] = site
    if not isinstance(data.get("synthetic", False), bool):
        raise OralAxisInputError("synthetic 必须为 true 或 false。")
    synthetic = data.get("synthetic", False) or "example_id" in data
    return mode, ids, values, strict, synthetic
