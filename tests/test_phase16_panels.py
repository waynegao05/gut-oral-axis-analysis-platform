"""Exercise panel alignment and rejection without needing the optional research weights."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.oral_axis_phase15_bridge import NOT_READY, OralAxisBridge, OralAxisUnavailable
from src.oral_axis_tables import OralAxisInputError, PanelAxes, parse_measurements


@pytest.fixture
def axes():
    return PanelAxes({
        "stat_genus": [6, 7, 12, 14, 15, 16], "stat_fine": [9, 8],
        "strict140": {"tax_ids": [6, 12], "genera": ["Abiotrophia", "Prevotella"], "stat_columns": [0, 2]},
        "native_order": ["Z", "W"], "native": {"Z": ["OTU1", "OTU2"], "W": ["OTU1"]},
        "local": {key: [key + "_a", key + "_b"] for key in "CUXY"},
    })


STAT = {"genus": [.2, .1, .3, 0, 0, 0], "fine": [.4, .5]}
NATIVE = {"strict140": [.2, .1], "native": [1, 0, 0], "available": [True, True, False]}
PAIR = dict(STAT, site="Y", local=[0, 8], stool_genus=STAT["genus"], stool_local=[3, 0])


def test_two_columns_raw_counts_and_taxon_names_align_per_panel(axes):
    tables = [
        {"name": "genus.csv", "content": "\ufefftaxon,count\n7,1\nAbiotrophia,4\n12,3\n14,0\n16,0\n15,0\n"},
        {"name": "fine.tsv", "content": "feature_id\tabundance\n8\t0.5\n9\t0.4\n"},
    ]
    mode, ids, inputs, strict, synthetic = parse_measurements(axes, {"files": tables})
    assert (mode, ids, synthetic) == ("stat", ["sample-1"], False)
    np.testing.assert_equal(inputs["genus"], [[.5, .125, .375, 0, 0, 0]])
    np.testing.assert_equal(inputs["fine"], [STAT["fine"]])
    np.testing.assert_equal(strict, [[.5, .375]])


def test_row_matrix_and_feature_matrix_have_identical_values(axes):
    rows = "sample_id\tgenus:6\t7\t12\t14\t15\t16\tfine:9\tfine:8\nA\t.2\t.1\t.3\t0\t0\t0\t.4\t.5\nB\t.1\t0\t.2\t0\t0\t0\t.3\t.4"
    columns = "feature_id,A,B\n9,.4,.3\n8,.5,.4\n16,0,0\n15,0,0\n14,0,0\n12,.3,.2\n7,.1,0\n6,.2,.1"
    a = parse_measurements(axes, {"format": "tsv", "content": rows})
    b = parse_measurements(axes, {"format": "csv", "content": columns})
    assert a[1] == b[1] == ["A", "B"]
    for key in ("genus", "fine"):
        np.testing.assert_equal(a[2][key], b[2][key])
    np.testing.assert_equal(a[3], [[.2, .3], [.1, .2]])


@pytest.mark.parametrize("site", list("CUXY"))
def test_local_counts_survive_keyed_json_and_reject_wrong_site(axes, site):
    record = {**STAT, "site": site, "local": {site + "_b": 11, site + "_a": 4}}
    data = parse_measurements(axes, {"content": json.dumps(record), "format": "json"})[2]
    np.testing.assert_equal(data["local"], [[4, 11]])
    assert data["site"] == site
    with pytest.raises(OralAxisInputError, match="未匹配"):
        parse_measurements(axes, {**record, "site": "X" if site == "Y" else "Y"})


def test_native_uses_measurement_not_detection_and_common_fraction_not_closed(axes):
    w = {"native": {"W:OTU1": 40, "Z:OTU1": 0, "Z:OTU2": 0},
         "available": {"W:OTU1": 1, "Z:OTU1": 0, "Z:OTU2": 0},
         "strict140": {"Prevotella": 4, "Abiotrophia": 8}, "units": "count"}
    mode, _, data, common, _ = parse_measurements(axes, w)
    assert mode == "native"
    np.testing.assert_equal(common, [[.2, .1]])
    np.testing.assert_equal(data["native"], [[0, 0, 1]])
    np.testing.assert_equal(data["available"], [[False, False, True]])
    assert parse_measurements(axes, NATIVE)[2]["available"][0, 1]


def test_pairs_require_an_explicit_match_and_do_not_include_a_clinical_record(axes):
    valid = dict(PAIR, sample_ids=["Q"], stool_sample_ids=["Q"])
    assert parse_measurements(axes, valid)[0] == "paired"
    assert parse_measurements(axes, dict(PAIR, same_subject=True))[0] == "paired"
    with pytest.raises(OralAxisInputError, match="顺序"):
        parse_measurements(axes, dict(valid, same_subject=True, stool_sample_ids=["R"]))
    with pytest.raises(OralAxisInputError, match="编号及行序"):
        parse_measurements(axes, {"files": [
            {"name": "genus.csv", "content": "sample_id,6,7,12,14,15,16\nA,1,0,0,0,0,0"},
            {"name": "fine.csv", "content": "sample_id,8,9\nB,1,0"},
        ]})


@pytest.mark.parametrize(("change", "message"), [
    ({"microbes": {"Prevotella": .2}}, "五项"),
    ({"oral_microbiome": {"taxa": []}, "demographics": {}}, "临床 JSON"),
    (dict(NATIVE, strict140=[0, .2]), "五项"),
    (dict(STAT, genus=[0, 0, .3, 0, 0, 0]), "五项"),
    ({"format": "csv", "content": "taxon,abundance\nPrevotella,0.1"}, "五项"),
    (dict(STAT, fine=[-.2, .4]), "负数"),
    (dict(STAT, fine=[.5, .6]), "总量"),
    (dict(STAT, fine=[float("inf"), 0]), "非有限"),
    (dict(STAT, fine=[None, 0]), "非数值"),
    (dict(STAT, fine=[0, 0]), "总量"),
    (dict(STAT, local=[1.2, 0], site="X"), "整数"),
    (dict(STAT, fine=[.8]), "2 列"),
    (dict(STAT, strict140=[.2, .5]), "不一致"),
    (dict(STAT, clinical={"age": 50}), "病理"),
    (dict(STAT, sample_ids=["Q", "Q"]), "样本编号"),
    (dict(STAT, genus=[STAT["genus"]] * 33), "32"),
    (dict(NATIVE, available=[1, 0, 0]), "掩码"),
    (dict(NATIVE, available=[0, 0, 1]), "未测"),
    (dict(NATIVE, available=[1, 1, 2]), "掩码"),
    (dict(NATIVE, strict140=[3, 1], units="count"), "总量不得超过"),
    (PAIR, "同一人"),
    (dict(PAIR, site="C"), "双输入"),
    ({"format": "json", "content": '{"genus":{"6":1,"6":2}}'}, "重复"),
    ({"format": "csv", "content": "feature_id,count\n6,3\nAbiotrophia,2\n9,4"}, "重复"),
    ({"format": "tsv", "content": "feature_id\tcount\n6\tNaN"}, "非有限"),
])
def test_bad_input_does_not_reach_model(axes, change, message):
    with pytest.raises(OralAxisInputError, match=message):
        parse_measurements(axes, change)


def test_missing_bundle_never_requires_torch_or_loads_model(tmp_path):
    bridge = OralAxisBridge(tmp_path / "not-installed")
    assert not bridge.schema()["available"]
    with pytest.raises(OralAxisUnavailable, match=NOT_READY):
        bridge.analyze(STAT)
    assert bridge._model is None
