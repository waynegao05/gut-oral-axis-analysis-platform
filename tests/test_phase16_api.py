from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import enhanced_app


MODULE = "src.oral_axis_phase15_bridge"
LIMIT = 16 * 1024 * 1024
TOKEN = "phase16-local-engine-token-for-tests-only"
AUTH = {"X-GOA-Engine-Token": TOKEN}
SCHEMA = {
    "available": True,
    "message": "研究模型可用。",
    "model_release": "phase15-oral-research",
    "folds": 25,
    "majority": 13,
    "formats": ["json", "csv", "tsv"],
    "max_samples": 32,
    "modes": {"stat": {"genus": 1777, "fine": 3827}},
    "max_request_bytes": LIMIT,
    "boundary": "仅供研究。",
}
EXAMPLES = [
    {"id": "stat_low", "label": "低", "payload": {"genus": [0.1], "fine": [0.2]}},
    {"id": "stat_high", "label": "高", "payload": {
        "site": "X", "genus": [[0.8], [0.9]], "fine": [[0.2], [0.4]], "local": [[1], [2]],
    }},
    {"id": "native", "label": "原始", "payload": {
        "strict140": [0.1] * 140, "native": [0.2], "available": [True],
    }},
    {"id": "paired", "label": "配对", "payload": {
        "site": "Y", "genus": [0.3], "fine": [0.5], "local": [1],
        "stool_genus": [0.4], "stool_local": [2], "same_subject": True,
    }},
]


class InputError(ValueError):
    pass


class Unavailable(RuntimeError):
    pass


def result(mode="stat"):
    names = ["A1", "O", "Oeq", "Oraw", "S"]
    if mode == "paired":
        names.extend(["M", "Moff"])
    vote = {"positive_votes": 13, "mean_margin_sd": 0.125, "positive": True}
    return {"oral_axis_result": {
        "model_release": SCHEMA["model_release"], "folds": 25, "mode": mode,
        "synthetic": True, "boundary": SCHEMA["boundary"],
        "samples": [{
            "sample_id": "样本1", "models": {name: vote for name in names},
            "coverage": {"strict_detected": 1, "strict_total": 140, "measured": 2, "detected": 1},
            "top_genera": [{"genus": "Example", "abundance": 0.2}],
        }],
    }}


@pytest.fixture
def bridge(monkeypatch):
    stub = Mock(spec_set=["schema", "examples", "analyze"])
    stub.schema.return_value = SCHEMA
    stub.examples.return_value = {
        "examples": EXAMPLES, "model_release": SCHEMA["model_release"], "boundary": SCHEMA["boundary"],
    }
    stub.analyze.return_value = result()
    monkeypatch.setitem(sys.modules, MODULE, SimpleNamespace(
        get_oral_axis_bridge=lambda: stub, OralAxisInputError=InputError,
        OralAxisUnavailable=Unavailable, MAX_REQUEST_BYTES=LIMIT,
    ))
    monkeypatch.setattr(enhanced_app, "export_report", lambda _: pytest.fail("Unexpected export"))
    return stub


@pytest.fixture
def engine():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ai_engine.api import create_app

    with TestClient(create_app(engine_token=TOKEN, initialize_on_startup=False)) as client:
        yield client


@pytest.fixture(params=["flask", "fastapi"])
def send(request):
    flask = request.param == "flask"
    client = enhanced_app.app.test_client() if flask else request.getfixturevalue("engine")
    prefix = "/research/oral-axis/" if flask else "/api/v1/oral-axis/"

    def submit(route, data=None, *, status=200, media="application/json", chunked=False):
        method = "POST" if route == "analyze" else "GET"
        if data is not None and not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        if flask:
            overrides = {"wsgi.input_terminated": True, "CONTENT_LENGTH": ""} if chunked else {}
            response = client.open(
                prefix + route, method=method, data=data, content_type=media,
                environ_overrides=overrides,
            )
            assert response.status_code == status
            body = response.get_json()
            assert body.pop("ok") is (status == 200)
            if status != 200:
                return body["errors"][0]
        else:
            response = client.request(
                method, prefix + route, headers={**AUTH, "Content-Type": media},
                content=iter([data[:32], data[32:]]) if chunked else data,
            )
            assert response.status_code == status
            body = response.json()
            assert response.headers["X-Request-ID"] == body.pop("request_id")
            assert response.headers["Cache-Control"] == "no-store"
            assert body.pop("status") == ("success" if status == 200 else "error")
            if status != 200:
                assert body["error_code"] == {
                    400: "INVALID_INPUT", 413: "REQUEST_TOO_LARGE",
                    500: "MODEL_INFERENCE_FAILED", 503: "CAPABILITY_UNAVAILABLE",
                }[status]
                return body["message"]
        return body

    return submit


def test_schema_and_example_round_trip(send, bridge):
    assert send("schema") == SCHEMA
    examples = send("examples")
    assert examples == bridge.examples.return_value
    for example in examples["examples"]:
        mode = example["id"].split("_")[0]
        bridge.analyze.return_value = result(mode)
        assert send("analyze", example["payload"]) == result(mode)
        bridge.analyze.assert_called_with(example["payload"])


@pytest.mark.parametrize("payload", [
    {"format": "json", "content": '{"genus":[1],"fine":[2]}'},
    {"format": "tsv", "content": "样本\t丰度\n一\t1"},
    {"files": [{"name": "示例.csv", "content": "a,b\n1,2"}, {"name": "x.tsv", "content": "a\tb"}]},
])
def test_json_wrappers_are_passed_through(send, bridge, payload):
    assert send("analyze", payload) == result()
    bridge.analyze.assert_called_once_with(payload)


def test_dynamic_feature_keys_and_settings_are_not_filtered(send, bridge):
    payload = {
        "native": {"Z:OTU_001": 0.1, "W:OTU_001": 0.0},
        "available": {"Z:OTU_001": True, "W:OTU_001": False},
        "strict140": {"00123": 0.2, "456": 0.3},
        "sample_ids": ["合成样本-1"],
        "units": {"native": "abundance", "strict140": "abundance"},
        "synthetic": True,
    }
    bridge.analyze.return_value = result("native")
    assert send("analyze", payload) == result("native")
    bridge.analyze.assert_called_once_with(payload)


@pytest.mark.parametrize(("media", "fmt", "separator"), [
    ("text/csv; charset=utf-8", "csv", ","),
    ("text/tab-separated-values", "tsv", "\t"),
])
def test_raw_tables_are_wrapped_not_parsed(send, bridge, media, fmt, separator):
    text = f"样本{separator}丰度\r\n一{separator}0.5\r\n"
    assert send("analyze", text.encode("utf-8-sig"), media=media) == result()
    bridge.analyze.assert_called_once_with({"format": fmt, "content": text})


@pytest.mark.parametrize("chunked", [False, True])
def test_json_size_boundary_counts_bytes(send, bridge, chunked):
    start, end = '{"format":"csv","content":"例'.encode(), b'"}'
    count = LIMIT - len(start) - len(end)
    body = start + b"x" * count + end
    assert send("analyze", body, chunked=chunked) == result()
    assert len(bridge.analyze.call_args.args[0]["content"]) == count + 1
    message = send("analyze", body + b" ", status=413, chunked=chunked)
    assert "16 MiB" in message
    bridge.analyze.assert_called_once()


@pytest.mark.parametrize("data", [
    b"", b"{", b"null", b"[1]", b"\xff", b'{"genus":{"123":0.1,"123":0.2}}',
    b'{"genus":[NaN]}', b'{"fine":[Infinity]}',
])
def test_invalid_http_payload_is_rejected_before_inference(send, bridge, data):
    message = send("analyze", data, status=400)
    assert ("UTF-8" if data == b"\xff" else "JSON") in message
    bridge.analyze.assert_not_called()


def test_public_errors_and_unexpected_failure(send, bridge):
    bridge.analyze.side_effect = InputError("请确认两份样本来自同一人。")
    assert send("analyze", {}, status=400) == "请确认两份样本来自同一人。"
    bridge.analyze.side_effect = Unavailable("研究模型包不可用。")
    assert send("analyze", {}, status=503) == "研究模型包不可用。"
    bridge.analyze.side_effect = RuntimeError("PRIVATE_INTERNAL_PATH")
    assert "PRIVATE_INTERNAL_PATH" not in send("analyze", {}, status=500)


def test_missing_model_and_missing_module(send, bridge, monkeypatch):
    bridge.schema.return_value = {**SCHEMA, "available": False, "message": "未安装模型包。"}
    assert send("schema") == bridge.schema.return_value
    bridge.schema.side_effect = Unavailable("缺少模型包。")
    assert send("schema")["available"] is False
    monkeypatch.setitem(sys.modules, MODULE, None)
    schema = send("schema")
    assert schema["available"] is False
    for key in ("model_release", "folds", "max_request_bytes"):
        assert schema[key] == SCHEMA[key]
    assert schema["boundary"] and schema["message"]
    assert "未安装" in send("examples", status=503)
    assert "未安装" in send("analyze", {}, status=503)


def test_engine_token_protects_all_new_routes(engine, bridge):
    for method, route in (("GET", "schema"), ("GET", "examples"), ("POST", "analyze")):
        response = engine.request(method, "/api/v1/oral-axis/" + route, content=b"{}")
        assert response.status_code == 401
        assert response.json()["error_code"] == "AUTHENTICATION_FAILED"
    assert not bridge.method_calls


def test_methods_are_restricted_on_both_adapters(engine, bridge):
    web = enhanced_app.app.test_client()
    for method, route in (("POST", "schema"), ("POST", "examples"), ("GET", "analyze")):
        assert web.open("/research/oral-axis/" + route, method=method).status_code == 405
        response = engine.request(method, "/api/v1/oral-axis/" + route, headers=AUTH)
        assert response.status_code == 405
    assert not bridge.method_calls


def test_engine_other_routes_keep_original_limit(engine):
    data = b" " * (2 * 1024 * 1024 + 1)
    for path in ("standardize", "analyze", "predict", "paired-gnn/analyze", "oral-adenoma/analyze",
                 "oral-axis/examples", "oral-axis/analyze-extra"):
        response = engine.post("/api/v1/" + path, content=data, headers=AUTH)
        assert response.status_code == 413
        assert response.json()["error_code"] == "REQUEST_TOO_LARGE"


def test_flask_old_paired_route_keeps_flag_and_limit(monkeypatch):
    client = enhanced_app.app.test_client()
    path = "/internal/paired-gnn/analyze"
    monkeypatch.setattr(enhanced_app, "ENABLE_INTERNAL_PAIRED_GNN", False)
    assert client.post(path, json={}).status_code == 404
    monkeypatch.setattr(enhanced_app, "ENABLE_INTERNAL_PAIRED_GNN", True)
    monkeypatch.setitem(sys.modules, "src.paired_gnn_bridge", SimpleNamespace(get_paired_gnn_bridge=object))
    assert client.post(path, data=b" " * (2 * 1024 * 1024 + 1)).status_code == 413


def test_installed_release_synthetic_examples_match_both_adapters(engine, request, monkeypatch):
    release = pytest.importorskip(MODULE).get_oral_axis_bridge()
    schema = release.schema()
    if not schema["available"]:
        pytest.skip("Optional Phase 15 research bundle is not installed")
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    monkeypatch.setattr(enhanced_app, "export_report", lambda _: pytest.fail("Unexpected export"))
    web = enhanced_app.app.test_client()

    def compare(route, payload=None):
        method = "GET" if payload is None else "POST"
        a = web.open("/research/oral-axis/" + route, method=method, json=payload)
        b = engine.request(method, "/api/v1/oral-axis/" + route, headers=AUTH, json=payload)
        assert a.status_code == b.status_code == 200
        left, right = a.get_json(), b.json()
        assert left.pop("ok") is True and right.pop("status") == "success"
        assert right.pop("request_id") == b.headers["X-Request-ID"]
        assert left == right
        return left

    assert compare("schema") == schema
    examples = compare("examples")
    assert examples == release.examples()
    feature_ids = examples["feature_ids"]
    assert {key: len(set(values)) for key, values in feature_ids.items()} == {
        "genus": 1777, "fine": 3827, "strict140": 140, "native": 4287, "local": 25128,
    }
    for request_body in ({"microbes": {"Prevotella": 0.1}}, {"format": "csv", "content": "taxon,count\nFusobacterium,2"}):
        error = web.post("/research/oral-axis/analyze", json=request_body)
        assert error.status_code == 400 and "五项" in error.get_json()["errors"][0]
    predictor = None
    assert {item["id"] for item in examples["examples"]} == {"stat_low", "stat_high", "native", "paired"}
    for item in examples["examples"]:
        payload = item["payload"]
        assert payload["synthetic"] is True
        data = compare("analyze", payload)["oral_axis_result"]
        if predictor is None:
            predictor = release._model
        assert release._model is predictor and predictor is not None
        assert "pharmacy" not in data and "recommendations" not in data
        assert data["model_release"] == schema["model_release"] == "phase15-oral-research"
        assert data["folds"] == 25 and data["boundary"] == schema["boundary"]
        assert data["synthetic"] is True and data["mode"] == item["id"].split("_")[0]
        sample, = data["samples"]
        assert sample["sample_id"] == payload["sample_id"]
        coverage = sample["coverage"]
        assert 0 < coverage["strict_detected"] <= coverage["strict_total"] == 140
        assert 0 < coverage["detected"] <= coverage["measured"]
        assert all(row["genus"] and 0 < row["abundance"] <= 1 for row in sample["top_genera"])
        models = {"A1", "O", "Oeq", "Oraw", "S"}
        if data["mode"] == "paired":
            models.update({"M", "Moff"})
            assert sample["models"]["O"]["positive_votes"] != sample["models"]["M"]["positive_votes"]
        if item["id"].startswith("stat_"):
            assert sample["models"]["O"]["positive"] is (item["id"] == "stat_high")
        assert sample["models"].keys() == models
        for score in sample["models"].values():
            assert 0 <= score["positive_votes"] <= 25 and math.isfinite(score["mean_margin_sd"])
            assert score["positive"] is (score["positive_votes"] >= 13)
