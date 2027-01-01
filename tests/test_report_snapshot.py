from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from ai_engine.schemas.requests import OralAdenomaRequest
from src.export_utils import export_report
from src.pipeline import run_pipeline
from src.validators import validate_payload


@pytest.mark.parametrize("value", [True, False, "12", float("inf"), float("nan")])
def test_oral_request_does_not_silently_convert_types(value):
    with pytest.raises(ValidationError):
        OralAdenomaRequest(sample_type="buccal_swab", oral_abundances={"demo": value})


def test_prevent_ambiguous_names_and_fractional_age():
    valid, errors = validate_payload({
        "microbes": {"Test": .1, " test ": .2}, "clinical": {"age": 23.4}, "metabolites": {},
    })
    assert not valid
    assert len(errors) == 2


def test_snapshot_survives_changes_to_reused_request_and_has_no_extra_notes(tmp_path: Path):
    payload = {
        "clinical": {"age": 28, "sex": "Female"},
        "microbes": {"Prevotella": 0.2},
        "metabolites": {},
        "metadata": {"task": "pharmacy", "sample_id": "A", "drug_allergies": ["test"], "chief_complaint": "private"},
    }
    a = run_pipeline(payload)
    payload["clinical"]["age"] = 40
    payload["metadata"]["sample_id"] = "B"
    payload["metadata"]["drug_allergies"].clear()
    b = run_pipeline(payload)
    assert UUID(a["analysis_id"]) != UUID(b["analysis_id"])
    assert a["input_snapshot"]["clinical"]["age"] == 28
    assert a["input_snapshot"]["metadata"] == {"task": "pharmacy", "sample_id": "A", "drug_allergies": ["test"]}
    assert b["input_snapshot"]["metadata"]["sample_id"] == "B"
    path_a = Path(export_report(a, str(tmp_path)))
    path_b = Path(export_report(b, str(tmp_path)))
    assert path_a != path_b
    for path, report in ((path_a, a), (path_b, b)):
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["analysis_id"] == report["analysis_id"]
        assert saved["input_snapshot"] == report["input_snapshot"]
