from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis_input import prepare_analysis_input
from src.clinical_report_builder import build_clinical_report
from src.pharmacy_advice import build_pharmacy_assistance
from src.pipeline import PharmacyUnavailableError, run_prepared_pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw or canonical clinical JSON input")
    parser.add_argument("--output", default="outputs/clinical_report.json", help="Path to final report JSON")
    parser.add_argument("--standardized_output", default="outputs/standardized_input.json", help="Path to standardized model input JSON")
    args = parser.parse_args(argv)

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        prepared = prepare_analysis_input(payload)
        model_report = run_prepared_pipeline(prepared)
    except (ValueError, OSError, PharmacyUnavailableError) as exc:
        parser.error(str(exc))

    standardized = prepared.payload
    pharmacy_advice = build_pharmacy_assistance(model_report, standardized.get("metadata", {}))
    final_report = build_clinical_report(standardized, model_report, pharmacy_advice)
    final_report["patient_summary"]["sex"] = standardized["clinical"].get("sex")
    for key in ("analysis_id", "analyzed_at", "input_snapshot", "inference_contract", "general_risk_result"):
        if key in model_report:
            final_report[key] = model_report[key]

    standardized_json = json.dumps(standardized, indent=2, ensure_ascii=False, allow_nan=False)
    report_json = json.dumps(final_report, indent=2, ensure_ascii=False, allow_nan=False)
    Path(args.standardized_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.standardized_output).write_text(standardized_json, encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(report_json, encoding="utf-8")

    print(report_json)
    print(f"\nStandardized model input saved to: {Path(args.standardized_output).resolve()}")
    print(f"Final report saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
