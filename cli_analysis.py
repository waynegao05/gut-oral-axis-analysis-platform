from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.export_utils import export_report
from src.pipeline import PharmacyUnavailableError, run_pipeline


DEFAULT_PAYLOAD = {
    "metadata": {"task": "pharmacy"},
    "microbes": {
        "Fusobacterium": 0.18,
        "Porphyromonas": 0.15,
        "Prevotella": 0.10,
        "Streptococcus": 0.09,
        "Lactobacillus": 0.02,
    },
    "clinical": {
        "age": 52,
        "sex": "Female",
        "bmi": 24.5,
        "smoking": 1,
        "family_history": 1,
    },
    "metabolites": {
        "bile_acids": 0.8,
        "scfa": 0.3,
        "tryptophan_metabolism": 0.7,
    },
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Raw or canonical JSON (default: medication review example)")
    parser.add_argument("--output-dir", default="outputs", help="Report directory")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig")) if args.input else DEFAULT_PAYLOAD
        report = run_pipeline(payload)
    except (ValueError, OSError, PharmacyUnavailableError) as exc:
        parser.error(str(exc))

    output_path = export_report(report, args.output_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"\nSaved report to: {Path(output_path).resolve()}")


if __name__ == "__main__":
    main()
