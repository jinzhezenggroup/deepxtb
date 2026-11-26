"""Saved radial CPU bundle energy prediction: python -m deepxtb.predict_cli."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prediction import ROUTES, run_prediction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--library", required=True, help="explicit supported CPU library"
    )
    parser.add_argument(
        "--output", required=True, help="new JSONL path; refuses overwrite"
    )
    parser.add_argument(
        "--partition", choices=("all", "train", "validation", "test"), default="all"
    )
    parser.add_argument(
        "--splits", help="optional JSON split override; otherwise manifest metadata"
    )
    parser.add_argument(
        "--calibration", help="initial_calibration.json from energy training"
    )
    args = parser.parse_args(argv)
    splits = None if args.splits is None else json.loads(Path(args.splits).read_text())
    records = run_prediction(
        bundle_path=args.bundle,
        manifest=args.manifest,
        library_path=args.library,
        output=args.output,
        partition=args.partition,
        splits=splits,
        calibration_path=args.calibration,
    )
    failed = sum(
        record["predictions"][r]["status"] != "success"
        for record in records
        for r in ROUTES
    )
    print(
        json.dumps(
            {"frames": len(records), "failed_routes": failed, "output": args.output}
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
