"""Saved radial model prediction with CPU SCC: python -m deepxtb.predict_cli."""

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
    parser.add_argument(
        "--nn-device", default="cpu",
        help="explicit NN device: cpu (default), cuda, or cuda:N; no fallback",
    )
    parser.add_argument(
        "--forces", action="store_true", help="request strict total forces"
    )
    parser.add_argument(
        "--force-mode", choices=("native", "finite_difference"), default="native",
        help="force forward mode; both retain complete-SCC parameter stencils",
    )
    parser.add_argument("--finite-difference-step", type=float, default=1e-4)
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
        nn_device=args.nn_device,
        request_forces=args.forces,
        force_mode=args.force_mode,
        finite_difference_step=args.finite_difference_step,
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
