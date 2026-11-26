"""Offline energy evaluation: python -m deepxtb.eval_cli (no native solve)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prediction import (
    canonical_hash,
    dataset_identity,
    evaluate_predictions,
    read_predictions,
    select_frames,
)
from .reference_data import load_reference_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument(
        "--output", required=True, help="new report JSON; refuses overwrite"
    )
    parser.add_argument(
        "--partition", choices=("all", "train", "validation", "test"), default="test"
    )
    parser.add_argument("--splits")
    args = parser.parse_args(argv)
    dataset = load_reference_dataset(args.manifest)
    splits = None if args.splits is None else json.loads(Path(args.splits).read_text())
    frames, resolved = select_frames(dataset, partition=args.partition, splits=splits)
    report = evaluate_predictions(
        frames,
        read_predictions(args.predictions),
        dataset=dataset,
        splits=resolved,
        expected_provenance={
            **dataset_identity(args.manifest),
            "partition": args.partition,
            "split_sha256": canonical_hash(resolved),
        },
    )
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"complete_coverage": report["complete_coverage"], "output": args.output}
        )
    )
    return 0 if report["complete_coverage"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
