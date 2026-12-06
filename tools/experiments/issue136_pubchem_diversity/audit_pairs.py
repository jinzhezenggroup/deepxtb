"""Audit issue-136 SCC pairs using molecules as the bootstrap units."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, help="directory containing pair-high/low-50x10"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    arms = {}
    for arm in ("high", "low"):
        path = args.root / f"pair-{arm}-50x10"
        summary = json.loads((path / "summary.json").read_text())
        pairs_file = path / "pairs.jsonl"
        rows = [json.loads(line) for line in pairs_file.read_text().splitlines()]
        digest = hashlib.sha256(pairs_file.read_bytes()).hexdigest()
        if digest != summary["pairs_sha256"]:
            raise ValueError(f"{arm}: pair record hash changed")
        if len(rows) != 500 or any(
            row["comparison_status"] != "same_final_state" for row in rows
        ):
            raise ValueError(f"{arm}: incomplete strict pairs")
        groups = defaultdict(list)
        for row in rows:
            groups[row["group_id"]].append(row)
        if len(groups) != 50 or any(
            len(value) != 10 or len({row["frame_id"] for row in value}) != 1
            for value in groups.values()
        ):
            raise ValueError(f"{arm}: expected one frame and ten repeats per group")
        arms[arm] = {
            "frames": {group: value[0]["frame_id"] for group, value in groups.items()},
            "per_group": {
                group: {
                    "iteration_delta": float(
                        np.mean([row["iteration_delta"] for row in value])
                    ),
                    "time_delta_ms": float(
                        np.mean(
                            [
                                (row["learned_wall_ns"] - row["default_wall_ns"]) / 1e6
                                for row in value
                            ]
                        )
                    ),
                }
                for group, value in groups.items()
            },
        }
    if arms["high"]["frames"] != arms["low"]["frames"]:
        raise ValueError("different test frames between arms")
    groups = sorted(arms["high"]["frames"])
    matrix = np.asarray(
        [
            [
                [
                    arms[arm]["per_group"][group][metric]
                    for metric in ("iteration_delta", "time_delta_ms")
                ]
                for arm in ("high", "low")
            ]
            for group in groups
        ]
    )
    rng = np.random.default_rng(17)
    indices = rng.integers(0, 50, size=(10000, 50))
    samples = matrix[indices].mean(axis=1)
    diff = samples[:, 0] - samples[:, 1]
    result = {
        "status": "diagnostic_only",
        "same_frames": True,
        "groups": 50,
        "repeats_per_group": 10,
        "metrics": (
            "learned_minus_default_iterations",
            "learned_minus_default_ms",
        ),
        "mean_by_group": {
            arm: matrix[:, idx].mean(axis=0).tolist()
            for idx, arm in enumerate(("high", "low"))
        },
        "improved_group_count": {
            arm: {
                "iterations": int(np.count_nonzero(matrix[:, idx, 0] < 0)),
                "total_time": int(np.count_nonzero(matrix[:, idx, 1] < 0)),
            }
            for idx, arm in enumerate(("high", "low"))
        },
        "high_minus_low_mean_by_group": (
            matrix[:, 0].mean(axis=0) - matrix[:, 1].mean(axis=0)
        ).tolist(),
        "high_minus_low_bootstrap_95": np.quantile(
            diff, [0.025, 0.975], axis=0
        ).tolist(),
        "bootstrap_samples": 10000,
        "seed": 17,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
