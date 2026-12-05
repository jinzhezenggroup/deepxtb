"""Independently audit raw paired SCC rows and render a bounded result report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _rows(path: Path) -> list[dict]:
    result = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        try:
            row = json.loads(line, parse_constant=_reject_constant)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected an object")
        result.append(row)
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON constant {value}")


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name}: expected finite number")
    if positive and value <= 0:
        raise ValueError(f"{name}: expected positive number")
    return float(value)


def _equal(actual: object, expected: object, name: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{name}: row differs from independent calculation")


def _pair_metrics(first: dict, second: dict, tolerances: dict) -> dict:
    if first["attempt_status"] != "PASS" or second["attempt_status"] != "PASS":
        return {
            "status": "FAIL",
            "energy_abs_hartree": None,
            "shell_max_abs_e": None,
            "dipole_max_abs_e_bohr": None,
            "quadrupole_max_abs_e_bohr2": None,
            "iteration_delta": None,
            "time_ratio_default_over_learned": None,
        }
    natom = first["natom"]
    if type(natom) is not int or natom < 1 or second["natom"] != natom:
        raise ValueError("paired atom count mismatch")
    states = []
    for row in (first, second):
        for name, expected in (
            ("native_status", 0),
            ("scc_converged", True),
            ("state_validation", "PASS"),
            ("final_state_version", 1),
        ):
            _equal(row.get(name), expected, name)
        if type(row["scc_iterations"]) is not int or row["scc_iterations"] < 1:
            raise ValueError("invalid SCC iterations")
        residual = _number(row["first_residual_rms"], "first residual")
        if residual < 0:
            raise ValueError("negative first residual")
        _number(row["energy_hartree"], "energy")
        _number(row["wall_ns"], "wall_ns", positive=True)
        state = row.get("final_state")
        if not isinstance(state, list) or not all(
            type(x) in (int, float) and math.isfinite(x) for x in state
        ):
            raise ValueError("invalid final state")
        states.append(state)
    count = len(states[0]) - 9 * natom
    if len(states[0]) != len(states[1]) or not natom <= count <= 2 * natom:
        raise ValueError("invalid reduced state length")
    if any(
        abs(sum(state[:count])) > tolerances["state_component_abs"] for state in states
    ):
        raise ValueError("non-neutral shell charges")
    differences = [abs(x - y) for x, y in zip(*states, strict=True)]
    energy = abs(first["energy_hartree"] - second["energy_hartree"])
    shell = max(differences[:count])
    dipole = max(differences[count : count + 3 * natom])
    quadrupole = max(differences[count + 3 * natom :])
    same = (
        energy <= tolerances["energy_abs_hartree"]
        and max(shell, dipole, quadrupole) <= tolerances["state_component_abs"]
    )
    return {
        "status": "same_final_state" if same else "different_final_state",
        "energy_abs_hartree": energy,
        "shell_max_abs_e": shell,
        "dipole_max_abs_e_bohr": dipole,
        "quadrupole_max_abs_e_bohr2": quadrupole,
        "iteration_delta": second["scc_iterations"] - first["scc_iterations"],
        "time_ratio_default_over_learned": first["wall_ns"] / second["wall_ns"],
    }


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[math.ceil(position)] * weight


def audit(directory: Path) -> dict:
    """Check digests, every scheduled row, and every paired value from attempts."""
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    attempts = _rows(directory / "attempts.jsonl")
    pairs = _rows(directory / "pairs.jsonl")
    if (
        protocol.get("format") != "deepxtb.initial_state_paired_protocol"
        or protocol.get("version") != 1
    ):
        raise ValueError("unsupported protocol")
    if (
        run.get("format") != "deepxtb.initial_state_paired_raw"
        or run.get("version") != 1
    ):
        raise ValueError("unsupported raw run")
    digest = _canonical(protocol)
    for name, observed, expected in (
        ("protocol", run.get("protocol_sha256"), digest),
        ("attempts", run.get("attempts_sha256"), _sha(directory / "attempts.jsonl")),
        ("pairs", run.get("pairs_sha256"), _sha(directory / "pairs.jsonl")),
        ("source commit", run.get("code_commit"), protocol.get("code_commit")),
    ):
        _equal(observed, expected, name)
    if (
        protocol.get("request_forces") is not False
        or protocol["tolerances"]["relative"] != 0
    ):
        raise ValueError("unsupported force/relative-tolerance profile")
    if (
        protocol["training_identity"]["label_provenance"]["library_sha256"]
        != protocol["native_library_sha256"]
    ):
        raise ValueError("training/native library mismatch")
    if (
        protocol["execution"]["native_library_sha256"]
        != protocol["native_library_sha256"]
    ):
        raise ValueError("execution/native library mismatch")
    if (
        protocol["execution"]["native_header_source_commit"]
        != protocol["native_source_commit"]
    ):
        raise ValueError("header/source commit mismatch")
    affinity = protocol["execution"]["cpu_affinity"]
    if (
        not isinstance(affinity, list)
        or len(affinity) != 1
        or type(affinity[0]) is not int
    ):
        raise ValueError("formal run requires recorded single-core affinity")
    frame_info = {frame["frame_id"]: frame for frame in protocol["test_frames"]}
    if len(frame_info) != len(protocol["test_frames"]):
        raise ValueError("duplicate protocol frame")
    if set(frame_info) != set(protocol["split_ids"]["test"]):
        raise ValueError("test frame and frozen split mismatch")
    other_groups = {
        name.rsplit("-", 1)[0]
        for split in ("train", "validation")
        for name in protocol["split_ids"][split]
    }
    if {frame["group_id"] for frame in frame_info.values()} & other_groups:
        raise ValueError("test molecule overlaps train or validation")
    scheduled = {
        (item["phase"], item["frame_id"], item["repeat"]): item
        for item in protocol["schedule"]
    }
    if len(scheduled) != len(protocol["schedule"]):
        raise ValueError("duplicate schedule entry")
    if any(
        item["routes"] not in (["default", "learned"], ["learned", "default"])
        for item in scheduled.values()
    ):
        raise ValueError("invalid paired route schedule")
    by_id = {}
    by_key = {}
    oracle_keys = set()
    for row in attempts:
        identifier = row.get("attempt_id")
        if not isinstance(identifier, str) or identifier in by_id:
            raise ValueError("duplicate/invalid attempt ID")
        by_id[identifier] = row
        _equal(row.get("protocol_sha256"), digest, "attempt protocol")
        frame = frame_info.get(row.get("frame_id"))
        if frame is None:
            raise ValueError("unknown attempt frame")
        for name in ("group_id", "structure_sha256"):
            _equal(row.get(name), frame[name], f"attempt {name}")
        _equal(row.get("charge"), 0, "charge")
        _equal(row.get("multiplicity"), 1, "multiplicity")
        if row.get("attempt_status") not in ("PASS", "FAIL", "NOT_RUN"):
            raise ValueError("unknown attempt status")
        if row["phase"] == "oracle":
            oracle_key = (row["frame_id"], row["route"])
            if oracle_key in oracle_keys:
                raise ValueError("duplicate oracle attempt")
            oracle_keys.add(oracle_key)
            continue
        key = (row["phase"], row["frame_id"], row["repeat"])
        item = scheduled.get(key)
        if item is None or row["route"] not in ("default", "learned"):
            raise ValueError("unscheduled attempt")
        _equal(row.get("order"), item["routes"].index(row["route"]), "route order")
        _equal(
            row.get("initial_state_source"),
            "default" if row["route"] == "default" else "predicted",
            "initial state source",
        )
        if row["attempt_status"] == "PASS":
            if (
                row["route"] == "default"
                and row.get("initial_state_sha256") is not None
            ):
                raise ValueError("default route contains external initial state")
            if row["route"] == "learned" and not isinstance(
                row.get("initial_state_sha256"), str
            ):
                raise ValueError("learned PASS lacks initial-state identity")
        row_key = (*key, row["route"])
        if row_key in by_key:
            raise ValueError("duplicate scheduled attempt")
        by_key[row_key] = row
    if len(by_key) != 2 * len(scheduled):
        raise ValueError("missing scheduled attempt")
    if len(pairs) != len(scheduled):
        raise ValueError("missing/extra pair")
    seen_pairs = set()
    measured = []
    for pair in pairs:
        key = (pair["phase"], pair["frame_id"], pair["repeat"])
        if key not in scheduled or key in seen_pairs:
            raise ValueError("duplicate/unscheduled pair")
        seen_pairs.add(key)
        first = by_key[(*key, "default")]
        second = by_key[(*key, "learned")]
        for name, expected in (
            ("default_attempt_id", first["attempt_id"]),
            ("learned_attempt_id", second["attempt_id"]),
            ("group_id", first["group_id"]),
        ):
            _equal(pair.get(name), expected, name)
        if "profile" in pair:
            _equal(pair["profile"], first["profile"], "pair profile")
        if "comparison_scope" in pair:
            _equal(pair["comparison_scope"], "gfn2_reduced_v1_only", "comparison scope")
        if "ao_density_status" in pair:
            _equal(pair["ao_density_status"], "UNAVAILABLE", "AO density status")
        if "protocol_sha256" in pair:
            _equal(pair["protocol_sha256"], digest, "pair protocol")
        metrics = _pair_metrics(first, second, protocol["tolerances"])
        _equal(pair["comparison_status"], metrics.pop("status"), "comparison status")
        for name, expected in metrics.items():
            actual = pair.get(name)
            if expected is None:
                _equal(actual, None, name)
            elif type(expected) is int:
                _equal(actual, expected, name)
            elif not math.isclose(
                _number(actual, name), expected, rel_tol=0, abs_tol=1e-15
            ):
                raise ValueError(f"{name}: pair differs from independent calculation")
        for name, attempt in (
            ("default_wall_ns", first),
            ("learned_wall_ns", second),
            ("default_iterations", first),
            ("learned_iterations", second),
        ):
            field = "wall_ns" if "wall" in name else "scc_iterations"
            _equal(pair.get(name), attempt[field], name)
        if pair["phase"] == "measured":
            measured.append((pair, first, second))
    if len(seen_pairs) != len(scheduled):
        raise ValueError("missing pair")
    for row in attempts:
        if row["phase"] == "oracle":
            if row["frame_id"] not in protocol["oracle_frames"] or row["route"] not in (
                "oracle_generation",
                "oracle_replay",
            ):
                raise ValueError("invalid oracle row")
    if oracle_keys != {
        (frame_id, route)
        for frame_id in protocol["oracle_frames"]
        for route in ("oracle_generation", "oracle_replay")
    }:
        raise ValueError("missing oracle diagnostics")
    if (run.get("status"), run.get("exit_status")) not in (
        ("COMPLETE", 0),
        ("FAIL", 1),
    ):
        raise ValueError("invalid run completion status")
    return {
        "protocol": protocol,
        "run": run,
        "measured": measured,
        "attempt_count": len(attempts),
        "pair_count": len(pairs),
        "digests": {
            name: _sha(directory / name)
            for name in ("protocol.json", "run.json", "attempts.jsonl", "pairs.jsonl")
        },
    }


def summarize(audited: dict) -> dict:
    groups = defaultdict(list)
    frames = defaultdict(list)
    statuses = Counter()
    for pair, first, second in audited["measured"]:
        groups[pair["group_id"]].append((pair, first, second))
        frames[pair["frame_id"]].append((pair, first, second))
        statuses[pair["comparison_status"]] += 1
    rows = []
    for frame in audited["protocol"]["test_frames"]:
        values = frames[frame["frame_id"]]
        same = [
            item
            for item in values
            if item[0]["comparison_status"] == "same_final_state"
        ]
        successful = [
            item[0] for item in values if item[0]["comparison_status"] != "FAIL"
        ]
        row = {
            "frame_id": frame["frame_id"],
            "group_id": frame["group_id"],
            "planned_pairs": len(values),
            "same_state_pairs": len(same),
            "different_state_pairs": sum(
                item[0]["comparison_status"] == "different_final_state"
                for item in values
            ),
            "failed_pairs": sum(
                item[0]["comparison_status"] == "FAIL" for item in values
            ),
        }
        for field in (
            "energy_abs_hartree",
            "shell_max_abs_e",
            "dipole_max_abs_e_bohr",
            "quadrupole_max_abs_e_bohr2",
        ):
            row[field] = max((item[field] for item in successful), default=None)
        for route, index in (("default", 1), ("learned", 2)):
            observed = [
                item[index]
                for item in values
                if item[index]["attempt_status"] == "PASS"
            ]
            row[f"{route}_passed"] = len(observed)
            row[f"{route}_median_ms"] = (
                statistics.median(item["wall_ns"] / 1e6 for item in observed)
                if observed
                else None
            )
            row[f"{route}_iqr_ms"] = (
                (
                    _quantile([item["wall_ns"] / 1e6 for item in observed], 0.75)
                    - _quantile([item["wall_ns"] / 1e6 for item in observed], 0.25)
                )
                if observed
                else None
            )
            row[f"{route}_p95_ms"] = (
                _quantile([item["wall_ns"] / 1e6 for item in observed], 0.95)
                if observed
                else None
            )
            row[f"{route}_median_iterations"] = (
                statistics.median(item["scc_iterations"] for item in observed)
                if observed
                else None
            )
        row["median_iteration_delta"] = (
            statistics.median(item[0]["iteration_delta"] for item in same)
            if same
            else None
        )
        row["median_time_ratio"] = (
            statistics.median(
                item[0]["time_ratio_default_over_learned"] for item in same
            )
            if same
            else None
        )
        rows.append(row)
    measured = audited["measured"]
    same = [
        item for item in measured if item[0]["comparison_status"] == "same_final_state"
    ]
    return {
        "frames": rows,
        "scheduled_pairs": len(measured),
        "same_final_state_pairs": len(same),
        "status_counts": dict(statuses),
        "non_improving_iteration_pairs": sum(
            item[0]["iteration_delta"] >= 0 for item in same
        ),
        "slower_or_equal_time_pairs": sum(
            item[0]["time_ratio_default_over_learned"] <= 1 for item in same
        ),
        "groups": {group: len(items) for group, items in groups.items()},
        "route_coverage": {
            route: dict(Counter(item[index]["attempt_status"] for item in measured))
            for route, index in (("default", 1), ("learned", 2))
        },
        "digests": audited["digests"],
    }


def write_report(source: Path, output: Path) -> dict:
    audited = audit(source)
    summary = summarize(audited)
    recorded = audited["run"]["summary"]
    for name in (
        "scheduled_pairs",
        "same_final_state_pairs",
        "non_improving_iteration_pairs",
        "slower_or_equal_time_pairs",
    ):
        _equal(summary[name], recorded[name], f"recorded summary {name}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    fields = list(summary["frames"][0])
    with (output / "final-errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary["frames"])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = write_report(args.raw_directory, args.output)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "scheduled_pairs",
                    "same_final_state_pairs",
                    "status_counts",
                    "non_improving_iteration_pairs",
                    "slower_or_equal_time_pairs",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
