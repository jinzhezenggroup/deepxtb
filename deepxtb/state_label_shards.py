"""Resumable, bounded native GFN2 SCC label export for frozen geometries."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

import numpy as np

from .initial_state import GFN2SCCIOResult, GFN2SCCState
from .prediction import canonical_hash, dataset_identity, file_hash
from .state_labels import (
    _FORMAT,
    _LAYOUT,
    _base,
    _cohort,
    _coverage,
    _digest,
    _finite,
    _native_metadata,
    _settings,
    load_state_labels,
)

_PLAN_FORMAT = "deepxtb.gfn2_scc_state_label_shards"
_SHARD_FORMAT = "deepxtb.gfn2_scc_state_label_shard"


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _row(frame, partition: str, index: int, directory: Path,
         bridge: object, settings: dict) -> dict:
    row = _base(frame, partition)
    try:
        result = bridge.gfn2_scc_state_singlepoint(
            frame.as_structure_input(), request_forces=False,
        )
        if not isinstance(result, GFN2SCCIOResult):
            raise TypeError("native label requires GFN2SCCIOResult")
        result.state._require_geometry(frame.as_structure_input())
        native = _native_metadata(result.result.metadata, settings, result.state)
        energy = _finite(result.result.energy, "energy_hartree")
        residual = _finite(
            result.first_residual_rms, "first_residual_rms", nonnegative=True,
        )
    except (RuntimeError, ValueError, TypeError) as error:
        row.update(status="FAIL", failure={
            "type": type(error).__name__,
            "message": str(error) or type(error).__name__,
        })
    else:
        name = f"state-{index:06d}.npy"
        np.save(directory / name, result.state.values.astype("<f8"),
                allow_pickle=False)
        row.update(
            status="PASS", state_file=name,
            file_sha256=file_hash(directory / name),
            state_sha256=result.state.state_sha256,
            state_elements=int(result.state.values.size),
            energy_hartree=energy, first_residual_rms=residual, native=native,
        )
    return row


def _verify_shard(directory: Path, plan_hash: str, dataset, partitions: dict,
                  settings: dict, start: int, stop: int) -> list[dict]:
    document = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        document.get("format") != _SHARD_FORMAT or document.get("version") != 1
        or document.get("plan_sha256") != plan_hash
        or document.get("start") != start or document.get("stop") != stop
    ):
        raise ValueError("label shard identity or bounds mismatch")
    rows = document.get("records")
    if not isinstance(rows, list) or len(rows) != stop - start:
        raise ValueError("label shard is incomplete")
    seen_files = set()
    for index, row in enumerate(rows, start=start):
        frame = dataset[index]
        base = _base(frame, partitions[frame.frame_id])
        if not isinstance(row, dict) or any(row.get(key) != value
                                            for key, value in base.items()):
            raise ValueError("label shard row order or geometry mismatch")
        if row.get("status") == "FAIL":
            failure = row.get("failure")
            if (set(row) != set(base) | {"status", "failure"}
                or not isinstance(failure, dict)
                or set(failure) != {"type", "message"}
                or any(not isinstance(value, str) or not value
                       for value in failure.values())):
                raise ValueError("invalid failed label shard row")
            continue
        if row.get("status") != "PASS" or set(row) != set(base) | {
            "status", "state_file", "file_sha256", "state_sha256",
            "state_elements", "energy_hartree", "first_residual_rms", "native",
        }:
            raise ValueError("invalid successful label shard row")
        name = f"state-{index:06d}.npy"
        if row["state_file"] != name:
            raise ValueError("label shard file name mismatch")
        path = (directory / name).resolve(strict=True)
        if path.parent != directory.resolve() or file_hash(path) != row["file_sha256"]:
            raise ValueError("label shard file hash or location mismatch")
        with path.open("rb") as stream:
            values = np.load(stream, allow_pickle=False)
        if not isinstance(values, np.ndarray) or values.dtype != np.dtype("<f8"):
            raise ValueError("label shard requires binary64 state")
        state = GFN2SCCState(frame.as_structure_input(), values)
        if (type(row["state_elements"]) is not int
            or row["state_elements"] != values.size
            or row["state_sha256"] != state.state_sha256):
            raise ValueError("label shard packed state mismatch")
        _native_metadata(row["native"], settings, state, exact=True)
        _finite(row["energy_hartree"], "energy_hartree")
        _finite(row["first_residual_rms"], "first_residual_rms", nonnegative=True)
        seen_files.add(name)
    actual_files = {path.name for path in directory.glob("state-*.npy")}
    if actual_files != seen_files:
        raise ValueError("label shard contains unaccounted state files")
    return rows


def export_sharded_state_labels(
    geometry_manifest: str | Path, output: str | Path, *, bridge: object,
    source_commit: str, header_path: str | Path, shard_size: int = 64,
    resume: bool = False, stop_after_shards: int | None = None,
) -> Path | None:
    """Export strict CPU labels; resume skips only fully verified shards."""

    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be a positive integer")
    if stop_after_shards is not None and (
        type(stop_after_shards) is not int or stop_after_shards < 1
    ):
        raise ValueError("stop_after_shards must be positive")
    dataset, splits, partitions, identity = _cohort(Path(geometry_manifest))
    if bridge.native_backend != "cpu" or bridge.electronic_temperature != 0.0:
        raise ValueError("state-label shards require zero-temperature CPU SCC")
    if bridge._gfn2_scc_io_init is None or bridge._compute_gfn2_scc_io is None:
        raise RuntimeError("selected xTBloom library lacks GFN2 SCC state I/O")
    settings = _settings(bridge.calculation_settings.as_dict())
    provenance = {
        "native_source_commit": _digest(source_commit, 40, "source_commit"),
        "native_header_sha256": file_hash(header_path),
        "library_sha256": file_hash(bridge._library._name),
        "scc_settings": settings, "layout": _LAYOUT,
        "generation": "uncorrected-default-fresh-no-callback",
        "request_forces": False,
    }
    plan = {
        "format": _PLAN_FORMAT, "version": 1,
        "geometry_identity": identity, "split_sha256": canonical_hash(splits),
        "provenance": provenance, "provenance_sha256": canonical_hash(provenance),
        "shard_size": shard_size, "frame_count": len(dataset),
    }
    plan_hash = canonical_hash(plan)
    target = Path(output)
    if resume:
        stored = json.loads((target / "plan.json").read_text(encoding="utf-8"))
        if stored != plan:
            raise ValueError("label shard resume identity or settings mismatch")
    else:
        target.mkdir(parents=True, exist_ok=False)
        _write_json(target / "plan.json", plan)
    shard_count = (len(dataset) + shard_size - 1) // shard_size
    expected_names = {f"shard-{index:05d}" for index in range(shard_count)}
    if {path.name for path in target.glob("shard-*")} - expected_names:
        raise ValueError("unexpected completed label shard")
    all_rows = []
    completed = 0
    for shard_index in range(shard_count):
        start = shard_index * shard_size
        stop = min(start + shard_size, len(dataset))
        directory = target / f"shard-{shard_index:05d}"
        if directory.exists():
            rows = _verify_shard(directory, plan_hash, dataset, partitions,
                                 settings, start, stop)
        else:
            pending = target / f".pending-{shard_index:05d}-{uuid.uuid4().hex}"
            pending.mkdir()
            rows = [
                _row(dataset[index], partitions[dataset[index].frame_id],
                     index, pending, bridge, settings)
                for index in range(start, stop)
            ]
            if file_hash(geometry_manifest) != identity["manifest_sha256"] or (
                file_hash(bridge._library._name) != provenance["library_sha256"]
                or file_hash(header_path) != provenance["native_header_sha256"]
            ):
                raise ValueError(
                    "geometry, native library or header changed during export"
                )
            _write_json(pending / "manifest.json", {
                "format": _SHARD_FORMAT, "version": 1,
                "plan_sha256": plan_hash, "start": start, "stop": stop,
                "records": rows,
            })
            _verify_shard(pending, plan_hash, dataset, partitions, settings,
                          start, stop)
            os.replace(pending, directory)
        all_rows.extend(rows)
        completed += 1
        if stop_after_shards == completed and completed < shard_count:
            return None
    for index, row in enumerate(all_rows):
        if row["status"] != "PASS":
            continue
        name = f"state-{index:06d}.npy"
        source = target / f"shard-{index // shard_size:05d}" / name
        final = target / name
        if final.exists():
            if file_hash(final) != row["file_sha256"]:
                raise ValueError("previous aggregate state file changed")
        else:
            os.link(source, final)
    expected_files = {row["state_file"] for row in all_rows
                      if row["status"] == "PASS"}
    if {path.name for path in target.glob("state-*.npy")} != expected_files:
        raise ValueError("aggregate has unaccounted state files")
    if dataset_identity(geometry_manifest) != identity:
        raise ValueError("geometry source changed during sharded label export")
    document = {
        "format": _FORMAT, "version": 1, "geometry_identity": identity,
        "splits": splits, "split_sha256": canonical_hash(splits),
        "provenance": provenance, "provenance_sha256": canonical_hash(provenance),
        "records": all_rows, "coverage": _coverage(all_rows),
    }
    temporary = target / "manifest.json.tmp"
    _write_json(temporary, document)
    os.replace(temporary, target / "manifest.json")
    loaded = load_state_labels(target / "manifest.json", geometry_manifest,
                               expected_library_sha256=provenance["library_sha256"],
                               expected_source_commit=source_commit)
    if len(loaded.records) != len(dataset):
        raise ValueError("aggregate label coverage is incomplete")
    return target / "manifest.json"


def main() -> int:
    from .model import DeepXTBDPA4Model
    from .native_bridge import NativeSCCBridge

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry_manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--native-source-commit", required=True)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-shards", type=int)
    args = parser.parse_args()
    bridge = NativeSCCBridge(
        DeepXTBDPA4Model(19, 2, hidden_dim=8).double(), library_path=args.library,
        native_backend="cpu", cpu_threads=1, electronic_temperature=0.0,
        max_scc_iterations=500, charge_tolerance=1e-10, energy_tolerance=1e-12,
        projection_mode="native-shell",
    )
    try:
        result = export_sharded_state_labels(
            args.geometry_manifest, args.output, bridge=bridge,
            source_commit=args.native_source_commit, header_path=args.header,
            shard_size=args.shard_size, resume=args.resume,
            stop_after_shards=args.stop_after_shards,
        )
        if result is None:
            print(json.dumps({"status": "IN_PROGRESS", "output": str(args.output)}))
            return 0
        labels = load_state_labels(result, args.geometry_manifest)
    finally:
        bridge.close()
    passed = len(labels.states)
    print(json.dumps({"manifest": str(result), "passed": passed,
                      "failed": len(labels.records) - passed}, sort_keys=True))
    return 0 if passed == len(labels.records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
