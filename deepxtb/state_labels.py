"""Export and strictly reload reduced GFN2 SCC labels for a frozen DATA01 cohort."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .initial_state import GFN2_SCC_STATE_VERSION, GFN2SCCIOResult, GFN2SCCState
from .prediction import (
    canonical_hash,
    dataset_identity,
    file_hash,
    select_frames,
    structure_hash,
)
from .reference_data import ReferenceFrame, load_reference_dataset
from .scc_settings import SCCSettings

_FORMAT = "deepxtb.gfn2_scc_state_labels"
_LAYOUT = {
    "state_version": GFN2_SCC_STATE_VERSION, "dtype": "float64",
    "blocks": ["shell_charges", "atomic_dipoles", "atomic_quadrupoles"],
    "units": ["e", "e*bohr", "e*bohr^2"],
    "shell_order": "atom order; H:s; C/N/O:s,p",
    "dipole_components": ["x", "y", "z"],
    "quadrupole_components": ["xx", "xy", "yy", "xz", "yz", "zz"],
}
_NATIVE = {
    "method": "GFN2-xTB", "backend": "cpu", "context_backend": "cpu",
    "native_precision": "float64", "scc_backend": "cpu",
    "native_callback": False, "scc_validation": "strict", "scc_valid": True,
    "scc_converged": True, "scc_status": 0, "initial_state_source": "default",
    "scc_state_version": GFN2_SCC_STATE_VERSION, "scc_start_mode": "fresh",
    "scc_mixer": "modified_broyden", "scc_mixer_history": 8,
    "scc_mixer_damping": 0.4,
}


def _digest(value: object, size: int, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{size}}}", value) is None:
        raise ValueError(f"{name} must be a {size}-character lowercase hex digest")
    return value


def _finite(value: object, name: str, *, nonnegative: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return float(value)


def _cohort(path: Path):
    dataset = load_reference_dataset(path)
    _, splits = select_frames(dataset, partition="train")
    assert splits is not None
    partitions = {frame_id: part for part, ids in splits.items() for frame_id in ids}
    hashes = {frame.frame_id: structure_hash(frame) for frame in dataset}
    seen = {}
    for frame in dataset:
        if (
            (frame.charge, frame.multiplicity) != (0, 1)
            or not set(frame.atomic_numbers) <= {1, 6, 7, 8}
        ):
            raise ValueError(f"{frame.frame_id}: expected a neutral H/C/N/O singlet")
        part, digest = partitions[frame.frame_id], hashes[frame.frame_id]
        if seen.setdefault(digest, part) != part:
            raise ValueError("identical ordered geometry crosses splits")
    if dataset.metadata.get("purpose") != "scc_initial_state_geometries":
        raise ValueError("geometry cohort purpose mismatch")
    for key, expected in (("split_sha256", canonical_hash(splits)),
                          ("structure_sha256", hashes)):
        if dataset.metadata.get(key) != expected:
            raise ValueError(f"geometry cohort {key} mismatch")
    return dataset, splits, partitions, dataset_identity(path)


def _settings(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("scc_settings must be an object")
    try:
        settings = SCCSettings(**{key: value[key] for key in (
            "cpu_threads", "max_scc_iterations", "charge_tolerance",
            "energy_tolerance", "method",
        )})
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid scc_settings") from exc
    if canonical_hash(settings.as_dict()) != canonical_hash(value):
        raise ValueError("labels require explicit zero-temperature GFN2 SCC settings")
    return settings.as_dict()


def _native_metadata(
    value: object, settings: dict, state: GFN2SCCState, *, exact: bool = False,
) -> dict:
    if not isinstance(value, dict):
        raise ValueError("label requires observed native metadata")
    expected = {**settings, **_NATIVE, "scc_state_sha256": state.state_sha256,
                "scc_max_iterations": settings["max_scc_iterations"]}
    if exact and set(value) != set(expected) | {"scc_iterations"}:
        raise ValueError("label native metadata has an unsupported field")
    for key, required in expected.items():
        if (
            key not in value or type(value[key]) is not type(required)
            or value[key] != required
        ):
            raise ValueError(f"label native metadata differs: {key}")
    iterations = value.get("scc_iterations")
    if (
        type(iterations) is not int
        or not 1 <= iterations <= settings["max_scc_iterations"]
    ):
        raise ValueError("label SCC iteration count is invalid")
    return {**expected, "scc_iterations": iterations}


def _base(frame: ReferenceFrame, partition: str) -> dict:
    return {"frame_id": frame.frame_id, "group_id": frame.group_id,
            "partition": partition, "structure_sha256": structure_hash(frame)}


def _coverage(records: list[dict]) -> dict:
    coverage = {}
    for partition in ("train", "validation", "test"):
        rows = [row for row in records if row["partition"] == partition]
        passed = sum(row["status"] == "PASS" for row in rows)
        coverage[partition] = {
            "frames": len(rows), "molecules": len({row["group_id"] for row in rows}),
            "passed": passed, "failed": len(rows) - passed,
        }
    return coverage


@dataclass(frozen=True)
class StateLabels:
    """Rows cover all planned frames; only PASS rows have a state in ``states``."""

    records: tuple[dict[str, Any], ...]
    states: dict[str, GFN2SCCState]
    splits: dict[str, list[str]]
    provenance: dict[str, Any]


def export_state_labels(
    geometry_manifest: str | Path, output: str | Path, *, bridge: object,
    source_commit: str,
) -> Path:
    """Run one default solve per frame and retain failures without labels/retries.

    ``source_commit`` declares the build source; the actual loaded library is
    hashed independently. The build record must substantiate their pairing.
    """
    dataset, splits, partitions, identity = _cohort(Path(geometry_manifest))
    if bridge.native_backend != "cpu" or bridge.electronic_temperature != 0.0:
        raise ValueError("state-label export requires zero-temperature CPU SCC")
    if bridge._gfn2_scc_io_init is None or bridge._compute_gfn2_scc_io is None:
        raise RuntimeError("selected xTBloom library lacks GFN2 SCC state I/O")
    settings = _settings(bridge.calculation_settings.as_dict())
    provenance = {
        "native_source_commit": _digest(source_commit, 40, "source_commit"),
        "library_sha256": file_hash(bridge._library._name),
        "scc_settings": settings, "layout": _LAYOUT,
        "generation": "uncorrected-default-fresh-no-callback",
        "request_forces": False,
    }
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    records = []
    for index, frame in enumerate(dataset):
        row = _base(frame, partitions[frame.frame_id])
        try:
            result = bridge.gfn2_scc_state_singlepoint(
                frame.as_structure_input(), request_forces=False,
            )
            if not isinstance(result, GFN2SCCIOResult):
                raise TypeError("native label requires GFN2SCCIOResult")
            result.state._require_geometry(frame.as_structure_input())
            native = _native_metadata(result.result.metadata, settings, result.state)
            energy = _finite(result.result.energy, "energy_hartree")
            residual = _finite(result.first_residual_rms, "first_residual_rms",
                               nonnegative=True)
        except (RuntimeError, ValueError, TypeError) as error:
            row.update(status="FAIL", failure={
                "type": type(error).__name__,
                "message": str(error) or type(error).__name__,
            })
        else:
            name = f"state-{index:06d}.npy"
            np.save(
                target / name, result.state.values.astype("<f8"), allow_pickle=False,
            )
            row.update(
                status="PASS", state_file=name, file_sha256=file_hash(target / name),
                state_sha256=result.state.state_sha256,
                state_elements=int(result.state.values.size),
                energy_hartree=energy, first_residual_rms=residual, native=native,
            )
        records.append(row)
    if dataset_identity(geometry_manifest) != identity:
        raise ValueError("geometry source changed during label generation")
    if file_hash(bridge._library._name) != provenance["library_sha256"]:
        raise ValueError("native library changed during label generation")
    document = {
        "format": _FORMAT, "version": 1, "geometry_identity": identity,
        "splits": splits, "split_sha256": canonical_hash(splits),
        "provenance": provenance, "provenance_sha256": canonical_hash(provenance),
        "records": records, "coverage": _coverage(records),
    }
    path = target / "manifest.json"
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_state_labels(
    manifest: str | Path, geometry_manifest: str | Path, *,
    expected_library_sha256: str | None = None,
    expected_source_commit: str | None = None,
    retain_states: bool = True,
) -> StateLabels:
    """Verify every label; optionally discard arrays after validation."""
    path = Path(manifest)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format") != _FORMAT:
        raise ValueError("unsupported state-label manifest")
    if type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("unsupported state-label version")
    provenance = document.get("provenance")
    if (
        not isinstance(provenance, dict)
        or document.get("provenance_sha256") != canonical_hash(provenance)
    ):
        raise ValueError("state-label provenance hash mismatch")
    if (
        canonical_hash(provenance.get("layout")) != canonical_hash(_LAYOUT)
        or provenance.get("generation") != "uncorrected-default-fresh-no-callback"
        or provenance.get("request_forces") is not False
    ):
        raise ValueError("unsupported state-label representation or generation route")
    settings = _settings(provenance.get("scc_settings"))
    library = _digest(provenance.get("library_sha256"), 64, "library_sha256")
    commit = _digest(provenance.get("native_source_commit"), 40, "native_source_commit")
    if expected_library_sha256 is not None and library != expected_library_sha256:
        raise ValueError("state-label library identity mismatch")
    if expected_source_commit is not None and commit != expected_source_commit:
        raise ValueError("state-label source commit mismatch")
    dataset, splits, partitions, identity = _cohort(Path(geometry_manifest))
    if document.get("geometry_identity") != identity:
        raise ValueError("state-label geometry identity mismatch")
    if (
        document.get("splits") != splits
        or document.get("split_sha256") != canonical_hash(splits)
    ):
        raise ValueError("state-label split identity mismatch")
    records = document.get("records")
    if not isinstance(records, list) or len(records) != len(dataset):
        raise ValueError("state-label records must cover every planned frame")
    states = {}
    for index, (frame, row) in enumerate(zip(dataset, records, strict=True)):
        if not isinstance(row, dict) or any(
            row.get(key) != value
            for key, value in _base(frame, partitions[frame.frame_id]).items()
        ):
            raise ValueError("state-label record order or geometry identity mismatch")
        base_keys = set(_base(frame, partitions[frame.frame_id]))
        if row.get("status") == "FAIL":
            failure = row.get("failure")
            if (
                set(row) != base_keys | {"status", "failure"}
                or not isinstance(failure, dict)
                or set(failure) != {"type", "message"}
                or any(
                    not isinstance(text, str) or not text for text in failure.values()
                )
            ):
                raise ValueError("failed label must contain a reason and no label")
            continue
        if row.get("status") != "PASS" or set(row) != base_keys | {
            "status", "state_file", "file_sha256", "state_sha256", "state_elements",
            "energy_hartree", "first_residual_rms", "native",
        }:
            raise ValueError("invalid successful state-label record")
        name = row["state_file"]
        if name != f"state-{index:06d}.npy":
            raise ValueError("invalid state-label file name")
        state_path = (path.parent / name).resolve(strict=True)
        if state_path.parent != path.parent.resolve():
            raise ValueError("state label must remain inside its manifest directory")
        if file_hash(state_path) != row["file_sha256"]:
            raise ValueError("state-label file hash mismatch")
        with state_path.open("rb") as stream:
            values = np.load(stream, allow_pickle=False)
        if not isinstance(values, np.ndarray) or values.dtype != np.dtype("<f8"):
            raise ValueError("state-label array must use binary64 values")
        state = GFN2SCCState(frame.as_structure_input(), values)
        if (
            type(row["state_elements"]) is not int
            or row["state_elements"] != values.size
            or row["state_sha256"] != state.state_sha256
        ):
            raise ValueError("state-label packed identity mismatch")
        _native_metadata(row["native"], settings, state, exact=True)
        _finite(row["energy_hartree"], "energy_hartree")
        _finite(row["first_residual_rms"], "first_residual_rms", nonnegative=True)
        if retain_states:
            states[frame.frame_id] = state
    if document.get("coverage") != _coverage(records):
        raise ValueError("state-label coverage mismatch")
    return StateLabels(tuple(records), states, splits, provenance)


def main() -> int:
    from .model import DeepXTBDPA4Model
    from .native_bridge import NativeSCCBridge

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="DATA01 with frozen molecule splits",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new label directory",
    )
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--native-source-commit", required=True)
    args = parser.parse_args()
    # The bridge needs a model owner; the state I/O call never evaluates it.
    bridge = NativeSCCBridge(
        DeepXTBDPA4Model(19, 2, hidden_dim=8).double(), library_path=args.library,
        native_backend="cpu", cpu_threads=1, electronic_temperature=0.0,
        max_scc_iterations=500, charge_tolerance=1e-10, energy_tolerance=1e-12,
        projection_mode="native-shell",
    )
    try:
        path = export_state_labels(args.manifest, args.output, bridge=bridge,
                                   source_commit=args.native_source_commit)
        labels = load_state_labels(path, args.manifest)
    finally:
        bridge.close()
    passed = len(labels.states)
    print(f"{path}: {passed} PASS, {len(labels.records) - passed} FAIL")
    return 0 if passed == len(labels.records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
