"""Energy-only saved-model prediction and offline coverage-aware evaluation.

Prediction never fits offsets. Each expected frame retains a record even when
one SCC route fails; errors are conditional on successful labeled predictions.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .backend import SCCValidationError, XTBloomBackend, _require_strict_scc_metadata
from .bundle import RadialInferenceBundle, load_radial_inference_bundle
from .reference_data import ReferenceDataset, ReferenceFrame, load_reference_dataset

ROUTES = ("raw", "calibrated", "learned")
FORMAT = "deepxtb.energy_predictions"
VERSION = 1


def canonical_hash(value: object) -> str:
    """Hash an unambiguous JSON value, independent of key order."""

    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def structure_hash(frame: ReferenceFrame) -> str:
    """Bind a frame ID to its ordered atoms, bohr geometry and electronic state."""

    return canonical_hash(
        {
            "atomic_numbers": frame.atomic_numbers.tolist(),
            "positions_bohr": frame.positions.tolist(),
            "charge": frame.charge,
            "multiplicity": frame.multiplicity,
        }
    )


def dataset_identity(manifest: str | Path) -> dict[str, str]:
    """Cover both manifest bytes and every referenced numeric array file."""

    path = Path(manifest)
    payload = json.loads(path.read_text(encoding="utf-8"))
    arrays = {
        record["arrays"]: file_hash(path.parent / record["arrays"])
        for record in payload["records"]
    }
    manifest_sha = file_hash(path)
    return {
        "manifest_sha256": manifest_sha,
        "dataset_sha256": canonical_hash(
            {"manifest_sha256": manifest_sha, "arrays_sha256": arrays}
        ),
    }


def select_frames(
    dataset: ReferenceDataset,
    *,
    partition: str = "all",
    splits: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[ReferenceFrame], dict[str, list[str]] | None]:
    """Select a frozen partition, rejecting duplicate IDs and group leakage."""

    if partition == "all":
        return list(dataset), None
    source = dataset.metadata.get("splits") if splits is None else splits
    if not isinstance(source, Mapping) or set(source) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("splits must define train, validation and test")
    by_id = {frame.frame_id: frame for frame in dataset}
    seen: set[str] = set()
    groups: dict[str, str] = {}
    normalized: dict[str, list[str]] = {}
    for name, ids in source.items():
        if not isinstance(ids, (list, tuple)) or not ids:
            raise ValueError(f"split {name} must be a nonempty ID array")
        normalized[name] = []
        for frame_id in ids:
            if not isinstance(frame_id, str) or frame_id not in by_id:
                raise ValueError(f"unknown split frame ID: {frame_id!r}")
            if frame_id in seen:
                raise ValueError(f"duplicate split frame ID: {frame_id}")
            seen.add(frame_id)
            group = by_id[frame_id].group_id
            if groups.setdefault(group, name) != name:
                raise ValueError(f"molecule group crosses splits: {group}")
            normalized[name].append(frame_id)
    if seen != set(by_id):
        raise ValueError("splits must cover every manifest frame exactly once")
    if partition not in normalized:
        raise ValueError(f"unsupported partition: {partition!r}")
    return [by_id[frame_id] for frame_id in normalized[partition]], normalized


def validate_calibration(
    payload: object,
    *,
    frames: Sequence[ReferenceFrame],
    provenance: Mapping[str, Any],
    dataset: ReferenceDataset | None = None,
    splits: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Validate initial offsets before prediction and offline evaluation."""

    if not isinstance(payload, dict) or type(payload.get("fitted")) is not bool:
        raise ValueError("initial calibration requires a boolean fitted flag")
    result = dict(payload)
    offsets = result.get("offsets_hartree")
    if not isinstance(offsets, dict):
        raise ValueError("initial calibration requires offsets_hartree")
    for key, value in offsets.items():
        if not isinstance(key, str) or not key.isdecimal() or not 1 <= int(key) <= 118:
            raise ValueError("calibration offset keys must be atomic numbers")
        if (
            key != str(int(key))
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise ValueError("calibration offsets must be finite numeric values")
        if not math.isfinite(value):
            raise ValueError("calibration offsets must be finite numeric values")
    if not result["fitted"] and offsets:
        raise ValueError("unfitted calibration must have an empty offset table")
    if not result["fitted"]:
        return result
    ids = result.get("training_frame_ids")
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
        raise ValueError("calibration requires training_frame_ids")
    if len(set(ids)) != len(ids):
        raise ValueError("calibration training IDs are duplicate")
    groups = result.get("training_group_ids")
    if (
        not isinstance(groups, list) or not groups
        or any(not isinstance(group, str) for group in groups)
        or len(set(groups)) != len(groups)
    ):
        raise ValueError("calibration requires unique training_group_ids")
    if set(ids) & {frame.frame_id for frame in frames}:
        raise ValueError("calibration training IDs overlap evaluation IDs")
    if set(groups) & {frame.group_id for frame in frames}:
        raise ValueError(
            "calibration training groups overlap requested prediction groups"
        )
    for key in (
        "manifest_sha256", "dataset_sha256", "split_sha256",
        "scc_settings", "library_identity",
    ):
        if key not in provenance or result.get(key) != provenance[key]:
            raise ValueError(f"calibration {key} differs from prediction provenance")
    if dataset is not None:
        known = {frame.frame_id: frame for frame in dataset}
        if any(frame_id not in known for frame_id in ids):
            raise ValueError("calibration training IDs are unknown")
        if set(groups) != {known[frame_id].group_id for frame_id in ids}:
            raise ValueError("calibration training groups do not match training IDs")
        if splits is None or set(ids) != set(splits["train"]):
            raise ValueError("calibration requires the exact frozen training split")
        if result["split_sha256"] != canonical_hash(splits):
            raise ValueError("calibration split_sha256 differs from frozen splits")
    requested_elements = {
        str(int(z)) for frame in frames for z in frame.atomic_numbers
    }
    if not requested_elements <= set(offsets):
        raise ValueError("initial offset table is missing a requested element")
    return result


def load_calibration(
    path: str | Path | None,
    *,
    dataset: ReferenceDataset,
    frames: Sequence[ReferenceFrame],
    config: object,
    identity: Mapping[str, str],
    splits: Mapping[str, Sequence[str]] | None,
) -> dict[str, Any]:
    """Read and validate a separately persisted train-only offset table."""

    if path is None:
        return {
            "fitted": False, "offsets_hartree": {},
            "reason": "no calibration supplied",
        }
    result = validate_calibration(
        json.loads(Path(path).read_text(encoding="utf-8")),
        frames=frames, dataset=dataset, splits=splits,
        provenance={
            **identity, "split_sha256": canonical_hash(splits),
            "scc_settings": dict(getattr(config, "scc_settings")),
            "library_identity": dict(getattr(config, "library_identity")),
        },
    )
    result["artifact_sha256"] = file_hash(path)
    return result


def _validate_success_metadata(
    metadata: Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
) -> None:
    """Require explicit native eligibility and the zero-temperature objective."""

    _require_strict_scc_metadata(
        dict(metadata), member="prediction", consumer="prediction"
    )
    if (
        metadata.get("scc_validation") != "strict"
        or metadata.get("scc_valid") is not True
    ):
        raise ValueError("successful prediction requires explicit strict SCC validity")
    if metadata.get("scc_converged") is not True or metadata.get("scc_status") != 0:
        raise ValueError("successful prediction requires converged successful SCC")
    if metadata.get("energy_kind") != "internal_energy":
        raise ValueError("prediction requires the zero-temperature internal energy")
    if metadata.get("energy_unit") != "hartree":
        raise ValueError("native energy unit differs from Hartree")
    if metadata.get("electronic_temperature") != 0.0:
        raise ValueError("native electronic temperature differs from zero")
    iterations = metadata.get("scc_iterations")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("successful prediction requires positive SCC iterations")
    for key in (
        "method",
        "cpu_threads",
        "max_scc_iterations",
        "charge_tolerance",
        "energy_tolerance",
        "energy_kind",
    ):
        if (
            settings is not None
            and key in settings
            and metadata.get(key) != settings[key]
        ):
            raise ValueError(f"native {key} differs from bundle SCC settings")


def _success(
    energy: object,
    metadata: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    _validate_success_metadata(metadata, settings)
    value = float(energy)
    if not math.isfinite(value):
        raise ValueError("prediction energy is not finite")
    return {
        "status": "success",
        "energy": value,
        "scc_status": int(metadata["scc_status"]),
        "scc_converged": bool(metadata["scc_converged"]),
        "scc_iterations": int(metadata["scc_iterations"]),
        "scc_validation": metadata["scc_validation"],
        "scc_valid": metadata["scc_valid"],
        "metadata": dict(metadata),
    }


def _failure(error: Exception) -> dict[str, Any]:
    iterations = getattr(error, "iterations", None)
    if iterations is not None:
        array = np.asarray(iterations)
        iterations = array.tolist()
    return {
        "status": "failed",
        "energy": None,
        "failure_reason": str(error),
        "failure_type": type(error).__name__,
        "scc_iterations": iterations,
        "scc_converged": False,
    }


def predict_frames(
    bundle: RadialInferenceBundle,
    frames: Sequence[ReferenceFrame],
    *,
    bridge: object,
    provenance: Mapping[str, Any],
    calibration: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run raw and learned SCC independently, retaining each route's failures."""

    if len({frame.frame_id for frame in frames}) != len(frames):
        raise ValueError("prediction frame IDs must be unique")
    backend = XTBloomBackend(sc_bridge=bridge)
    records = []
    for frame in frames:
        structure = frame.as_structure_input()
        routes: dict[str, dict[str, Any]] = {}
        try:
            # Keep density autodiff enabled while native callbacks form dE/dD.
            with torch.enable_grad():
                baseline = bridge.baseline_singlepoint(structure)
            routes["raw"] = _success(
                baseline.energy,
                baseline.metadata,
                bundle.config.scc_settings,
            )
        except (RuntimeError, ValueError, SCCValidationError) as error:
            routes["raw"] = _failure(error)
        if routes["raw"]["status"] == "success":
            offset = sum(
                calibration["offsets_hartree"].get(str(int(z)), 0.0)
                for z in frame.atomic_numbers
            )
            value = routes["raw"]["energy"] + offset
            if math.isfinite(value):
                routes["calibrated"] = dict(routes["raw"])
                routes["calibrated"]["energy"] = value
                routes["calibrated"]["offset_energy"] = offset
                routes["calibrated"]["calibration_fitted"] = calibration["fitted"]
            else:
                routes["calibrated"] = _failure(
                    ValueError("initial calibration produced nonfinite energy")
                )
        else:
            routes["calibrated"] = dict(routes["raw"])
        try:
            with torch.enable_grad():
                corrected = bridge.self_consistent_torch(
                    structure,
                    correction_model=bundle.model,
                    backend=backend,
                    request_forces=False,
                )
            routes["learned"] = _success(
                corrected.energy.detach().cpu(),
                corrected.metadata,
                bundle.config.scc_settings,
            )
        except (RuntimeError, ValueError, SCCValidationError) as error:
            routes["learned"] = _failure(error)
        records.append(
            {
                "format": FORMAT,
                "schema_version": VERSION,
                "frame_id": frame.frame_id,
                "structure_sha256": structure_hash(frame),
                "group_id": frame.group_id,
                "natom": len(frame.atomic_numbers),
                "charge": frame.charge,
                "multiplicity": frame.multiplicity,
                "units": {"energy": "hartree", "positions": "bohr"},
                "energy_kind": "total",
                "electronic_temperature_kelvin": 0.0,
                "forces": None,
                "force_status": "unsupported by this energy-only command",
                "provenance": dict(provenance),
                "calibration": dict(calibration),
                "predictions": routes,
            }
        )
    return records


def write_predictions(records: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Write one strict JSON object per requested frame without overwriting."""

    with Path(path).open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(
                json.dumps(dict(record), sort_keys=True, allow_nan=False) + "\n"
            )


def read_predictions(path: str | Path) -> list[dict[str, Any]]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("each prediction record must be an object")
            records.append(value)
    return records


def run_prediction(
    *,
    bundle_path: str | Path,
    manifest: str | Path,
    library_path: str | Path,
    output: str | Path,
    partition: str = "all",
    splits: Mapping[str, Sequence[str]] | None = None,
    calibration_path: str | Path | None = None,
    bridge_factory: Callable[..., object] | None = None,
) -> list[dict[str, Any]]:
    """Load safe assets and predict; an explicit library is always required."""

    if Path(output).exists():
        raise FileExistsError(f"refusing to overwrite predictions: {output}")
    bundle = load_radial_inference_bundle(bundle_path, device="cpu")
    dataset = load_reference_dataset(manifest)
    frames, resolved_splits = select_frames(dataset, partition=partition, splits=splits)
    if float(bundle.config.scc_settings["electronic_temperature"]) != 0.0:
        raise ValueError("energy-only prediction requires zero electronic temperature")
    for frame in frames:
        if frame.electronic_temperature != 0.0:
            raise ValueError(
                "reference electronic temperature conflicts with zero-temperature SCC"
            )
        bundle.validate_structure(frame.as_structure_input())
    identity = dataset_identity(manifest)
    calibration = load_calibration(
        calibration_path,
        dataset=dataset,
        frames=frames,
        config=bundle.config,
        identity=identity,
        splits=resolved_splits,
    )
    provenance = {
        **identity,
        "model_sha256": canonical_hash(
            {
                "metadata_sha256": file_hash(Path(bundle_path) / "metadata.json"),
                "weights_sha256": file_hash(Path(bundle_path) / "weights.npz"),
            }
        ),
        "library_sha256": file_hash(library_path),
        "library_identity": dict(bundle.config.library_identity),
        "scc_settings": dict(bundle.config.scc_settings),
        "settings_sha256": canonical_hash(bundle.config.scc_settings),
        "representation": {
            "descriptor_id": bundle.config.descriptor_id,
            "projection_id": bundle.config.projection_id,
        },
        "partition": partition,
        "split_sha256": canonical_hash(resolved_splits),
        "expected_frame_ids": [frame.frame_id for frame in frames],
    }
    factory = bundle.make_bridge if bridge_factory is None else bridge_factory
    bridge = factory(library_path=library_path)
    try:
        records = predict_frames(
            bundle,
            frames,
            bridge=bridge,
            provenance=provenance,
            calibration=calibration,
        )
    finally:
        bridge.close()
    write_predictions(records, output)
    return records


def _metrics(errors: Sequence[float], atoms: Sequence[int]) -> dict[str, Any]:
    if not errors:
        return {
            "count": 0,
            "total_energy_mae": None,
            "total_energy_rmse": None,
            "per_atom_energy_mae": None,
            "per_atom_energy_rmse": None,
        }
    error = np.asarray(errors, dtype=np.float64)
    per_atom = error / np.asarray(atoms, dtype=np.float64)
    return {
        "count": len(errors),
        "total_energy_mae": float(np.mean(np.abs(error))),
        "total_energy_rmse": float(np.sqrt(np.mean(error * error))),
        "per_atom_energy_mae": float(np.mean(np.abs(per_atom))),
        "per_atom_energy_rmse": float(np.sqrt(np.mean(per_atom * per_atom))),
    }


def evaluate_predictions(
    frames: Sequence[ReferenceFrame],
    records: Sequence[Mapping[str, Any]],
    *,
    expected_provenance: Mapping[str, Any] | None = None,
    dataset: ReferenceDataset | None = None,
    splits: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Recompute errors offline against every externally expected frame ID."""

    expected = {frame.frame_id: frame for frame in frames}
    if len(expected) != len(frames) or not expected:
        raise ValueError("expected frames must be nonempty with unique IDs")
    by_id: dict[str, Mapping[str, Any]] = {}
    provenance = None
    calibration = None
    for record in records:
        frame_id = record.get("frame_id")
        if not isinstance(frame_id, str) or frame_id not in expected:
            raise ValueError(f"unknown prediction frame ID: {frame_id!r}")
        if frame_id in by_id:
            raise ValueError(f"duplicate prediction frame ID: {frame_id}")
        if record.get("format") != FORMAT or record.get("schema_version") != VERSION:
            raise ValueError("unsupported prediction record format/version")
        frame = expected[frame_id]
        if record.get("structure_sha256") != structure_hash(frame):
            raise ValueError(f"prediction geometry identity mismatch for {frame_id}")
        if record.get("group_id") != frame.group_id or record.get("natom") != len(
            frame.atomic_numbers
        ):
            raise ValueError(f"prediction structure identity mismatch for {frame_id}")
        if (
            record.get("charge") != frame.charge
            or record.get("multiplicity") != frame.multiplicity
        ):
            raise ValueError(f"prediction electronic state mismatch for {frame_id}")
        if (
            record.get("units", {}).get("energy") != "hartree"
            or record.get("energy_kind") != "total"
        ):
            raise ValueError("predictions must contain total energies in Hartree")
        if record.get("electronic_temperature_kelvin") != 0.0:
            raise ValueError("prediction record is not at zero electronic temperature")
        if frame.electronic_temperature != 0.0:
            raise ValueError("reference label is not at zero electronic temperature")
        current = record.get("provenance")
        if not isinstance(current, dict):
            raise ValueError("predictions require provenance")
        validate_calibration(
            record.get("calibration"), frames=frames, provenance=current,
            dataset=dataset, splits=splits,
        )
        if set(current.get("expected_frame_ids", [])) != set(expected):
            raise ValueError(
                "prediction expected IDs differ from the requested evaluation"
            )
        if len(current.get("expected_frame_ids", [])) != len(expected):
            raise ValueError("duplicate expected IDs in prediction provenance")
        if provenance is None:
            provenance = current
            calibration = record.get("calibration")
        elif provenance != current or calibration != record.get("calibration"):
            raise ValueError(
                "prediction records have inconsistent "
                "model/settings/calibration identity"
            )
        if expected_provenance and any(
            current.get(k) != v for k, v in expected_provenance.items()
        ):
            raise ValueError(
                "prediction dataset/split identity differs from requested evaluation"
            )
        routes = record.get("predictions")
        if not isinstance(routes, dict) or set(routes) != set(ROUTES):
            raise ValueError(
                "predictions must retain raw, calibrated and learned routes"
            )
        for route, result in routes.items():
            if not isinstance(result, dict) or result.get("status") not in {
                "success",
                "failed",
            }:
                raise ValueError(f"invalid {route} prediction status")
            if result["status"] == "success":
                energy = result.get("energy")
                if (
                    isinstance(energy, bool)
                    or not isinstance(energy, (int, float))
                    or not math.isfinite(energy)
                ):
                    raise ValueError(
                        "successful prediction requires finite numeric energy"
                    )
                if (
                    result.get("scc_converged") is not True
                    or result.get("scc_status") != 0
                ):
                    raise ValueError(
                        "successful prediction has invalid SCC convergence/status"
                    )
                iterations = result.get("scc_iterations")
                if type(iterations) is not int or iterations < 1:
                    raise ValueError(
                        "successful prediction requires positive SCC iterations"
                    )
                if (
                    result.get("scc_validation") != "strict"
                    or result.get("scc_valid") is not True
                ):
                    raise ValueError(
                        "successful prediction must retain strict SCC validity"
                    )
                metadata = result.get("metadata")
                if not isinstance(metadata, dict):
                    raise ValueError("successful prediction requires native metadata")
                try:
                    _validate_success_metadata(metadata, current.get("scc_settings"))
                except SCCValidationError as error:
                    raise ValueError(str(error)) from error
            elif result.get("energy") is not None or not result.get("failure_reason"):
                raise ValueError(
                    "failed prediction must retain its reason and no usable energy"
                )
        initial = record["calibration"]
        offsets = initial["offsets_hartree"]
        if routes["calibrated"]["status"] == "success":
            if routes["raw"]["status"] != "success":
                raise ValueError(
                    "calibrated baseline cannot succeed without raw baseline"
                )
            offset = sum(offsets.get(str(int(z)), 0.0) for z in frame.atomic_numbers)
            expected_energy = routes["raw"]["energy"] + offset
            if not math.isfinite(expected_energy) or not math.isclose(
                routes["calibrated"]["energy"],
                expected_energy,
                rel_tol=1e-13,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "calibrated energy differs from raw plus initial offsets"
                )
        by_id[frame_id] = record
    success = {
        route: {
            frame_id
            for frame_id, record in by_id.items()
            if record["predictions"][route]["status"] == "success"
        }
        for route in ROUTES
    }
    labeled = {
        frame_id for frame_id, frame in expected.items() if frame.energy is not None
    }
    common = set.intersection(*success.values())
    report: dict[str, Any] = {
        "schema_version": 1,
        "units": "hartree",
        "expected_count": len(expected),
        "expected_frame_ids": list(expected),
        "labeled_count": len(labeled),
        "missing_frame_ids": sorted(set(expected) - set(by_id)),
        "metrics_condition": "conditional on successful labeled predictions",
        "common_success_frame_ids": sorted(common),
        "common_success_labeled_frame_ids": sorted(common & labeled),
        "provenance": provenance,
        "calibration": calibration,
        "routes": {},
        "scope": (
            "energy-only tiny-set evaluation; "
            "no general accuracy or novelty claim"
        ),
    }
    for route in ROUTES:
        ids = sorted(success[route] & labeled)
        common_ids = sorted(common & labeled)

        def summarize(selected: list[str], route: str = route) -> dict[str, Any]:
            return _metrics(
                [
                    by_id[i]["predictions"][route]["energy"] - expected[i].energy
                    for i in selected
                ],
                [len(expected[i].atomic_numbers) for i in selected],
            )

        failures = {
            i: record["predictions"][route]["failure_reason"]
            for i, record in by_id.items()
            if record["predictions"][route]["status"] == "failed"
        }
        iterations = [
            by_id[i]["predictions"][route]["scc_iterations"]
            for i in sorted(success[route])
        ]
        report["routes"][route] = {
            "success_count": len(success[route]),
            "coverage": len(success[route]) / len(expected),
            "failed_frame_ids": sorted(failures),
            "failures": failures,
            "missing_frame_ids": report["missing_frame_ids"],
            "scc_iterations": iterations,
            "scc_iterations_total": sum(iterations),
            "conditional_metrics": summarize(ids),
            "common_success_metrics": summarize(common_ids),
        }
    report["complete_coverage"] = all(
        len(ids) == len(expected) for ids in success.values()
    )
    return report
