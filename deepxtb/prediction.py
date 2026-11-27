"""Saved-model prediction and offline coverage-aware evaluation.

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
VERSION = 2


def _force_request(
    request_forces: bool, force_mode: str, finite_difference_step: float
) -> dict[str, Any]:
    if type(request_forces) is not bool:
        raise ValueError("request_forces must be a boolean")
    if force_mode not in {"native", "finite_difference"}:
        raise ValueError("force_mode must be native or finite_difference")
    if (
        isinstance(finite_difference_step, bool)
        or not isinstance(finite_difference_step, (int, float))
        or not math.isfinite(finite_difference_step)
        or finite_difference_step <= 0
    ):
        raise ValueError("finite_difference_step must be finite and positive in bohr")
    return {
        "requested": request_forces,
        "forward_mode": force_mode if request_forces else "none",
        "parameter_gradient_mode": (
            "finite_difference_total_scc" if request_forces else "none"
        ),
        "finite_difference_step_bohr": (
            float(finite_difference_step) if request_forces else None
        ),
    }


def _execution_identity(
    bundle: RadialInferenceBundle, requested: str
) -> dict[str, Any]:
    """Observe reconstructed tensors rather than infer execution from a request."""

    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as error:
        raise ValueError("nn_device must be cpu, cuda, or cuda:N") from error
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cpu" and device.index is not None
    ):
        raise ValueError("nn_device must be cpu, cuda, or cuda:N")
    parameter = next(bundle.model.parameters())
    actual = parameter.device
    if actual.type != device.type or (
        device.index is not None and actual.index != device.index
    ):
        raise ValueError("reconstructed NN device differs from the requested device")
    if parameter.dtype not in {torch.float32, torch.float64}:
        raise ValueError("prediction NN precision must be float32 or float64")
    for tensor in bundle.model.state_dict().values():
        if tensor.device != actual or (
            tensor.is_floating_point() and tensor.dtype != parameter.dtype
        ):
            raise ValueError(
                "prediction NN tensors have inconsistent placement/precision"
            )
    if bundle.config.native_backend != "cpu":
        raise ValueError("saved-model prediction currently requires CPU SCC")
    return {
        "nn_device": requested,
        "actual_nn_device": str(actual),
        "scc_backend": "cpu",
        "actual_scc_backend": "cpu",
        "nn_precision": str(parameter.dtype).removeprefix("torch."),
        "native_precision": "float64",
        "route": "gpu_nn_cpu_scc" if actual.type == "cuda" else "cpu_reference",
        "artifact_nn_device": "cpu",
        "torch_version": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
    }


def _forces(value: object, natom: int) -> list[list[float]]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    try:
        array = np.asarray(value)
        if array.shape != (natom, 3) or array.dtype.kind not in "fiu":
            raise ValueError("requested forces must have shape (natom, 3)")
        if any(
            isinstance(item, (bool, np.bool_))
            for item in np.asarray(value, dtype=object).flat
        ):
            raise ValueError("requested forces cannot contain booleans")
        with np.errstate(over="ignore", invalid="ignore"):
            array = array.astype(np.float64)
        if not np.isfinite(array).all():
            raise ValueError("requested forces must be finite")
    except (TypeError, RuntimeError) as error:
        raise ValueError("requested forces must be finite numeric arrays") from error
    return array.tolist()


def _require_nn_tensor(
    value: object, execution: Mapping[str, Any], *, name: str
) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or str(value.device) != execution["actual_nn_device"]
        or str(value.dtype) != "torch." + execution["nn_precision"]
    ):
        raise ValueError(f"learned {name} left the requested NN device/precision")


def _validate_execution(provenance: Mapping[str, Any]) -> None:
    execution = provenance.get("execution")
    if not isinstance(execution, dict):
        raise ValueError("prediction requires explicit NN/SCC execution provenance")
    requested = execution.get("nn_device")
    actual = execution.get("actual_nn_device")
    if not isinstance(requested, str) or not isinstance(actual, str):
        raise ValueError("prediction execution devices must be explicit strings")
    try:
        desired, observed = torch.device(requested), torch.device(actual)
    except (RuntimeError, ValueError) as error:
        raise ValueError("invalid prediction NN execution device") from error
    if (
        desired.type not in {"cpu", "cuda"}
        or observed.type != desired.type
        or (desired.type == "cpu" and desired.index is not None)
        or (observed.type == "cpu" and observed.index is not None)
        or (observed.type == "cuda" and observed.index is None)
        or (desired.index is not None and observed.index != desired.index)
        or execution.get("scc_backend") != "cpu"
        or execution.get("actual_scc_backend") != "cpu"
        or execution.get("native_precision") != "float64"
        or execution.get("nn_precision") not in {"float32", "float64"}
        or (observed.type == "cuda" and execution.get("nn_precision") != "float64")
        or execution.get("route") != (
            "gpu_nn_cpu_scc" if observed.type == "cuda" else "cpu_reference"
        )
    ):
        raise ValueError("prediction requested/actual execution is incompatible")
    if provenance.get("execution_sha256") != canonical_hash(execution):
        raise ValueError("prediction execution hash mismatch")
    request = provenance.get("force_request")
    if not isinstance(request, dict) or set(request) != {
        "requested", "forward_mode", "parameter_gradient_mode",
        "finite_difference_step_bohr",
    }:
        raise ValueError("prediction requires an explicit force request")
    expected = _force_request(
        request["requested"],
        request["forward_mode"] if request["requested"] else "native",
        request["finite_difference_step_bohr"] if request["requested"] else 1e-4,
    )
    if request != expected:
        raise ValueError("prediction force request is incompatible")
    if provenance.get("force_request_sha256") != canonical_hash(request):
        raise ValueError("prediction force request hash mismatch")
    for value, digest in (
        ("scc_settings", "settings_sha256"),
        ("representation", "representation_sha256"),
        ("bundle_sha256", "model_sha256"),
    ):
        if not isinstance(provenance.get(value), dict) or (
            provenance.get(digest) != canonical_hash(provenance[value])
        ):
            raise ValueError(f"prediction {value} identity hash mismatch")
    representation = provenance["representation"]
    descriptor = representation.get("descriptor_config")
    parameters = representation.get("descriptor_parameters")
    projection = representation.get("projection_parameters")
    if (
        not isinstance(descriptor, dict)
        or set(descriptor) != {
            "mode", "descriptor_id", "projection_id", "scale",
            "charge_orders", "spin_orders",
        }
        or not isinstance(parameters, dict)
        or not isinstance(projection, dict)
        or set(projection) != {"shell_sizes"}
        or descriptor.get("descriptor_id") != representation.get("descriptor_id")
        or descriptor.get("projection_id") != representation.get("projection_id")
        or any(
            descriptor.get(key) != value
            for key, value in parameters.items()
        )
    ):
        raise ValueError("declared prediction descriptor identities differ")
    identity = provenance.get("library_identity")
    if not isinstance(identity, dict) or (
        "library_sha256" in identity
        and identity["library_sha256"] != provenance.get("library_sha256")
    ):
        raise ValueError("prediction library identity hash mismatch")


def _work_summary(routes: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    available = [
        result["work"] for result in routes.values()
        if result.get("work", {}).get("status") == "complete"
    ]
    if len(available) != len(ROUTES):
        return {
            "status": "unavailable", "total_scc_solves": None,
            "known_completed_scc_solves": sum(
                item["total_scc_solves"] for item in available
            ),
            "reason": "SCC routes did not all return validated complete counts",
        }
    return {
        "status": "complete",
        **{
            key: sum(item[key] for item in available) for key in (
                "corrected_scc_solves", "baseline_scc_solves",
                "force_displaced_scc_solves", "total_scc_solves",
            )
        },
    }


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
    if (
        not isinstance(ids, list) or not ids
        or any(not isinstance(i, str) for i in ids)
    ):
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
            "scc_settings": dict(config.scc_settings),
            "library_identity": dict(config.library_identity),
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
    *,
    execution: Mapping[str, Any] | None = None,
    route: str = "learned",
    force_request: Mapping[str, Any] | None = None,
    representation: Mapping[str, Any] | None = None,
    forces: object = None,
    natom: int = 0,
) -> dict[str, Any]:
    _validate_success_metadata(metadata, settings)
    value = float(energy)
    if not math.isfinite(value):
        raise ValueError("prediction energy is not finite")
    result = {
        "status": "success",
        "energy": value,
        "scc_status": int(metadata["scc_status"]),
        "scc_converged": bool(metadata["scc_converged"]),
        "scc_iterations": int(metadata["scc_iterations"]),
        "scc_validation": metadata["scc_validation"],
        "scc_valid": metadata["scc_valid"],
        "metadata": dict(metadata),
    }
    if execution is not None:
        learned = route == "learned"
        if (
            metadata.get("scc_backend") != execution["actual_scc_backend"]
            or metadata.get("native_precision") != execution["native_precision"]
            or metadata.get("native_callback") is not learned
            or (learned and (
                metadata.get("nn_device") != execution["actual_nn_device"]
                or metadata.get("model_dtype") != "torch." + execution["nn_precision"]
            ))
        ):
            raise ValueError("native result differs from actual NN/SCC execution")
        result["execution"] = {
            "nn_device": execution["actual_nn_device"] if learned else None,
            "nn_precision": execution["nn_precision"] if learned else None,
            "scc_backend": metadata["scc_backend"],
            "native_precision": metadata["native_precision"],
            "native_callback": learned,
        }
        requested = force_request is not None and force_request["requested"]
        displaced = 6 * natom if requested and learned else 0
        counts = {
            "corrected_scc_solves": 1 + displaced if learned else 0,
            "baseline_scc_solves": 1,
            "force_displaced_scc_solves": displaced,
            "total_scc_solves": 2 + displaced if learned else 1,
        }
        if any(
            type(metadata.get(key)) is not int or metadata[key] != count
            for key, count in counts.items()
        ):
            raise ValueError(f"{route} prediction has incompatible actual SCC counts")
        if learned and (
            representation is None
            or metadata.get("representation") != representation["descriptor_config"]
            or metadata.get("projection_mode") != "native-shell"
        ):
            raise ValueError("native learned representation differs from the bundle")
        if learned:
            callback = metadata.get("callback_metadata")
            descriptor = (
                callback.get("descriptor") if isinstance(callback, dict) else None
            )
            if not isinstance(descriptor, dict) or (
                descriptor.get("shell_sizes")
                != representation["projection_parameters"]["shell_sizes"]
            ):
                raise ValueError(
                    "native learned projection widths differ from the bundle"
                )
        result["work"] = {"status": "complete", **counts}
        result["forces"] = _forces(forces, natom) if requested else None
        result["force_status"] = "success" if requested else "not_requested"
        if requested and learned and (
            metadata.get("strict_nn_forces") is not True
            or metadata.get("force_forward_mode") != force_request["forward_mode"]
            or metadata.get("force_parameter_gradient_mode")
            != force_request["parameter_gradient_mode"]
            or metadata.get("force_finite_difference_step")
            != force_request["finite_difference_step_bohr"]
        ):
            raise ValueError("learned prediction has incompatible force metadata")
    return result


def _failure(error: Exception, *, request_forces: bool = False) -> dict[str, Any]:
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
        "forces": None,
        "force_status": "failed" if request_forces else "not_requested",
        "work": {
            "status": "unavailable",
            "reason": "SCC route did not return a validated complete solve count",
        },
    }


def predict_frames(
    bundle: RadialInferenceBundle,
    frames: Sequence[ReferenceFrame],
    *,
    bridge: object,
    provenance: Mapping[str, Any],
    calibration: Mapping[str, Any],
    request_forces: bool = False,
    force_mode: str = "native",
    finite_difference_step: float = 1e-4,
) -> list[dict[str, Any]]:
    """Run raw and learned SCC independently, retaining each route's failures."""

    if len({frame.frame_id for frame in frames}) != len(frames):
        raise ValueError("prediction frame IDs must be unique")
    force_request = _force_request(request_forces, force_mode, finite_difference_step)
    execution = provenance.get("execution")
    if execution is not None:
        _validate_execution(provenance)
        if provenance["force_request"] != force_request:
            raise ValueError("prediction arguments differ from force provenance")
    elif request_forces:
        raise ValueError("force prediction requires explicit execution provenance")
    backend = XTBloomBackend(sc_bridge=bridge)
    records = []
    for frame in frames:
        structure = frame.as_structure_input()
        routes: dict[str, dict[str, Any]] = {}
        try:
            # Keep density autodiff enabled while native callbacks form dE/dD.
            with torch.enable_grad():
                baseline = bridge.baseline_singlepoint(
                    structure, **({"request_forces": True} if request_forces else {})
                )
            routes["raw"] = _success(
                baseline.energy,
                baseline.metadata,
                bundle.config.scc_settings,
                execution=execution, route="raw", force_request=force_request,
                forces=getattr(baseline, "forces", None),
                natom=len(frame.atomic_numbers),
            )
        except (RuntimeError, ValueError, SCCValidationError) as error:
            routes["raw"] = _failure(error, request_forces=request_forces)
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
                if execution is not None:
                    routes["calibrated"]["work"] = {
                        "status": "complete", "reused_route": "raw",
                        "corrected_scc_solves": 0, "baseline_scc_solves": 0,
                        "force_displaced_scc_solves": 0, "total_scc_solves": 0,
                    }
            else:
                routes["calibrated"] = _failure(
                    ValueError("initial calibration produced nonfinite energy"),
                    request_forces=request_forces,
                )
        else:
            routes["calibrated"] = dict(routes["raw"])
        try:
            with torch.enable_grad():
                corrected = bridge.self_consistent_torch(
                    structure,
                    correction_model=bundle.model,
                    backend=backend,
                    request_forces=request_forces,
                )
            if execution is not None:
                _require_nn_tensor(corrected.energy, execution, name="energy")
                if request_forces:
                    _require_nn_tensor(
                        getattr(corrected, "forces", None), execution, name="forces"
                    )
            routes["learned"] = _success(
                corrected.energy.detach().cpu(),
                corrected.metadata,
                bundle.config.scc_settings,
                execution=execution, force_request=force_request,
                representation=provenance.get("representation"),
                forces=getattr(corrected, "forces", None),
                natom=len(frame.atomic_numbers),
            )
        except (RuntimeError, ValueError, SCCValidationError) as error:
            routes["learned"] = _failure(error, request_forces=request_forces)
        records.append(
            {
                "format": FORMAT,
                "schema_version": VERSION if execution is not None else 1,
                "frame_id": frame.frame_id,
                "structure_sha256": structure_hash(frame),
                "group_id": frame.group_id,
                "natom": len(frame.atomic_numbers),
                "charge": frame.charge,
                "multiplicity": frame.multiplicity,
                "units": {
                    "energy": "hartree", "positions": "bohr",
                    **({"forces": "hartree/bohr"} if request_forces else {}),
                },
                "energy_kind": "total",
                "electronic_temperature_kelvin": 0.0,
                "forces": None,
                "force_status": (
                    "requested per route" if request_forces else "not_requested"
                ),
                "provenance": dict(provenance),
                "calibration": dict(calibration),
                "predictions": routes,
                **({"work": _work_summary(routes)} if execution is not None else {}),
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
    nn_device: str = "cpu",
    request_forces: bool = False,
    force_mode: str = "native",
    finite_difference_step: float = 1e-4,
    bridge_factory: Callable[..., object] | None = None,
) -> list[dict[str, Any]]:
    """Load safe assets and predict; an explicit library is always required."""

    if Path(output).exists():
        raise FileExistsError(f"refusing to overwrite predictions: {output}")
    force_request = _force_request(request_forces, force_mode, finite_difference_step)
    bundle = load_radial_inference_bundle(bundle_path, device=nn_device)
    execution = _execution_identity(bundle, nn_device)
    if request_forces:
        bundle.validate_force_contract()
    dataset = load_reference_dataset(manifest)
    frames, resolved_splits = select_frames(
        dataset, partition=partition, splits=splits
    )
    if float(bundle.config.scc_settings["electronic_temperature"]) != 0.0:
        raise ValueError("saved-model prediction requires zero electronic temperature")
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
    bundle_hashes = {
        "metadata_sha256": file_hash(Path(bundle_path) / "metadata.json"),
        "weights_sha256": file_hash(Path(bundle_path) / "weights.npz"),
    }
    representation = {
        "descriptor_id": bundle.config.descriptor_id,
        "projection_id": bundle.config.projection_id,
        "descriptor_parameters": dict(bundle.config.descriptor_parameters),
        "descriptor_config": bundle.config.descriptor_config.to_dict(),
        "projection_parameters": dict(bundle.config.projection_parameters),
        "n_radial": bundle.config.n_radial,
        "cutoff_bohr": bundle.config.cutoff,
    }
    provenance = {
        **identity,
        "bundle_sha256": bundle_hashes,
        "model_sha256": canonical_hash(bundle_hashes),
        "library_sha256": file_hash(library_path),
        "library_identity": dict(bundle.config.library_identity),
        "scc_settings": dict(bundle.config.scc_settings),
        "settings_sha256": canonical_hash(bundle.config.scc_settings),
        "representation": representation,
        "representation_sha256": canonical_hash(representation),
        "execution": execution,
        "execution_sha256": canonical_hash(execution),
        "force_request": force_request,
        "force_request_sha256": canonical_hash(force_request),
        "partition": partition,
        "split_sha256": canonical_hash(resolved_splits),
        "expected_frame_ids": [frame.frame_id for frame in frames],
    }
    factory = bundle.make_bridge if bridge_factory is None else bridge_factory
    bridge = factory(
        library_path=library_path,
        **({
            "force_mode": force_mode,
            "finite_difference_step": finite_difference_step,
        } if request_forces else {}),
    )
    try:
        records = predict_frames(
            bundle,
            frames,
            bridge=bridge,
            provenance=provenance,
            calibration=calibration,
            request_forces=request_forces,
            force_mode=force_mode,
            finite_difference_step=finite_difference_step,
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
    record_version = None
    for record in records:
        frame_id = record.get("frame_id")
        if not isinstance(frame_id, str) or frame_id not in expected:
            raise ValueError(f"unknown prediction frame ID: {frame_id!r}")
        if frame_id in by_id:
            raise ValueError(f"duplicate prediction frame ID: {frame_id}")
        version = record.get("schema_version")
        if (
            record.get("format") != FORMAT
            or type(version) is not int or version not in {1, VERSION}
        ):
            raise ValueError("unsupported prediction record format/version")
        if record_version is not None and record_version != version:
            raise ValueError("prediction records have inconsistent schema versions")
        record_version = version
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
        if version == VERSION:
            _validate_execution(current)
        elif current.get("force_request", {}).get("requested"):
            raise ValueError("legacy energy records cannot request forces")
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
                if version == VERSION:
                    checked = _success(
                        energy, metadata, current["scc_settings"],
                        execution=current["execution"],
                        route="raw" if route == "calibrated" else route,
                        force_request=current["force_request"],
                        representation=current["representation"],
                        forces=result.get("forces"), natom=len(frame.atomic_numbers),
                    )
                    if any(result.get(key) != checked[key] for key in (
                        "execution", "forces", "force_status",
                    )):
                        raise ValueError(
                            "prediction route execution/force evidence differs"
                        )
                    work = checked["work"] if route != "calibrated" else {
                        "status": "complete", "reused_route": "raw",
                        "corrected_scc_solves": 0, "baseline_scc_solves": 0,
                        "force_displaced_scc_solves": 0, "total_scc_solves": 0,
                    }
                    if result.get("work") != work:
                        raise ValueError(
                            "prediction route has invalid actual SCC work"
                        )
            elif result.get("energy") is not None or not result.get("failure_reason"):
                raise ValueError(
                    "failed prediction must retain its reason and no usable energy"
                )
            elif version == VERSION and (
                result.get("forces") is not None
                or result.get("work", {}).get("status") != "unavailable"
            ):
                raise ValueError(
                    "failed prediction must retain no usable forces or exact work"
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
            if version == VERSION and (
                routes["calibrated"].get("forces") != routes["raw"].get("forces")
            ):
                raise ValueError("constant calibration offsets cannot change forces")
        if version == VERSION:
            if current["force_request"]["requested"] and (
                record.get("units", {}).get("forces") != "hartree/bohr"
            ):
                raise ValueError("requested force units must be Hartree/bohr")
            if record.get("work") != _work_summary(routes):
                raise ValueError("prediction overall actual SCC work mismatch")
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
    forces_requested = bool(
        provenance is not None and provenance.get("force_request", {}).get("requested")
    )
    force_labeled = {
        frame_id for frame_id, frame in expected.items() if frame.forces is not None
    }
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
            "tiny-set energy/optional force evaluation; "
            "no general accuracy or novelty claim"
        ),
        "force_evaluation": {
            "requested": forces_requested,
            "units": "hartree/bohr" if forces_requested else None,
            "labeled_count": len(force_labeled) if forces_requested else 0,
            "metrics_condition": (
                "conditional on successful requested force predictions with labels"
            ),
            "common_success_labeled_frame_ids": (
                sorted(common & force_labeled) if forces_requested else []
            ),
        },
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
        if forces_requested:
            def force_metrics(
                selected: list[str], route: str = route
            ) -> dict[str, Any]:
                errors = [
                    np.asarray(
                        by_id[i]["predictions"][route]["forces"], dtype=np.float64
                    )
                    - expected[i].forces for i in selected
                ]
                if not errors:
                    return {
                        "frame_count": 0, "component_count": 0,
                        "force_mae": None, "force_rmse": None,
                    }
                values = np.concatenate([item.reshape(-1) for item in errors])
                return {
                    "frame_count": len(selected), "component_count": len(values),
                    "force_mae": float(np.mean(np.abs(values))),
                    "force_rmse": float(np.sqrt(np.mean(values * values))),
                }

            report["routes"][route]["forces"] = {
                "success_count": len(success[route]),
                "coverage": len(success[route]) / len(expected),
                "failed_frame_ids": sorted(failures),
                "missing_frame_ids": report["missing_frame_ids"],
                "conditional_metrics": force_metrics(
                    sorted(success[route] & force_labeled)
                ),
                "common_success_metrics": force_metrics(
                    sorted(common & force_labeled)
                ),
            }
    work_records = [record.get("work") for record in by_id.values()]
    if work_records and all(isinstance(item, dict) for item in work_records):
        complete = len(by_id) == len(expected) and all(
            item["status"] == "complete" for item in work_records
        )
        report["work"] = {
            "status": "complete" if complete else "unavailable",
            "total_scc_solves": (
                sum(item["total_scc_solves"] for item in work_records)
                if complete else None
            ),
            "per_frame": {
                frame_id: record["work"] for frame_id, record in by_id.items()
            },
        }
    report["complete_coverage"] = all(
        len(ids) == len(expected) for ids in success.values()
    )
    return report
