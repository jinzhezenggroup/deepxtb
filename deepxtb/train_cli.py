"""Configuration-driven GPU NN / CPU SCC training and CPU references.

Run ``python -m deepxtb.train_cli --help``. This bounded reference command
uses the existing checked serial-ragged training step and safe radial bundle;
force supervision uses the complete-SCC numerical reference, not an analytic
mixed-response approximation. Optimizer resume is unsupported.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .backend import (
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    _require_strict_scc_metadata,
)
from .bundle import (
    RadialInferenceBundle,
    RadialInferenceConfig,
    save_radial_inference_bundle,
)
from .dataset import fit_atomic_energy_offsets
from .descriptor import PDMDescriptorConfig
from .geometry import radial_feature_dim
from .model import DeepXTBDPA4Model
from .native_config import NATIVE_ABI_VERSION, inspect_native_library
from .reference_data import ReferenceDataset, ReferenceFrame, load_reference_dataset
from .training import scc_train_batch_step


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _keys(value: object, expected: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} requires exactly {sorted(expected)}")
    return value


def _integer(value: object, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _positive(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _objective(config: dict) -> dict:
    if config["format"] == "deepxtb.energy_training":
        return {
            "energy_weight": 1.0, "force_weight": 0.0,
            "force_mode": "finite_difference",
            "force_parameter_gradient_mode": "finite_difference_total_scc",
            "finite_difference_step": 1.0e-4,
        }
    value = _keys(config["objective"], {
        "energy_weight", "force_weight", "force_mode",
        "force_parameter_gradient_mode", "finite_difference_step",
    }, "objective")
    for key in ("energy_weight", "force_weight"):
        weight = value[key]
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if value["energy_weight"] == value["force_weight"] == 0:
        raise ValueError("at least one objective weight must be positive")
    if value["force_mode"] not in {"finite_difference", "native"}:
        raise ValueError("force_mode must be finite_difference or native")
    if value["force_parameter_gradient_mode"] != "finite_difference_total_scc":
        raise ValueError("force gradients require finite_difference_total_scc")
    _positive(value["finite_difference_step"], "finite_difference_step")
    return dict(value)


def _path(value: object, parent: Path, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty path string")
    return (parent / value).resolve()


def _execution(value: object) -> tuple[torch.device, dict]:
    """Resolve an explicit NN route; never turn an unavailable GPU into CPU.

    Recorded actual fields are observational: replay resolves the request again
    on its current host rather than trusting hardware information in a saved run.
    """
    if not isinstance(value, dict) or not {
        "nn_device", "scc_backend"
    } <= set(value) or set(value) - {
        "nn_device", "scc_backend", "actual_nn_device", "actual_scc_backend"
    }:
        raise ValueError("execution requires nn_device and scc_backend")
    requested = value["nn_device"]
    if not isinstance(requested, str):
        raise ValueError("execution.nn_device must be cpu, cuda, or cuda:N")
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as error:
        raise ValueError("execution.nn_device must be cpu, cuda, or cuda:N") from error
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cpu" and device.index is not None
    ):
        raise ValueError("execution.nn_device must be cpu, cuda, or cuda:N")
    if value["scc_backend"] != "cpu":
        raise ValueError("training execution.scc_backend currently requires cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA NN training requested but CUDA is unavailable")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA NN device index is unavailable: {index}")
        device = torch.device("cuda", index)
    return device, {
        "nn_device": requested, "scc_backend": "cpu",
        "actual_nn_device": str(device), "actual_scc_backend": "cpu",
    }


def _execution_identity(device: torch.device, execution: dict) -> dict:
    result = {
        **execution,
        "route": "gpu_nn_cpu_scc" if device.type == "cuda" else "cpu_reference",
        "precision": "float64", "torch_cuda": torch.version.cuda,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "artifact_nn_device": "cpu",
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result["gpu"] = {
            "name": properties.name,
            "compute_capability": [properties.major, properties.minor],
            "total_memory_bytes": properties.total_memory,
        }
    else:
        result["gpu"] = None
    return result


def _validated_splits(dataset: ReferenceDataset, raw: object) -> dict[str, list[str]]:
    splits = _keys(raw, {"train", "validation", "test"}, "splits")
    by_id = {frame.frame_id: frame for frame in dataset}
    seen: set[str] = set()
    group_partition: dict[str, str] = {}
    elements: dict[str, set[int]] = {}
    for partition, frame_ids in splits.items():
        if not isinstance(frame_ids, list) or not frame_ids:
            raise ValueError(f"split {partition} must be a nonempty frame-ID array")
        elements[partition] = set()
        for frame_id in frame_ids:
            if not isinstance(frame_id, str) or frame_id not in by_id:
                raise ValueError(f"unknown split frame ID: {frame_id!r}")
            if frame_id in seen:
                raise ValueError(f"duplicate split frame ID: {frame_id}")
            seen.add(frame_id)
            frame = by_id[frame_id]
            previous = group_partition.setdefault(frame.group_id, partition)
            if previous != partition:
                raise ValueError(f"molecule group crosses splits: {frame.group_id}")
            elements[partition].update(int(z) for z in frame.atomic_numbers)
    if seen != set(by_id):
        raise ValueError("splits must cover every manifest frame exactly once")
    if not (elements["validation"] | elements["test"]) <= elements["train"]:
        raise ValueError("validation/test elements must occur in training")
    return {key: list(value) for key, value in splits.items()}


def _dataset_identity(manifest: Path) -> dict[str, str]:
    raw = manifest.read_bytes()
    records = json.loads(raw)["records"]
    arrays = {
        entry["arrays"]: _sha256((manifest.parent / entry["arrays"]).read_bytes())
        for entry in records
    }
    manifest_hash = _sha256(raw)
    return {
        "manifest_sha256": manifest_hash,
        "dataset_sha256": _sha256(_canonical({
            "manifest_sha256": manifest_hash, "arrays_sha256": arrays,
        })),
    }


def _model_identity(model: DeepXTBDPA4Model) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(_canonical(list(value.shape)))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _git_identity(directory: Path) -> dict[str, object]:
    result: dict[str, object] = {"commit": None, "dirty": None}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        result["dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(directory), "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def _structure(frame: ReferenceFrame) -> StructureInput:
    return StructureInput(
        frame.atomic_numbers, frame.positions,
        charge=frame.charge, multiplicity=frame.multiplicity,
    )


def _check_result(
    metadata: dict, frame: ReferenceFrame, *, nn_device: torch.device | None = None
) -> None:
    """Check SCC evidence and, when training, the expected execution route.

    Offline feedback evaluation reuses this SCC contract for historical records
    that predate device metadata. The trainer always supplies its actual model
    device, so new optimizer updates also require explicit execution evidence.
    """
    _require_strict_scc_metadata(
        metadata, member=frame.frame_id, consumer="CPU energy trainer"
    )
    if (
        metadata.get("scc_validation") != "strict"
        or metadata.get("scc_valid") is not True
        or metadata.get("scc_converged") is not True
        or metadata.get("scc_status") != 0
    ):
        raise ValueError(f"{frame.frame_id}: missing strict SCC convergence evidence")
    if (
        metadata.get("energy_kind") != "internal_energy"
        or metadata.get("energy_unit") != "hartree"
        or metadata.get("native_electronic_temperature") != 0.0
    ):
        raise ValueError(f"{frame.frame_id}: incompatible SCC energy/temperature")
    _integer(metadata.get("scc_iterations"), "scc_iterations")
    if nn_device is not None and (
        metadata.get("scc_backend") != "cpu"
        or metadata.get("native_precision") != "float64"
        or metadata.get("nn_device") != str(nn_device)
    ):
        raise ValueError(f"{frame.frame_id}: incompatible actual NN/SCC execution")


def _solve_record(metadata: dict, frame: ReferenceFrame, objective: dict) -> dict:
    force_active = objective["force_weight"] > 0
    displaced = 6 * len(frame.atomic_numbers) if force_active else 0
    expected = {
        "corrected_scc_solves": 1 + displaced, "baseline_scc_solves": 1,
        "force_displaced_scc_solves": displaced, "total_scc_solves": 2 + displaced,
    }
    if force_active:
        if (
            metadata.get("force_forward_mode") != objective["force_mode"]
            or metadata.get("force_parameter_gradient_mode")
            != objective["force_parameter_gradient_mode"]
            or metadata.get("force_finite_difference_step")
            != objective["finite_difference_step"]
            or metadata.get("strict_nn_forces") is not True
        ):
            raise ValueError(
                f"{frame.frame_id}: incompatible force derivative metadata"
            )
        for key, value in expected.items():
            if type(metadata.get(key)) is not int or metadata[key] != value:
                raise ValueError(f"{frame.frame_id}: invalid actual SCC count {key}")
    return {
        **{key: metadata.get(key, value) for key, value in expected.items()},
        "nn_device": metadata["nn_device"],
        "scc_backend": metadata["scc_backend"],
        "native_precision": metadata["native_precision"],
        "force_forward_mode": metadata.get("force_forward_mode", "none"),
        "force_parameter_gradient_mode": metadata.get(
            "force_parameter_gradient_mode", "none"
        ),
        "force_finite_difference_step": metadata.get("force_finite_difference_step"),
    }


class _ObservedBatchBridge:
    """Record the existing batch helper's solves without retaining graphs."""

    def __init__(self, bridge: Any, objective: dict) -> None:
        self.bridge = bridge
        self.objective = objective
        self.frames: list[ReferenceFrame] = []
        self.records: list[dict] = []

    def self_consistent_torch_batch(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        result = self.bridge.self_consistent_torch_batch(*args, **kwargs)
        self.last_wall_seconds = time.perf_counter() - started
        parameter = next(self.bridge.model.parameters())
        if (
            result.energies.device != parameter.device
            or result.energies.dtype != parameter.dtype
        ):
            raise ValueError("SCC energy batch left the NN training device/precision")
        if self.objective["force_weight"] > 0 and (
            result.forces is None
            or result.forces.device != parameter.device
            or result.forces.dtype != parameter.dtype
            or result.atom_mask is None
            or result.atom_mask.device != parameter.device
        ):
            raise ValueError("SCC force batch left the NN training device/precision")
        if len(result.metadata) != len(self.frames):
            raise ValueError("SCC batch returned incomplete member metadata")
        for frame, metadata in zip(self.frames, result.metadata, strict=True):
            _check_result(
                metadata, frame, nn_device=next(self.bridge.model.parameters()).device
            )
            self.records.append({
                "frame_id": frame.frame_id,
                "scc_iterations": int(metadata["scc_iterations"]),
                "scc_status": 0,
                **_solve_record(metadata, frame, self.objective),
            })
        return result


def _validation(
    model: DeepXTBDPA4Model, bridge: Any, backend: XTBloomBackend,
    frames: list[ReferenceFrame],
    objective: dict,
) -> dict[str, object]:
    # NN potential construction needs autograd even during evaluation.
    model.eval()
    records = []
    force_errors = []
    force_active = objective["force_weight"] > 0
    with torch.enable_grad():
        for frame in frames:
            started = time.perf_counter()
            result = bridge.self_consistent_torch(
                _structure(frame), correction_model=model, backend=backend,
                request_forces=force_active,
            )
            parameter = next(model.parameters())
            if (
                result.energy.device != parameter.device
                or result.energy.dtype != parameter.dtype
            ):
                raise ValueError("validation SCC energy left the NN device/precision")
            _check_result(
                result.metadata, frame, nn_device=next(model.parameters()).device
            )
            prediction = float(result.energy.detach().cpu())
            if not math.isfinite(prediction):
                raise ValueError(f"{frame.frame_id}: nonfinite validation energy")
            row = {
                "frame_id": frame.frame_id,
                "energy_hartree": prediction,
                "reference_energy_hartree": frame.energy,
                "scc_iterations": int(result.metadata["scc_iterations"]),
                "scc_status": 0,
                "wall_seconds": time.perf_counter() - started,
                **_solve_record(result.metadata, frame, objective),
            }
            if force_active:
                if result.forces is None:
                    raise ValueError(f"{frame.frame_id}: missing validation forces")
                if (
                    result.forces.device != parameter.device
                    or result.forces.dtype != parameter.dtype
                ):
                    raise ValueError(
                        f"{frame.frame_id}: validation forces left "
                        "the NN device/precision"
                    )
                forces = result.forces.detach().cpu().numpy()
                if (
                    forces.shape != frame.positions.shape
                    or not np.isfinite(forces).all()
                ):
                    raise ValueError(f"{frame.frame_id}: invalid validation forces")
                force_errors.append((forces - frame.forces).reshape(-1))
                row["forces_hartree_per_bohr"] = forces.tolist()
                row["reference_forces_hartree_per_bohr"] = frame.forces.tolist()
            records.append(row)
    errors = np.array([
        row["energy_hartree"] - row["reference_energy_hartree"] for row in records
    ])
    model.train()
    energy_mse = float(np.mean(errors**2))
    force_error = np.concatenate(force_errors) if force_active else None
    force_mse = float(np.mean(force_error**2)) if force_active else 0.0
    return {
        "energy_mae_hartree": float(np.mean(np.abs(errors))),
        "energy_rmse_hartree": float(np.sqrt(np.mean(errors**2))),
        "force_mae_hartree_per_bohr": (
            float(np.mean(np.abs(force_error))) if force_active else None
        ),
        "force_rmse_hartree_per_bohr": math.sqrt(force_mse) if force_active else None,
        "force_components": 0 if force_error is None else int(force_error.size),
        "weighted_objective": (
            objective["energy_weight"] * energy_mse
            + objective["force_weight"] * force_mse
        ),
        "expected": len(frames), "successful": len(records), "failed": 0,
        "coverage": len(records) / len(frames), "records": records,
    }


def run_training(
    config_path: str | Path, *, library_path: str | Path,
    output: str | Path,
    bridge_factory: Callable[[RadialInferenceBundle, str | Path], Any] | None = None,
    library_identity: dict[str, str] | None = None,
) -> dict[str, object]:
    """Train once in a new directory; internal injection supports fake tests.

    The command-line interface always uses the native bridge and its checked
    library discovery. Injection is not exposed as a user-facing fallback.
    """
    config_path = Path(config_path).resolve()
    raw_config = json.loads(config_path.read_text())
    force_schema = (
        isinstance(raw_config, dict)
        and raw_config.get("format") == "deepxtb.scc_training"
    )
    optional_keys = {"execution"} if (
        isinstance(raw_config, dict) and "execution" in raw_config
    ) else set()
    config = _keys(raw_config, {
        "format", "version", "manifest", "splits", "inference", "head",
        "optimization", "calibration",
    } | ({"objective"} if force_schema else set()) | optional_keys, "training config")
    if (
        config["format"] not in {"deepxtb.energy_training", "deepxtb.scc_training"}
        or type(config["version"]) is not int or config["version"] != 1
    ):
        raise ValueError("unsupported SCC-training configuration version")
    objective = _objective(config)
    force_active = objective["force_weight"] > 0
    device, execution = _execution(
        config.get("execution", {"nn_device": "cuda", "scc_backend": "cpu"}),
    )
    head = _keys(config["head"], {
        "hidden_dim", "output_scale", "fit_element_constants",
    }, "head")
    _integer(head["hidden_dim"], "hidden_dim")
    _positive(head["output_scale"], "output_scale")
    if head["hidden_dim"] > 2048 or head["output_scale"] > 1.0e6:
        raise ValueError("head exceeds the safe inference-bundle size limits")
    if type(head["fit_element_constants"]) is not bool:
        raise ValueError("fit_element_constants must be boolean")
    optimization = _keys(config["optimization"], {
        "seed", "epochs", "batch_size", "learning_rate", "shuffle",
    }, "optimization")
    seed = _integer(optimization["seed"], "seed", minimum=0)
    epochs = _integer(optimization["epochs"], "epochs")
    batch_size = _integer(optimization["batch_size"], "batch_size")
    learning_rate = _positive(optimization["learning_rate"], "learning_rate")
    if type(optimization["shuffle"]) is not bool:
        raise ValueError("shuffle must be boolean")
    calibration = _keys(config["calibration"], {
        "enabled", "rank_deficient_policy",
    }, "calibration")
    if type(calibration["enabled"]) is not bool:
        raise ValueError("calibration.enabled must be boolean")
    if calibration["enabled"] and not head["fit_element_constants"]:
        raise ValueError("initial calibration requires fit_element_constants=true")
    policy = calibration["rank_deficient_policy"]
    if policy not in {"error", "minimum_norm"}:
        raise ValueError("rank_deficient_policy must be error or minimum_norm")
    manifest = _path(config["manifest"], config_path.parent, "manifest")
    dataset = load_reference_dataset(manifest, require_energy=True)
    if config["splits"] == "manifest":
        raw_splits = dataset.metadata.get("splits")
    elif isinstance(config["splits"], dict):
        raw_splits = config["splits"]
    else:
        raw_splits = json.loads(_path(
            config["splits"], config_path.parent, "splits"
        ).read_text())
    splits = _validated_splits(dataset, raw_splits)
    identities = {**_dataset_identity(manifest),
                  "split_sha256": _sha256(_canonical(splits))}
    inference = copy.deepcopy(config["inference"])
    if not isinstance(inference, dict):
        raise ValueError("inference must be an object")
    if library_identity is None:
        report = inspect_native_library(library_path, kind="cpu")
        if not report.usable:
            raise ValueError(report.describe_failure())
        library_identity = {
            "name": "xtbloom", "version": f"c-abi-{NATIVE_ABI_VERSION}",
            "library_sha256": str(report.library_sha256),
            "abi_version": str(NATIVE_ABI_VERSION),
        }
    inference["library_identity"] = dict(library_identity)
    inference_config = RadialInferenceConfig.from_dict(inference)
    if (
        inference_config.scc_settings["electronic_temperature"] != 0.0
        or inference_config.scc_settings.get("energy_kind") != "internal_energy"
    ):
        raise ValueError("energy training requires zero-temperature internal_energy")
    if inference_config.descriptor_id not in {
        "pdm-smooth-trace-v1", "pdm-smooth-trace-v2",
    }:
        raise ValueError("CPU energy training requires the smooth reference descriptor")
    if device.type == "cuda" and (
        inference_config.descriptor_id != "pdm-smooth-trace-v2"
        or inference_config.projection_id != "native-shell-active-ao-v2"
    ):
        raise ValueError("GPU NN training requires smooth V2 / active-AO V2")
    if device.type == "cuda" and (
        not set(inference_config.supported_atomic_numbers) <= {1, 6, 7, 8}
        or inference_config.supported_states != ((0, 1),)
    ):
        raise ValueError("GPU NN training supports only HCNO neutral-singlet models")
    for frame in dataset:
        if frame.energy_kind != "total" or frame.electronic_temperature != 0.0:
            raise ValueError(
                f"{frame.frame_id}: expected zero-temperature total labels"
            )
        if not set(frame.atomic_numbers) <= set(
            inference_config.supported_atomic_numbers
        ) or (frame.charge, frame.multiplicity) not in (
            inference_config.supported_states
        ):
            raise ValueError(f"{frame.frame_id}: outside the configured model domain")
    by_id = {frame.frame_id: frame for frame in dataset}
    train = [by_id[frame_id] for frame_id in splits["train"]]
    validation = [by_id[frame_id] for frame_id in splits["validation"]]
    if force_active:
        for frame in train + validation:
            if frame.forces is None:
                raise ValueError(
                    f"{frame.frame_id}: force supervision requires force labels"
                )
        warnings.warn(
            "Force supervision uses 6 * natom displaced corrected SCC solves per "
            "frame plus central and baseline solves. This is a small-system "
            "numerical reference, not scalable analytic force training.",
            UserWarning, stacklevel=2,
        )
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(inference_config.scc_settings.get("cpu_threads", 1))
    descriptor = PDMDescriptorConfig(
        mode="smooth_trace", descriptor_id=inference_config.descriptor_id,
        projection_id=inference_config.projection_id,
        **inference_config.descriptor_parameters,
    )
    model = DeepXTBDPA4Model(
        radial_feature_dim(inference_config.n_radial), inference_config.electronic_dim,
        max_atomic_number=max(inference_config.supported_atomic_numbers),
        descriptor_config=descriptor, **head,
    ).double()
    initial_parameters = {
        name: value.detach().clone() for name, value in model.named_parameters()
    }
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    resolved = {
        **config, "manifest": str(manifest), "splits": splits,
        "inference": inference_config.as_dict(),
        "execution": execution,
        **({"objective": objective} if force_schema else {}),
    }
    run_identity = {
        **identities,
        "input_config_sha256": _sha256(config_path.read_bytes()),
        "resolved_config_sha256": _sha256(_canonical(resolved)),
        "git": _git_identity(Path(__file__).resolve().parent.parent),
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "seed": seed,
        "hostname": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "invocation": {
            "config": str(config_path), "library_path": str(library_path),
            "output": str(output),
        },
        "library_identity": dict(library_identity),
        "scc_settings": dict(inference_config.scc_settings),
        "derivative_mode": "parameter_gradient_surrogate",
        "execution": _execution_identity(device, execution),
        "objective": {
            **objective,
            "energy_normalization": "mean_squared_total_energy_per_frame",
            "force_normalization": "mean_squared_error_per_real_cartesian_component",
            "energy_loss_unit": "hartree^2",
            "force_loss_unit": "(hartree/bohr)^2",
            "selection": "weighted_validation_mse",
        },
    }
    lock = Path(__file__).resolve().parent.parent / "uv.lock"
    run_identity["uv_lock_sha256"] = (
        _sha256(lock.read_bytes()) if lock.exists() else None
    )
    _write_json(output / "resolved_config.json", resolved)
    _write_json(output / "splits.json", splits)
    _write_json(output / "run_identity.json", run_identity)
    history: dict[str, Any] = {
        "status": "RUNNING", "identity": run_identity, "epochs": [],
        "best_epoch": None, "failures": [], "scc_failures": [],
        "test_partition_used_for_training_or_selection": False,
        "scc_cost_contract": {
            "differentiable_frame_native_solves": (
                "2 + 6 * natom" if force_active else 2
            ),
            "explanation": (
                "one corrected, one callback-disabled baseline, and 6*natom "
                "displaced corrected solves per force-evaluated frame"
                if force_active else
                "one corrected plus one callback-disabled baseline solve"
            ),
            "initial_calibration_baseline_solves": (
                len(train) if calibration["enabled"] else 0
            ),
            "planned_native_solves": (
                (len(train) if calibration["enabled"] else 0)
                + epochs * sum(
                    2 + (6 * len(frame.atomic_numbers) if force_active else 0)
                    for frame in train + validation
                )
            ),
            "no_force_stencils": not force_active,
        },
    }
    _write_json(output / "metrics.json", history)
    bridge = None
    stage = "construct native bridge"
    current_ids: list[str] = []
    started_run = time.perf_counter()
    try:
        bundle = RadialInferenceBundle(model=model, config=inference_config)
        bridge = (
            bridge_factory(bundle, library_path) if bridge_factory is not None
            else bundle.make_bridge(
                library_path=library_path,
                force_mode=objective["force_mode"],
                force_parameter_gradient_mode=objective["force_parameter_gradient_mode"],
                finite_difference_step=objective["finite_difference_step"],
            )
        )
        # The artifact's constructor validates its existing CPU inference
        # contract. Training then moves the same model referenced by the bridge;
        # it does not reconstruct a different model or alter native SCC placement.
        model.to(device=device)
        if {parameter.device for parameter in model.parameters()} != {device}:
            raise ValueError("model did not reach the requested NN training device")
        backend = XTBloomBackend(sc_bridge=bridge)
        stage = "training-only initial calibration"
        offsets: dict[str, float] = {}
        fit = None
        calibration_records = []
        if calibration["enabled"]:
            baselines = []
            for frame in train:
                started = time.perf_counter()
                current_ids = [frame.frame_id]
                value = float(bridge.baseline_energy(_structure(frame)))
                if not math.isfinite(value):
                    raise ValueError(f"{frame.frame_id}: nonfinite baseline")
                baselines.append(value)
                calibration_records.append({
                    "frame_id": frame.frame_id,
                    "baseline_energy_hartree": value,
                    "reference_energy_hartree": frame.energy,
                    "wall_seconds": time.perf_counter() - started,
                })
            fit = fit_atomic_energy_offsets(
                [frame.atomic_numbers for frame in train],
                [frame.energy for frame in train], baselines,
            )
            if fit.rank < len(fit.atomic_numbers) and policy == "error":
                raise ValueError(
                    f"rank-deficient calibration: rank={fit.rank}, "
                    f"elements={len(fit.atomic_numbers)}; minimum_norm requires opt-in"
                )
            offsets = {str(z): value for z, value in fit.as_dict().items()}
            with torch.no_grad():
                for z, value in fit.as_dict().items():
                    model.element_constants[z] = value
        _write_json(output / "initial_calibration.json", {
            "format": "deepxtb.initial_calibration", "version": 1,
            "fitted": calibration["enabled"], "offsets_hartree": offsets,
            "training_frame_ids": splits["train"],
            "training_group_ids": sorted({frame.group_id for frame in train}),
            "rank": None if fit is None else fit.rank,
            "number_of_elements": None if fit is None else len(fit.atomic_numbers),
            "identifiable": (
                None if fit is None else fit.rank == len(fit.atomic_numbers)
            ),
            "rank_deficient_policy": policy,
            "rms_before_hartree": None if fit is None else fit.rms_before,
            "rms_after_hartree": None if fit is None else fit.rms_after,
            "records": calibration_records,
            "library_identity": dict(library_identity),
            "scc_settings": dict(inference_config.scc_settings), **identities,
        })
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        history["training_device_evidence"] = {
            "parameter_devices": sorted({str(p.device) for p in model.parameters()}),
            "gradient_devices": [], "checked_optimizer_steps": 0,
            "active_gradient_parameters": 0,
        }

        def check_update_device(_optimizer, _args, _kwargs):
            active = [p for p in model.parameters() if p.grad is not None]
            if not active or any(
                p.device != device or p.grad.device != device for p in active
            ):
                raise ValueError(
                    "active NN parameters/gradients left the training device"
                )
            evidence = history["training_device_evidence"]
            evidence["gradient_devices"] = sorted({str(p.grad.device) for p in active})
            evidence["active_gradient_parameters"] = len(active)
            evidence["checked_optimizer_steps"] += 1

        optimizer.register_step_pre_hook(check_update_device)
        observed = _ObservedBatchBridge(bridge, objective)
        generator = np.random.default_rng(seed)
        best_rmse = math.inf
        best_objective = math.inf
        best_state = None
        for epoch in range(1, epochs + 1):
            started_epoch = time.perf_counter()
            stage = f"epoch {epoch} training"
            model.train()
            order = generator.permutation(len(train)) if optimization["shuffle"] else (
                np.arange(len(train))
            )
            batches = []
            observed.records = []
            for start in range(0, len(train), batch_size):
                frames = [
                    train[int(index)] for index in order[start:start + batch_size]
                ]
                current_ids = [frame.frame_id for frame in frames]
                observed.frames = frames
                values = scc_train_batch_step(
                    model, observed, [_structure(frame) for frame in frames],
                    [frame.energy for frame in frames], optimizer,
                    target_forces=(
                        [frame.forces for frame in frames] if force_active else None
                    ),
                    energy_weight=objective["energy_weight"],
                    force_weight=objective["force_weight"], backend=backend,
                )
                if "first_update_model_sha256" not in history:
                    history["first_update_model_sha256"] = _model_identity(model)
                batches.append({
                    "frame_ids": current_ids, **values,
                    "force_components": (
                        3 * sum(len(frame.atomic_numbers) for frame in frames)
                        if force_active else 0
                    ),
                    "scc_wall_seconds": observed.last_wall_seconds,
                    "scc_wall_seconds_per_frame_mean": (
                        observed.last_wall_seconds / len(frames)
                    ),
                })
            stage = f"epoch {epoch} validation"
            current_ids = splits["validation"]
            validation_metrics = _validation(
                model, bridge, backend, validation, objective
            )
            mean_loss = sum(
                row["energy_loss"] * len(row["frame_ids"]) for row in batches
            ) / len(train)
            total_force_components = sum(row["force_components"] for row in batches)
            mean_force_loss = (
                sum(row["force_loss"] * row["force_components"] for row in batches)
                / total_force_components if total_force_components else None
            )
            history["epochs"].append({
                "epoch": epoch, "training_energy_mse_hartree2": mean_loss,
                "training_force_mse_hartree2_per_bohr2": mean_force_loss,
                "training_force_components": total_force_components,
                "training_expected": len(train), "training_successful": len(train),
                "training_coverage": 1.0, "training_batches": batches,
                "training_scc": list(observed.records),
                "validation": validation_metrics,
                "wall_seconds": time.perf_counter() - started_epoch,
            })
            history["estimated_total_epoch_wall_seconds"] = (
                sum(row["wall_seconds"] for row in history["epochs"]) / epoch
                * epochs
            )
            rmse = validation_metrics["energy_rmse_hartree"]
            criterion = validation_metrics["weighted_objective"]
            if criterion < best_objective:
                best_objective = criterion
                best_rmse = rmse
                best_state = copy.deepcopy(model.state_dict())
                history["best_epoch"] = epoch
            _write_json(output / "metrics.json", history)
        history["parameter_changes_l2"] = {
            branch: math.sqrt(sum(
                float((value.detach().cpu() - initial_parameters[name]).square().sum())
                for name, value in model.named_parameters() if name.startswith(branch)
            )) for branch in ("electronic_encoder", "fitting", "geometry_encoder")
        }
        stage = "save completed best/last inference bundles"
        # No successful-looking bundles are emitted after an SCC/update failure.
        # The current safe format declares CPU inference. Export a CPU copy;
        # keep the live training model and its optimizer tensors on their device.
        artifact_model = copy.deepcopy(model).cpu()
        save_radial_inference_bundle(
            artifact_model, output / "last", config=inference_config
        )
        assert best_state is not None
        artifact_model.load_state_dict(best_state)
        save_radial_inference_bundle(
            artifact_model, output / "best", config=inference_config
        )
        history["status"] = "PASS"
        history["wall_seconds"] = time.perf_counter() - started_run
        history["best_validation_rmse_hartree"] = best_rmse
        history["best_validation_weighted_objective"] = best_objective
        history["actual_native_solves"] = (
            len(calibration_records) + sum(
                row["total_scc_solves"]
                for epoch_row in history["epochs"]
                for row in (
                    epoch_row["training_scc"] + epoch_row["validation"]["records"]
                )
            )
        )
        history["bundle_sha256"] = {
            name: _sha256(_canonical({
                file: _sha256((output / name / file).read_bytes())
                for file in ("metadata.json", "weights.npz")
            })) for name in ("best", "last")
        }
        _write_json(output / "metrics.json", history)
        return history
    except Exception as error:
        failure = {
            "status": "FAIL", "stage": stage, "frame_ids": current_ids,
            "exception": type(error).__name__, "reason": str(error),
            "scc_iterations": (
                None if getattr(error, "iterations", None) is None
                else np.asarray(error.iterations).tolist()
            ),
            "scc_member": getattr(error, "member", None),
        }
        history["status"] = "FAIL"
        history["wall_seconds"] = time.perf_counter() - started_run
        history["failures"].append(failure)
        if isinstance(error, SCCValidationError):
            history["scc_failures"].append(failure)
        _write_json(output / "failure.json", failure)
        _write_json(output / "metrics.json", history)
        raise
    finally:
        if bridge is not None:
            bridge.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="versioned SCC-training JSON")
    parser.add_argument(
        "--library", required=True, type=Path, help="CPU xTBloom library"
    )
    parser.add_argument("--output", required=True, type=Path, help="new run directory")
    args = parser.parse_args(argv)
    try:
        result = run_training(
            args.config, library_path=args.library, output=args.output
        )
    except Exception as error:
        parser.exit(1, f"DeepXTB SCC training: {error}\n")
    print(json.dumps({"status": result["status"], "best_epoch": result["best_epoch"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
