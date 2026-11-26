"""Bounded energy feedback experiment using the existing trainer and bundles.

Comparator artifacts bind a safe head to explicit inference semantics. They
are loaded through this module, and are not ordinary SCC inference bundles.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backend import XTBloomBackend
from .bundle import RadialInferenceConfig, load_radial_inference_bundle
from .frozen_baseline import BASELINE_SOURCE
from .native_bridge import NativeSCCBridge
from .prediction import (
    canonical_hash,
    dataset_identity,
    file_hash,
    select_frames,
    structure_hash,
    validate_calibration,
)
from .reference_data import load_reference_dataset
from .train_cli import (
    _check_result,
    _git_identity,
    _structure,
    _write_json,
    run_training,
)

ROUTES = ("geometry", "frozen", "self_consistent")
ALL_ROUTES = ("raw", "calibrated", *ROUTES)
FORMAT = "deepxtb.feedback_experiment"


def _check_route_result(metadata, frame, route):
    _check_result(metadata, frame)
    if route in {"geometry", "frozen"}:
        if (
            metadata.get("source") != BASELINE_SOURCE
            or metadata.get("baseline_observer") is not True
            or metadata.get("learned_potential_injected") is not False
            or metadata.get("energy_route") != "frozen_baseline"
            or metadata.get("corrected_scc_solves") != 0
        ):
            raise ValueError("frozen comparator lacks uncorrected no-feedback evidence")
    elif (
        metadata.get("baseline_observer") is True
        or metadata.get("native_callback") is not True
    ):
        raise ValueError("self-consistent comparator lacks learned native callback")


def _configure_route(model, route):
    if route not in ROUTES:
        raise ValueError(f"unsupported feedback comparator: {route!r}")
    if model.element_constants is None:
        raise ValueError("comparators require the initial elemental calibration")
    # Calibration is held fixed in every learned route, applied exactly once
    # by the head. It cannot absorb feedback differences during optimization.
    model.element_constants.requires_grad_(False)
    if route == "geometry":
        with torch.no_grad():
            for parameter in model.electronic_encoder.parameters():
                parameter.zero_()
                parameter.requires_grad_(False)


class ComparatorBridge:
    """Adapt one declared comparator to the existing checked training API."""

    def __init__(self, bundle, library, route):
        self.bundle = bundle
        self.route = route
        self.model = bundle.model
        _configure_route(self.model, route)
        self.native = bundle.make_bridge(library_path=library)
        self.snapshots: dict[str, Any] = {}
        self.cost = {
            "native_scc_solves": 0,
            "scc_iterations": 0,
            "failed_native_solves": 0,
            "failed_scc_iterations": 0,
            "native_solves_unknown_iterations": 0,
            "snapshot_cache_hits": 0,
        }
        original_compute = self.native._compute_native

        def observed_compute(*args, **kwargs):
            self.cost["native_scc_solves"] += 1
            try:
                result = original_compute(*args, **kwargs)
            except Exception as error:
                self.cost["failed_native_solves"] += 1
                iterations = getattr(error, "iterations", None)
                if iterations is None:
                    self.cost["native_solves_unknown_iterations"] += 1
                else:
                    count = int(np.asarray(iterations).sum())
                    self.cost["failed_scc_iterations"] += count
                    self.cost["scc_iterations"] += count
                raise
            self.cost["scc_iterations"] += int(result.metadata["scc_iterations"])
            return result

        self.native._compute_native = observed_compute

    def __getattr__(self, name):
        return getattr(self.native, name)

    def _snapshot(self, structure):
        key = canonical_hash(
            {
                "numbers": structure.atomic_numbers.tolist(),
                "positions": structure.positions.tolist(),
                "charge": structure.charge,
                "multiplicity": structure.multiplicity,
            }
        )
        if key not in self.snapshots:
            self.snapshots[key] = self.native.capture_baseline_snapshot(structure)
        else:
            self.cost["snapshot_cache_hits"] += 1
        return self.snapshots[key]

    def baseline_energy(self, structure):
        return self._snapshot(structure).energy

    def self_consistent_torch(
        self,
        structure,
        *,
        correction_model,
        backend,
        request_forces=False,
    ):
        self.bundle.validate_structure(structure)
        if request_forces:
            raise ValueError("feedback comparators are energy-only")
        if correction_model is not self.model:
            raise ValueError("comparator model identity mismatch")
        NativeSCCBridge._check_backend(self, backend, training=True)
        native_backend = XTBloomBackend(sc_bridge=self.native)
        if self.route == "self_consistent":
            return self.native.self_consistent_torch(
                structure,
                correction_model=correction_model,
                backend=native_backend,
                request_forces=False,
            )
        before = self.cost["native_scc_solves"]
        result = self.native.frozen_baseline_torch(
            structure,
            correction_model=correction_model,
            backend=native_backend,
            snapshot=self._snapshot(structure),
        )
        # The wrapper obtains a missing snapshot before passing it to native.
        # Include that work when the trainer records this result's solve cost.
        captured = self.cost["native_scc_solves"] - before
        result.metadata.update(
            baseline_scc_solves=captured, total_scc_solves=captured,
        )
        return result

    def self_consistent_torch_batch(self, structures, **kwargs):
        # Reuse strict ragged combination without changing the trainer.
        return NativeSCCBridge.self_consistent_torch_batch(self, structures, **kwargs)

    def close(self):
        self.native.close()


def _head_hash(directory):
    return canonical_hash(
        {
            name: file_hash(Path(directory) / name)
            for name in ("metadata.json", "weights.npz")
        }
    )


def _calibration_identity(calibration):
    keys = (
        "format",
        "version",
        "fitted",
        "offsets_hartree",
        "training_frame_ids",
        "training_group_ids",
        "library_identity",
        "scc_settings",
        "manifest_sha256",
        "dataset_sha256",
        "split_sha256",
    )
    return {key: calibration[key] for key in keys}


def _load_protocol_dataset(protocol):
    manifest = protocol["training"]["manifest"]
    if any(
        protocol[key] != value for key, value in dataset_identity(manifest).items()
    ):
        raise ValueError("experiment dataset hash mismatch")
    return load_reference_dataset(manifest, require_energy=True)


def _validate_protocol_calibration(calibration, protocol, dataset, frames):
    if (
        calibration.get("format") != "deepxtb.initial_calibration"
        or type(calibration.get("version")) is not int
        or calibration["version"] != 1
        or calibration.get("fitted") is not True
    ):
        raise ValueError("feedback comparators require fitted initial calibration")
    expected_inference = copy.deepcopy(protocol["training"]["inference"])
    expected_inference["library_identity"] = calibration["library_identity"]
    if calibration["library_identity"]["library_sha256"] != protocol["library_sha256"]:
        raise ValueError("calibration belongs to another native library")
    expected = RadialInferenceConfig.from_dict(expected_inference)
    return validate_calibration(
        calibration,
        frames=frames,
        dataset=dataset,
        splits=protocol["splits"],
        provenance={
            "manifest_sha256": protocol["manifest_sha256"],
            "dataset_sha256": protocol["dataset_sha256"],
            "split_sha256": canonical_hash(protocol["splits"]),
            "scc_settings": dict(expected.scc_settings),
            "library_identity": dict(expected.library_identity),
        },
    )


def _validate_bundle_protocol(bundle, protocol, calibration):
    inference = copy.deepcopy(protocol["training"]["inference"])
    inference["library_identity"] = calibration["library_identity"]
    expected = RadialInferenceConfig.from_dict(inference)
    if bundle.config.as_dict() != expected.as_dict():
        raise ValueError("comparator bundle configuration differs from protocol")
    head = protocol["training"]["head"]
    model = bundle.model
    if (
        model.hidden_dim != head["hidden_dim"]
        or model.output_scale != head["output_scale"]
        or model.max_atomic_number != max(expected.supported_atomic_numbers)
        or model.element_constants is None
    ):
        raise ValueError("comparator actual head capacity differs from protocol")


def _validate_comparator_head(bundle, protocol, calibration, route):
    _validate_bundle_protocol(bundle, protocol, calibration)
    expected_constants = torch.zeros_like(bundle.model.element_constants)
    for key, value in calibration["offsets_hartree"].items():
        expected_constants[int(key)] = value
    if not torch.equal(bundle.model.element_constants.detach(), expected_constants):
        raise ValueError("comparator initial calibration was changed or counted twice")
    if route == "geometry" and any(
        bool(parameter.detach().count_nonzero())
        for parameter in bundle.model.electronic_encoder.parameters()
    ):
        raise ValueError("geometry comparator has an active electronic encoder")


def _wrap_artifacts(directory, *, route, seed, protocol_hash, counts):
    calibration = json.loads((directory / "initial_calibration.json").read_text())
    for name in ("best", "last"):
        bundle = directory / name
        temporary = directory / f".{name}-head"
        bundle.rename(temporary)
        bundle.mkdir()
        temporary.rename(bundle / "head")
        _write_json(
            bundle / "route.json",
            {
                "format": "deepxtb.feedback_comparator",
                "version": 1,
                "route": route,
                "seed": seed,
                "protocol_sha256": protocol_hash,
                "head_sha256": _head_hash(bundle / "head"),
                "calibration": _calibration_identity(calibration),
                "parameter_counts": counts,
                "initial_offsets_applied": "once_by_frozen_head_element_constants",
            },
        )


def load_comparator(
    directory,
    *,
    library,
    protocol_hash,
    protocol,
    expected_route=None,
):
    """Reload a head only with its declared route and calibration contract."""
    directory = Path(directory)
    payload = json.loads((directory / "route.json").read_text())
    if (
        payload.get("format") != "deepxtb.feedback_comparator"
        or payload.get("version") != 1
        or payload.get("route") not in ROUTES
    ):
        raise ValueError("unsupported comparator artifact")
    if payload["protocol_sha256"] != protocol_hash:
        raise ValueError("comparator belongs to a different fixed protocol")
    if canonical_hash(protocol) != protocol_hash:
        raise ValueError("comparator protocol content does not match its hash")
    if expected_route is not None and payload["route"] != expected_route:
        raise ValueError("comparator route identity mismatch")
    if _head_hash(directory / "head") != payload["head_sha256"]:
        raise ValueError("comparator head hash mismatch")
    bundle = load_radial_inference_bundle(directory / "head")
    calibration = payload["calibration"]
    dataset = _load_protocol_dataset(protocol)
    frames, _ = select_frames(dataset, partition="test", splits=protocol["splits"])
    _validate_protocol_calibration(calibration, protocol, dataset, frames)
    _validate_comparator_head(bundle, protocol, calibration, payload["route"])
    if bundle.config.library_identity != calibration["library_identity"]:
        raise ValueError("comparator calibration/library identity mismatch")
    if dict(bundle.config.scc_settings) != calibration["scc_settings"]:
        raise ValueError("comparator calibration/SCC settings mismatch")
    return ComparatorBridge(bundle, library, payload["route"]), payload


def _prediction_records(frames, bridge, seed, route, *, reason=None):
    rows = []
    for frame in frames:
        row = {
            "frame_id": frame.frame_id,
            "structure_sha256": structure_hash(frame),
            "seed": seed,
            "route": route,
            "energy_unit": "hartree",
            "status": "FAIL",
            "energy_hartree": None,
        }
        started = time.perf_counter()
        try:
            if reason is not None:
                raise RuntimeError(reason)
            raw = bridge.baseline_energy(_structure(frame))
            offsets = bridge.model.element_constants.detach()
            calibrated = raw + float(offsets[frame.atomic_numbers.copy()].sum())
            row.update(raw_energy_hartree=raw, calibrated_energy_hartree=calibrated)
            result = bridge.self_consistent_torch(
                _structure(frame),
                correction_model=bridge.model,
                backend=XTBloomBackend(sc_bridge=bridge),
                request_forces=False,
            )
            _check_route_result(result.metadata, frame, route)
            value = float(result.energy.detach())
            if not math.isfinite(value):
                raise ValueError("nonfinite comparator prediction")
            if route == "self_consistent":
                if result.base_energy is None or abs(result.base_energy - raw) > 1e-10:
                    raise ValueError("observer and callback-disabled baselines differ")
                row["callback_disabled_baseline_hartree"] = result.base_energy
            row.update(
                status="PASS",
                energy_hartree=value,
                raw_energy_hartree=raw,
                calibrated_energy_hartree=calibrated,
                scc_metadata=result.metadata,
            )
        except (
            RuntimeError,
            ValueError,
            TypeError,
            OSError,
            KeyError,
            ArithmeticError,
        ) as error:
            row["failure"] = {"exception": type(error).__name__, "reason": str(error)}
        row["wall_seconds"] = time.perf_counter() - started
        rows.append(row)
    return rows


def _baseline_records(frames, bridge, calibration):
    rows = []
    for frame in frames:
        row = {
            "frame_id": frame.frame_id,
            "structure_sha256": structure_hash(frame),
            "energy_unit": "hartree",
            "raw_status": "FAIL",
            "calibrated_status": "FAIL",
        }
        try:
            if bridge is None:
                raise RuntimeError("baseline bridge unavailable")
            snapshot = bridge._snapshot(_structure(frame))
            _check_result(snapshot.metadata, frame)
            row.update(
                raw_status="PASS",
                raw_energy_hartree=snapshot.energy,
                scc_metadata=snapshot.metadata,
            )
            if calibration is None:
                raise RuntimeError("training-only calibration unavailable")
            offsets = calibration["offsets_hartree"]
            offset = sum(offsets[str(int(number))] for number in frame.atomic_numbers)
            row.update(
                calibrated_status="PASS",
                calibrated_energy_hartree=snapshot.energy + offset,
            )
        except (
            RuntimeError,
            ValueError,
            TypeError,
            OSError,
            KeyError,
            ArithmeticError,
        ) as error:
            row["failure"] = {"exception": type(error).__name__, "reason": str(error)}
        rows.append(row)
    return rows


def run_experiment(config_path, *, library, output):
    """Freeze protocol first, independently train every route/seed, then report."""
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    if (
        set(config)
        != {
            "format",
            "version",
            "training_config",
            "scientific_protocol",
            "seeds",
            "bootstrap_seed",
            "bootstrap_replicates",
            "prior_information",
        }
        or config["format"] != FORMAT
        or type(config["version"]) is not int
        or config["version"] != 1
    ):
        raise ValueError("unsupported feedback experiment configuration")
    seeds = config["seeds"]
    if (
        not isinstance(seeds, list)
        or len(seeds) < 3
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or seed < 0 for seed in seeds)
    ):
        raise ValueError("declare at least three unique nonnegative integer seeds")
    for key in ("bootstrap_seed", "bootstrap_replicates"):
        if type(config[key]) is not int or config[key] < (
            1 if key.endswith("replicates") else 0
        ):
            raise ValueError(f"invalid {key}")
    training_path = (config_path.parent / config["training_config"]).resolve()
    science_path = (config_path.parent / config["scientific_protocol"]).resolve()
    scientific_protocol = json.loads(science_path.read_text())
    training = json.loads(training_path.read_text())
    if (
        seeds != scientific_protocol["seeds"]
        or scientific_protocol["routes"]
        != ["raw", "calibrated", "geometry_only", "frozen_baseline", "self_consistent"]
        or any(
            training["optimization"][key] != scientific_protocol["training"][key]
            for key in ("epochs", "batch_size", "learning_rate", "shuffle")
        )
        or scientific_protocol["training"]["tuning_trials_per_route"] != 0
    ):
        raise ValueError("execution differs from the fixed scientific protocol")
    if (
        training["format"] != "deepxtb.energy_training"
        or not training["calibration"]["enabled"]
    ):
        raise ValueError("feedback experiment requires calibrated energy training")
    # This fixed-density comparison remains an explicit CPU reference study.
    # Preserve historical study configs while recording that route; an explicit
    # GPU request cannot silently enter the CPU-only frozen-baseline workflow.
    execution = training.setdefault(
        "execution", {"nn_device": "cpu", "scc_backend": "cpu"}
    )
    if (
        not isinstance(execution, dict)
        or execution.get("nn_device") != "cpu"
        or execution.get("scc_backend") != "cpu"
    ):
        raise ValueError("feedback experiment requires CPU reference execution")
    training["manifest"] = str((training_path.parent / training["manifest"]).resolve())
    if training["splits"] != "manifest":
        training["splits"] = str((training_path.parent / training["splits"]).resolve())
    dataset = load_reference_dataset(training["manifest"], require_energy=True)
    supplied_splits = (
        None
        if training["splits"] == "manifest"
        else json.loads(Path(training["splits"]).read_text())
    )
    frames, splits = select_frames(dataset, partition="test", splits=supplied_splits)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        **config,
        "training": training,
        "splits": splits,
        "scientific_protocol": scientific_protocol,
        "scientific_protocol_sha256": file_hash(science_path),
        **dataset_identity(training["manifest"]),
        "source_identity": _git_identity(Path(__file__).resolve().parent.parent),
        "source_sha256": {
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                "feedback_experiment.py",
                "frozen_baseline.py",
                "native_bridge.py",
                "train_cli.py",
                "training.py",
                "bundle.py",
                "prediction.py",
                "model.py",
                "descriptor.py",
                "scc_settings.py",
                "geometry.py",
            )
        },
        "library_sha256": file_hash(library),
        "routes": list(ALL_ROUTES),
        "training_semantics": "independent_models_matched_epochs_batches_lr_seeds",
        "calibration_semantics": "training_only_fixed_once_in_head_all_learned_routes",
        "geometry_capacity": "same_head_with_zero_frozen_electronic_encoder",
        "selection": "minimum_validation_total_energy_rmse_no_test_tuning",
        "relative_energy": "same_lowest_reference_energy_conformer_anchor_per_group",
        "uncertainty": "paired_molecule_group_bootstrap_of_seed_mean_MAE_difference",
        "interpretation_limit": (
            "tiny_two_test_group_pipeline_study_insufficient_for_general_effect"
        ),
    }
    protocol_hash = canonical_hash(protocol)
    # This immutable snapshot exists before calibration, training or test errors.
    _write_json(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(protocol_hash + "\n")
    manifest = {
        "format": FORMAT,
        "version": 1,
        "protocol_sha256": protocol_hash,
        "runs": [],
    }
    initial_calibration = None
    baseline_bundle = None
    for seed in seeds:
        for route in ROUTES:
            name = f"{seed}-{route}"
            run_dir = output / name
            run_config = copy.deepcopy(training)
            run_config["optimization"]["seed"] = seed
            source = output / f"{name}.json"
            _write_json(source, run_config)
            created = []

            def factory(bundle, path, selected_route=route, instances=created):
                bridge = ComparatorBridge(bundle, path, selected_route)
                instances.append(bridge)
                return bridge

            entry = {"seed": seed, "route": route, "directory": name, "status": "FAIL"}
            bridge = None
            started = time.perf_counter()
            try:
                metrics = run_training(
                    source, library_path=library, output=run_dir, bridge_factory=factory
                )
                calibration = json.loads(
                    (run_dir / "initial_calibration.json").read_text()
                )
                calibration_identity = _calibration_identity(calibration)
                if initial_calibration is None:
                    initial_calibration = calibration_identity
                if initial_calibration != calibration_identity:
                    raise ValueError(
                        "calibration differs across comparator routes/seeds"
                    )
                model = created[0].model
                counts = {
                    "total": sum(p.numel() for p in model.parameters()),
                    "trainable": sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                }
                metrics["actual_comparator_training_cost"] = dict(created[0].cost)
                metrics["scc_cost_contract"] = {
                    "route": route,
                    "cached_uncorrected_snapshots": route != "self_consistent",
                    "no_force_stencils": True,
                    "actual_counts": dict(created[0].cost),
                }
                metrics["identity"]["derivative_mode"] = (
                    "parameter_gradient_surrogate"
                    if route == "self_consistent"
                    else "frozen_baseline_input_parameter_gradient"
                )
                _write_json(run_dir / "metrics.json", metrics)
                _wrap_artifacts(
                    run_dir,
                    route=route,
                    seed=seed,
                    protocol_hash=protocol_hash,
                    counts=counts,
                )
                bridge, artifact = load_comparator(
                    run_dir / "best",
                    library=library,
                    protocol_hash=protocol_hash,
                    protocol=protocol,
                    expected_route=route,
                )
                rows = _prediction_records(frames, bridge, seed, route)
                entry.update(
                    status="PASS",
                    parameter_counts=counts,
                    training_cost=dict(created[0].cost),
                    prediction_cost=dict(bridge.cost),
                    artifact_sha256=canonical_hash(artifact),
                    model_sha256=artifact["head_sha256"],
                )
            except (
                RuntimeError,
                ValueError,
                TypeError,
                OSError,
                KeyError,
                ArithmeticError,
            ) as error:
                reason = f"{type(error).__name__}: {error}"
                entry["failure"] = reason
                rows = _prediction_records(frames, None, seed, route, reason=reason)
            finally:
                if bridge is not None:
                    bridge.close()
                    entry["prediction_cost"] = dict(bridge.cost)
                if created:
                    entry["training_cost"] = dict(created[0].cost)
                if created and baseline_bundle is None:
                    baseline_bundle = created[0].bundle
                calibration_file = run_dir / "initial_calibration.json"
                if calibration_file.exists():
                    found_calibration = json.loads(calibration_file.read_text())
                    found_identity = _calibration_identity(found_calibration)
                    if initial_calibration is None:
                        initial_calibration = found_identity
                    if initial_calibration != found_identity:
                        raise ValueError(
                            "incompatible calibration in failed comparator"
                        )
            run_dir.mkdir(parents=True, exist_ok=True)
            prediction_path = run_dir / "test-predictions.jsonl"
            prediction_path.write_text(
                "".join(
                    json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                    for row in rows
                )
            )
            entry.update(
                wall_seconds=time.perf_counter() - started,
                predictions_sha256=file_hash(prediction_path),
            )
            for filename in (
                "resolved_config.json",
                "run_identity.json",
                "metrics.json",
                "initial_calibration.json",
            ):
                if (run_dir / filename).exists():
                    entry[filename + "_sha256"] = file_hash(run_dir / filename)
            manifest["runs"].append(entry)
            _write_json(output / "experiment.json", manifest)
    baseline_bridge = None
    try:
        if baseline_bundle is not None:
            baseline_bridge = ComparatorBridge(baseline_bundle, library, "frozen")
        baseline_rows = _baseline_records(frames, baseline_bridge, initial_calibration)
        baseline_cost = None if baseline_bridge is None else dict(baseline_bridge.cost)
    finally:
        if baseline_bridge is not None:
            baseline_bridge.close()
    baseline_file = output / "baselines.jsonl"
    baseline_file.write_text(
        "".join(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
            for row in baseline_rows
        )
    )
    _write_json(output / "initial_calibration.json", initial_calibration)
    manifest["baselines"] = {
        "predictions_sha256": file_hash(baseline_file),
        "calibration_sha256": file_hash(output / "initial_calibration.json"),
        "cost": baseline_cost,
    }
    _write_json(output / "experiment.json", manifest)
    report = evaluate_experiment(output)
    _write_json(output / "report.json", report)
    return report


def _errors(rows, frames, field):
    by_id = {frame.frame_id: frame for frame in frames}
    errors = np.array([row[field] - by_id[row["frame_id"]].energy for row in rows])
    atoms = np.array([len(by_id[row["frame_id"]].atomic_numbers) for row in rows])
    if not len(errors):
        return {
            "mae_hartree": None,
            "rmse_hartree": None,
            "per_atom_mae_hartree": None,
            "per_atom_rmse_hartree": None,
            "relative_mae_hartree": None,
            "relative_rmse_hartree": None,
        }
    relative = []
    relative_groups = 0
    predicted_errors = {
        row["frame_id"]: error for row, error in zip(rows, errors, strict=True)
    }
    groups = {by_id[row["frame_id"]].group_id for row in rows}
    for group in sorted(groups):
        anchor = min(
            (frame for frame in frames if frame.group_id == group),
            key=lambda frame: (frame.energy, frame.frame_id),
        ).frame_id
        group_errors = np.array(
            [
                error
                for row, error in zip(rows, errors, strict=True)
                if by_id[row["frame_id"]].group_id == group
            ]
        )
        if len(group_errors) >= 2 and anchor in predicted_errors:
            relative.extend((group_errors - predicted_errors[anchor]).tolist())
            relative_groups += 1
    return {
        "mae_hartree": float(np.mean(abs(errors))),
        "rmse_hartree": float(np.sqrt(np.mean(errors**2))),
        "per_atom_mae_hartree": float(np.mean(abs(errors / atoms))),
        "per_atom_rmse_hartree": float(np.sqrt(np.mean((errors / atoms) ** 2))),
        "relative_mae_hartree": float(np.mean(np.abs(relative))) if relative else None,
        "relative_rmse_hartree": float(np.sqrt(np.mean(np.square(relative))))
        if relative
        else None,
        "relative_group_count": relative_groups,
    }


def evaluate_experiment(directory):
    """Recompute comparisons using saved predictions only; never loads native SCC."""
    directory = Path(directory)
    protocol = json.loads((directory / "protocol.json").read_text())
    manifest = json.loads((directory / "experiment.json").read_text())
    if canonical_hash(protocol) != manifest["protocol_sha256"]:
        raise ValueError("fixed protocol hash mismatch")
    dataset = _load_protocol_dataset(protocol)
    frames, _ = select_frames(dataset, partition="test", splits=protocol["splits"])
    expected = {frame.frame_id: frame for frame in frames}
    expected_runs = {(seed, route) for seed in protocol["seeds"] for route in ROUTES}
    actual_runs = [(entry["seed"], entry["route"]) for entry in manifest["runs"]]
    if len(set(actual_runs)) != len(actual_runs) or set(actual_runs) != expected_runs:
        raise ValueError("experiment must preserve every route/seed exactly once")
    records = {}
    calibration_identities = []
    run_failures = []
    for entry in manifest["runs"]:
        if entry.get("status") not in {"PASS", "FAIL"}:
            raise ValueError("run requires explicit PASS/FAIL status")
        if entry["status"] == "FAIL":
            run_failures.append({
                "seed": entry["seed"], "route": entry["route"],
                "failure": entry.get("failure", "failed run without a reason"),
            })
        root = directory / entry["directory"]
        path = root / "test-predictions.jsonl"
        if file_hash(path) != entry["predictions_sha256"]:
            raise ValueError("prediction file hash mismatch")
        for filename in (
            "resolved_config.json",
            "run_identity.json",
            "metrics.json",
            "initial_calibration.json",
        ):
            if (
                filename + "_sha256" in entry
                and file_hash(root / filename) != entry[filename + "_sha256"]
            ):
                raise ValueError(f"run provenance hash mismatch: {filename}")
        if entry["status"] == "PASS":
            artifact = json.loads((root / "best" / "route.json").read_text())
            if (
                canonical_hash(artifact) != entry["artifact_sha256"]
                or _head_hash(root / "best" / "head") != entry["model_sha256"]
            ):
                raise ValueError("model artifact hash mismatch")
            if (
                artifact["protocol_sha256"] != manifest["protocol_sha256"]
                or artifact["route"] != entry["route"]
                or artifact["seed"] != entry["seed"]
            ):
                raise ValueError("comparator artifact route/protocol mismatch")
            calibration = json.loads((root / "initial_calibration.json").read_text())
            _validate_protocol_calibration(calibration, protocol, dataset, frames)
            calibration_identities.append(_calibration_identity(calibration))
            _validate_comparator_head(
                load_radial_inference_bundle(root / "best" / "head"),
                protocol,
                calibration,
                entry["route"],
            )
            if artifact["calibration"] != _calibration_identity(calibration):
                raise ValueError("comparator calibration differs from training")
            resolved = json.loads((root / "resolved_config.json").read_text())
            optimization = {
                **protocol["training"]["optimization"],
                "seed": entry["seed"],
            }
            if (
                resolved["optimization"] != optimization
                or resolved["head"] != protocol["training"]["head"]
                or resolved["calibration"] != protocol["training"]["calibration"]
                or resolved["splits"] != protocol["splits"]
            ):
                raise ValueError(
                    "comparator training budget/splits differ from protocol"
                )
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        by_id = {}
        for row in rows:
            frame_id = row["frame_id"]
            if frame_id not in expected or frame_id in by_id:
                raise ValueError("unknown or duplicate prediction ID")
            if (
                row["seed"] != entry["seed"]
                or row["route"] != entry["route"]
                or row["energy_unit"] != "hartree"
                or row["structure_sha256"] != structure_hash(expected[frame_id])
            ):
                raise ValueError("prediction route/structure identity mismatch")
            if row["status"] not in {"PASS", "FAIL"}:
                raise ValueError("prediction requires explicit PASS/FAIL status")
            if entry["status"] == "FAIL" and row["status"] == "PASS":
                raise ValueError("failed run cannot contain successful predictions")
            if row["status"] == "PASS" and any(
                type(row.get(field)) not in (float, int)
                or not math.isfinite(row[field])
                for field in (
                    "energy_hartree",
                    "raw_energy_hartree",
                    "calibrated_energy_hartree",
                )
            ):
                raise ValueError("successful predictions must contain finite energies")
            if row["status"] == "PASS":
                _check_route_result(
                    row.get("scc_metadata", {}), expected[frame_id], entry["route"]
                )
            by_id[frame_id] = row
        for frame_id in expected.keys() - by_id.keys():
            by_id[frame_id] = {
                "frame_id": frame_id,
                "status": "FAIL",
                "failure": "missing ID",
            }
        records[(entry["seed"], entry["route"])] = by_id
    baseline_path = directory / "baselines.jsonl"
    if (
        file_hash(baseline_path) != manifest["baselines"]["predictions_sha256"]
        or file_hash(directory / "initial_calibration.json")
        != manifest["baselines"]["calibration_sha256"]
    ):
        raise ValueError("baseline/calibration artifact hash mismatch")
    baseline_records = {}
    initial = json.loads((directory / "initial_calibration.json").read_text())
    if initial is not None:
        _validate_protocol_calibration(initial, protocol, dataset, frames)
        if any(
            value != _calibration_identity(initial)
            for value in calibration_identities
        ):
            raise ValueError(
                "independent baseline calibration differs from comparators"
            )
    for line in baseline_path.read_text().splitlines():
        row = json.loads(line)
        frame_id = row["frame_id"]
        if frame_id not in expected or frame_id in baseline_records:
            raise ValueError("unknown or duplicate baseline ID")
        if (
            row["structure_sha256"] != structure_hash(expected[frame_id])
            or row["energy_unit"] != "hartree"
        ):
            raise ValueError("baseline structure/unit mismatch")
        for route in ("raw", "calibrated"):
            if row[route + "_status"] not in {"PASS", "FAIL"}:
                raise ValueError("baseline requires explicit PASS/FAIL status")
            if row[route + "_status"] == "PASS" and (
                type(row.get(route + "_energy_hartree")) not in (int, float)
                or not math.isfinite(row[route + "_energy_hartree"])
            ):
                raise ValueError("successful baseline requires finite energy")
            if row[route + "_status"] == "PASS":
                _check_result(row.get("scc_metadata", {}), expected[frame_id])
        if row["calibrated_status"] == "PASS":
            if initial is None:
                raise ValueError("successful calibrated baseline requires provenance")
            offset = sum(
                initial["offsets_hartree"][str(int(z))]
                for z in expected[frame_id].atomic_numbers
            )
            if (
                abs(
                    row["raw_energy_hartree"]
                    + offset
                    - row["calibrated_energy_hartree"]
                )
                > 1e-10
            ):
                raise ValueError("calibrated baseline offsets changed or counted twice")
        baseline_records[frame_id] = row
    for frame_id in expected.keys() - baseline_records.keys():
        baseline_records[frame_id] = {
            "frame_id": frame_id,
            "raw_status": "FAIL",
            "calibrated_status": "FAIL",
            "failure": "missing ID",
        }
    common = sorted(
        frame_id
        for frame_id in expected
        if all(rows[frame_id]["status"] == "PASS" for rows in records.values())
        and all(
            baseline_records[frame_id][route + "_status"] == "PASS"
            for route in ("raw", "calibrated")
        )
    )
    metrics, failures = [], []
    for (seed, route), by_id in sorted(records.items()):
        success = [row for row in by_id.values() if row["status"] == "PASS"]
        shared = [by_id[frame_id] for frame_id in common]
        metrics.append(
            {
                "seed": seed,
                "route": route,
                "expected": len(expected),
                "successful": len(success),
                "coverage": len(success) / len(expected),
                "conditional": _errors(success, frames, "energy_hartree"),
                "common_success": _errors(shared, frames, "energy_hartree"),
            }
        )
        failures.extend(
            {
                "seed": seed,
                "route": route,
                "frame_id": row["frame_id"],
                "failure": row.get("failure"),
            }
            for row in by_id.values()
            if row["status"] != "PASS"
        )
    # Baseline values must agree across all independently fitted comparators.
    for frame_id in common:
        for field in ("raw_energy_hartree", "calibrated_energy_hartree"):
            values = [rows[frame_id][field] for rows in records.values()]
            if max(values) - min(values) > 1e-10:
                raise ValueError(
                    "incompatible raw/calibrated baselines across comparators"
                )
    for (_seed, route), by_id in records.items():
        for frame_id, row in by_id.items():
            if row["status"] != "PASS":
                continue
            baseline = baseline_records[frame_id]
            for name in ("raw", "calibrated"):
                field = name + "_energy_hartree"
                if (
                    baseline[name + "_status"] == "PASS"
                    and abs(row[field] - baseline[field]) > 1e-10
                ):
                    raise ValueError("comparator disagrees with independent baseline")
            if route == "self_consistent" and (
                type(row.get("callback_disabled_baseline_hartree")) not in (int, float)
                or not math.isfinite(row["callback_disabled_baseline_hartree"])
                or abs(
                    row["callback_disabled_baseline_hartree"]
                    - row["raw_energy_hartree"]
                )
                > 1e-10
            ):
                raise ValueError("observer and callback-disabled baselines differ")
    baselines = {}
    for route in ("raw", "calibrated"):
        successful = [
            row for row in baseline_records.values() if row[route + "_status"] == "PASS"
        ]
        field = route + "_energy_hartree"
        baselines[route] = {
            "expected": len(expected),
            "successful": len(successful),
            "coverage": len(successful) / len(expected),
            "conditional": _errors(successful, frames, field),
            "common_success": _errors(
                [baseline_records[i] for i in common], frames, field
            ),
        }
        failures.extend(
            {"route": route, "frame_id": row["frame_id"], "failure": row.get("failure")}
            for row in baseline_records.values()
            if row[route + "_status"] != "PASS"
        )
    groups = sorted({expected[frame_id].group_id for frame_id in common})
    deltas = []
    for group in groups:
        ids = [frame_id for frame_id in common if expected[frame_id].group_id == group]
        delta = []
        for seed in protocol["seeds"]:
            delta.extend(
                abs(records[(seed, "frozen")][i]["energy_hartree"] - expected[i].energy)
                - abs(
                    records[(seed, "self_consistent")][i]["energy_hartree"]
                    - expected[i].energy
                )
                for i in ids
            )
        deltas.append(float(np.mean(delta)))
    interval = None
    if len(deltas) >= 2:
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        resamples = rng.choice(
            deltas, size=(protocol["bootstrap_replicates"], len(deltas))
        ).mean(axis=1)
        interval = np.quantile(resamples, [0.025, 0.975]).tolist()
    variation = {}
    for route in ROUTES:
        values = [
            row["common_success"]["mae_hartree"]
            for row in metrics
            if row["route"] == route
        ]
        variation[route] = (
            None
            if any(value is None for value in values)
            else {
                "mean_mae_hartree": float(np.mean(values)),
                "seed_std_mae_hartree": float(np.std(values, ddof=1)),
            }
        )
    return {
        "format": "deepxtb.feedback_report",
        "version": 1,
        "status": "PASS" if not failures and not run_failures else "INCOMPLETE",
        "protocol_sha256": manifest["protocol_sha256"],
        "common_success_ids": common,
        "test_group_count": len(groups),
        "baseline_metrics": baselines,
        "seed_metrics": metrics,
        "initialization_variation": variation,
        "failures": failures,
        "run_failures": run_failures,
        "feedback_effect": {
            "positive_means": "self_consistent_lower_MAE_than_frozen",
            "estimand": (
                "equal_weight_molecule_group_mean_of_seed_mean_MAE_differences"
            ),
            "uncertainty_status": "AVAILABLE_EXPLORATORY"
            if len(deltas) >= 2
            else "UNAVAILABLE_INSUFFICIENT_GROUPS",
            "group_mean_delta_hartree": dict(zip(groups, deltas, strict=True)),
            "paired_group_bootstrap_95_percent_interval_hartree": interval,
        },
        "conclusion": "insufficient_evidence_for_general_feedback_benefit",
        "limitation": (
            "tiny preselected dataset, two held-out molecule groups, three seeds, "
            "short fixed budget; prior pipeline results known"
        ),
        "costs": manifest["runs"],
        "independent_baseline_cost": manifest["baselines"].get("cost"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train the fixed matched comparators")
    run.add_argument("config", type=Path)
    run.add_argument("--library", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="recompute from saved predictions")
    evaluate.add_argument("directory", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    predict = commands.add_parser("predict", help="reload one explicit comparator")
    predict.add_argument("bundle", type=Path)
    predict.add_argument("--protocol", type=Path, required=True)
    predict.add_argument("--library", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "predict":
        protocol = json.loads(args.protocol.read_text())
        bridge, artifact = load_comparator(
            args.bundle,
            library=args.library,
            protocol_hash=canonical_hash(protocol),
            protocol=protocol,
        )
        try:
            dataset = load_reference_dataset(
                protocol["training"]["manifest"],
                require_energy=True,
            )
            frames, _ = select_frames(
                dataset, partition="test", splits=protocol["splits"]
            )
            rows = _prediction_records(
                frames, bridge, artifact["seed"], artifact["route"]
            )
            with args.output.open("x") as stream:
                for row in rows:
                    stream.write(
                        json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                    )
            return 0 if all(row["status"] == "PASS" for row in rows) else 1
        finally:
            bridge.close()
    if args.command == "run":
        report = run_experiment(args.config, library=args.library, output=args.output)
    else:
        report = evaluate_experiment(args.directory)
        _write_json(args.output, report)
    print(json.dumps({"status": report["status"], "conclusion": report["conclusion"]}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
