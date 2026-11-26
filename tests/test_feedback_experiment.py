"""Independent offline feedback-study guards; synthetic records are not SCC evidence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    PDMDescriptorConfig,
    ReferenceFrame,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    save_reference_dataset,
)
from deepxtb import feedback_experiment as experiment
from deepxtb.bundle import (
    RadialInferenceConfig,
    load_radial_inference_bundle,
    save_radial_inference_bundle,
)
from deepxtb.frozen_baseline import BASELINE_SOURCE
from deepxtb.prediction import (
    canonical_hash,
    dataset_identity,
    file_hash,
    structure_hash,
)
from deepxtb.scc_settings import SCCSettings

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "spice_energy_cpu.json"
LIBRARY = {
    "name": "xtbloom", "version": "c-abi-1", "abi_version": "1",
    "library_sha256": "a" * 64,
}
SEEDS = [11, 12, 13]


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))


def _read(path):
    return json.loads(path.read_text())


def _metadata(route="frozen"):
    metadata = {
        "scc_validation": "strict", "scc_valid": True,
        "scc_converged": True, "scc_status": 0, "scc_iterations": 4,
        "energy_kind": "internal_energy", "energy_unit": "hartree",
        "native_electronic_temperature": 0.0,
    }
    if route == "self_consistent":
        metadata["native_callback"] = True
    else:
        metadata.update(
            source=BASELINE_SOURCE, baseline_observer=True,
            learned_potential_injected=False, energy_route="frozen_baseline",
            corrected_scc_solves=0,
        )
    return metadata


def _frame(name, group, index):
    return ReferenceFrame.from_arrays(
        name, group, [1, 1], [[0, 0, 0], [1.3 + 0.1 * index, 0, 0]],
        charge=0, multiplicity=1, method="synthetic reference", source="fixture",
        source_version="1", position_unit="bohr", electronic_temperature=0.0,
        energy=-1.0 + 0.01 * index,
    )


def _model(config, *, route="frozen", seed=11, hidden_dim=8):
    torch.manual_seed(seed)
    model = DeepXTBDPA4Model(
        19, config.electronic_dim, hidden_dim=hidden_dim, max_atomic_number=1,
        output_scale=0.01,
        descriptor_config=PDMDescriptorConfig(
            mode="smooth_trace", descriptor_id=config.descriptor_id,
            projection_id=config.projection_id, **config.descriptor_parameters,
        ),
    ).double()
    with torch.no_grad():
        model.element_constants[1] = -0.025
    experiment._configure_route(model, route)
    return model


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def _rewrite_predictions(root, change):
    manifest = _read(root / "experiment.json")
    entry = manifest["runs"][0]
    path = root / entry["directory"] / "test-predictions.jsonl"
    rows = _jsonl(path)
    change(rows)
    _write_jsonl(path, rows)
    entry["predictions_sha256"] = file_hash(path)
    _write(root / "experiment.json", manifest)


@pytest.fixture
def saved_experiment(tmp_path):
    """Real safe heads plus independently assembled, fully hashed study records."""
    root = tmp_path / "study"
    root.mkdir()
    frames = [
        _frame("train", "training-molecule", 0),
        _frame("validation", "validation-molecule", 1),
        _frame("test-a0", "test-molecule-a", 2),
        _frame("test-a1", "test-molecule-a", 3),
        _frame("test-b0", "test-molecule-b", 4),
        _frame("test-b1", "test-molecule-b", 5),
    ]
    splits = {"train": ["train"], "validation": ["validation"],
              "test": [frame.frame_id for frame in frames[2:]]}
    data_path = save_reference_dataset(
        frames, root / "dataset", metadata={"splits": splits},
    )
    training = _read(EXAMPLE)
    training["manifest"] = str(data_path)
    training["inference"]["supported_atomic_numbers"] = [1]
    inference = {**training["inference"], "library_identity": LIBRARY}
    config = RadialInferenceConfig.from_dict(inference)
    protocol = {
        "format": experiment.FORMAT, "version": 1,
        "training": training, "splits": splits, "seeds": SEEDS,
        "bootstrap_seed": 19, "bootstrap_replicates": 4000,
        "library_sha256": LIBRARY["library_sha256"],
        **dataset_identity(data_path),
    }
    protocol_hash = canonical_hash(protocol)
    _write(root / "protocol.json", protocol)
    (root / "protocol.sha256").write_text(protocol_hash + "\n")
    calibration = {
        "format": "deepxtb.initial_calibration", "version": 1, "fitted": True,
        "offsets_hartree": {"1": -0.025},
        "training_frame_ids": ["train"], "training_group_ids": ["training-molecule"],
        "library_identity": LIBRARY, "scc_settings": dict(config.scc_settings),
        "split_sha256": canonical_hash(splits), **dataset_identity(data_path),
    }
    _write(root / "initial_calibration.json", calibration)
    baseline_rows = []
    for frame in frames[2:]:
        baseline_rows.append({
            "frame_id": frame.frame_id, "structure_sha256": structure_hash(frame),
            "energy_unit": "hartree", "raw_status": "PASS", "calibrated_status": "PASS",
            "raw_energy_hartree": frame.energy + 0.2,
            "calibrated_energy_hartree": frame.energy + 0.15,
            "scc_metadata": _metadata(),
        })
    _write_jsonl(root / "baselines.jsonl", baseline_rows)
    manifest = {
        "format": experiment.FORMAT, "version": 1, "protocol_sha256": protocol_hash,
        "runs": [], "baselines": {
            "predictions_sha256": file_hash(root / "baselines.jsonl"),
            "calibration_sha256": file_hash(root / "initial_calibration.json"),
            "cost": {"native_scc_solves": 4, "scc_iterations": 16},
        },
    }
    for seed in SEEDS:
        for route in experiment.ROUTES:
            run = root / f"{seed}-{route}"
            run.mkdir()
            model = _model(config, route=route, seed=seed)
            save_radial_inference_bundle(model, run / "best" / "head", config=config)
            artifact = {
                "format": "deepxtb.feedback_comparator", "version": 1,
                "route": route, "seed": seed, "protocol_sha256": protocol_hash,
                "head_sha256": experiment._head_hash(run / "best" / "head"),
                "calibration": copy.deepcopy(calibration),
                "parameter_counts": {
                    "total": sum(p.numel() for p in model.parameters()),
                    "trainable": sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                },
                "initial_offsets_applied": "once_by_frozen_head_element_constants",
            }
            _write(run / "best" / "route.json", artifact)
            resolved = copy.deepcopy(training)
            resolved["optimization"]["seed"] = seed
            resolved["splits"] = splits
            resolved["inference"] = config.as_dict()
            _write(run / "resolved_config.json", resolved)
            _write(run / "initial_calibration.json", calibration)
            _write(run / "run_identity.json", {
                "seed": seed, "library_identity": LIBRARY,
                "scc_settings": dict(config.scc_settings),
                "resolved_config_sha256": canonical_hash(resolved),
                **dataset_identity(data_path), "split_sha256": canonical_hash(splits),
            })
            _write(run / "metrics.json", {"status": "PASS", "epochs": []})
            rows = []
            errors = {"geometry": [0.2, 0.2, 0.2, 0.2],
                      "frozen": [0.02, 0.04, 0.08, 0.1],
                      "self_consistent": [0.01, 0.03, 0.02, 0.04]}[route]
            for index, frame in enumerate(frames[2:]):
                rows.append({
                    "frame_id": frame.frame_id,
                    "structure_sha256": structure_hash(frame),
                    "seed": seed, "route": route, "energy_unit": "hartree",
                    "status": "PASS", "energy_hartree": frame.energy + errors[index]
                    + (seed - SEEDS[0]) * 0.001,
                    "raw_energy_hartree": frame.energy + 0.2,
                    "calibrated_energy_hartree": frame.energy + 0.15,
                    "scc_metadata": _metadata(route), "wall_seconds": 0.001,
                })
                if route == "self_consistent":
                    rows[-1]["callback_disabled_baseline_hartree"] = (
                        rows[-1]["raw_energy_hartree"]
                    )
            _write_jsonl(run / "test-predictions.jsonl", rows)
            entry = {
                "seed": seed, "route": route, "directory": run.name, "status": "PASS",
                "predictions_sha256": file_hash(run / "test-predictions.jsonl"),
                "artifact_sha256": canonical_hash(artifact),
                "model_sha256": artifact["head_sha256"],
                "training_cost": {"native_scc_solves": 3, "scc_iterations": 12},
            }
            for filename in (
                "resolved_config.json", "run_identity.json", "metrics.json",
                "initial_calibration.json",
            ):
                entry[filename + "_sha256"] = file_hash(run / filename)
            manifest["runs"].append(entry)
    _write(root / "experiment.json", manifest)
    return root


def test_offline_group_bootstrap_recomputes_without_native(
    saved_experiment, monkeypatch,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("offline evaluation must not load native libraries")

    monkeypatch.setattr(experiment, "ComparatorBridge", forbidden)
    report = experiment.evaluate_experiment(saved_experiment)
    assert report["status"] == "PASS"
    assert len(report["seed_metrics"]) == 9
    assert len(report["common_success_ids"]) == 4
    baseline = report["baseline_metrics"]
    assert baseline["raw"]["conditional"]["mae_hartree"] == pytest.approx(0.2)
    assert baseline["calibrated"]["conditional"]["mae_hartree"] == pytest.approx(0.15)
    assert report["independent_baseline_cost"] == {
        "native_scc_solves": 4, "scc_iterations": 16,
    }
    effect = report["feedback_effect"]
    assert effect["group_mean_delta_hartree"] == pytest.approx({
        "test-molecule-a": 0.01, "test-molecule-b": 0.06,
    })
    interval = effect["paired_group_bootstrap_95_percent_interval_hartree"]
    assert interval == pytest.approx([0.01, 0.06])
    assert experiment.evaluate_experiment(saved_experiment) == report
    cli_report = saved_experiment / "offline-report.json"
    assert experiment.main([
        "evaluate", str(saved_experiment), "--output", str(cli_report),
    ]) == 0
    assert _read(cli_report) == report


@pytest.mark.parametrize(
    "mutation", ["duplicate", "unknown", "unconverged", "wrong_structure"],
)
def test_rehashed_corrupt_predictions_are_rejected(saved_experiment, mutation):
    def change(rows):
        if mutation == "duplicate":
            rows.append(copy.deepcopy(rows[0]))
        elif mutation == "unknown":
            rows[0]["frame_id"] = "invented"
        elif mutation == "unconverged":
            rows[0]["scc_metadata"]["scc_converged"] = False
        else:
            rows[0]["structure_sha256"] = "b" * 64

    _rewrite_predictions(saved_experiment, change)
    with pytest.raises((ValueError, SCCValidationError)):
        experiment.evaluate_experiment(saved_experiment)


def test_missing_learned_id_preserves_baseline_coverage(saved_experiment):
    _rewrite_predictions(saved_experiment, lambda rows: rows.pop(0))
    report = experiment.evaluate_experiment(saved_experiment)
    assert report["status"] == "INCOMPLETE"
    assert "test-a0" not in report["common_success_ids"]
    assert any(row["frame_id"] == "test-a0" and row["failure"] == "missing ID"
               for row in report["failures"])
    assert report["baseline_metrics"]["raw"]["coverage"] == 1.0
    assert report["baseline_metrics"]["calibrated"]["coverage"] == 1.0
    assert next(row for row in report["seed_metrics"] if row["seed"] == 11
                and row["route"] == "geometry")["coverage"] == 0.75


@pytest.mark.parametrize("status", ["FAIL", "RUNNING", "SKIP", None])
def test_run_status_cannot_be_hidden_by_successful_prediction_rows(
    saved_experiment, status,
):
    manifest = _read(saved_experiment / "experiment.json")
    manifest["runs"][0].update(status=status, failure="interrupted training")
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises(ValueError, match="run|status|successful"):
        experiment.evaluate_experiment(saved_experiment)


def test_failed_run_reason_survives_offline_recomputation(saved_experiment):
    manifest = _read(saved_experiment / "experiment.json")
    entry = manifest["runs"][0]
    entry.update(status="FAIL", failure="nonfinite training gradient")
    prediction_path = saved_experiment / entry["directory"] / "test-predictions.jsonl"
    rows = _jsonl(prediction_path)
    for row in rows:
        row.update(status="FAIL", energy_hartree=None, failure="training failed")
    _write_jsonl(prediction_path, rows)
    entry["predictions_sha256"] = file_hash(prediction_path)
    _write(saved_experiment / "experiment.json", manifest)
    report = experiment.evaluate_experiment(saved_experiment)
    assert report["status"] == "INCOMPLETE"
    assert report["run_failures"] == [{
        "seed": entry["seed"], "route": entry["route"],
        "failure": "nonfinite training gradient",
    }]
    assert report["baseline_metrics"]["raw"]["coverage"] == 1.0
    assert report["common_success_ids"] == []


def test_one_common_molecule_group_has_no_confidence_interval(saved_experiment):
    def drop_group(rows):
        rows[:] = [row for row in rows if not row["frame_id"].startswith("test-b")]

    _rewrite_predictions(saved_experiment, drop_group)
    report = experiment.evaluate_experiment(saved_experiment)
    assert report["test_group_count"] == 1
    effect = report["feedback_effect"]
    assert effect["paired_group_bootstrap_95_percent_interval_hartree"] is None
    assert effect["uncertainty_status"] == "UNAVAILABLE_INSUFFICIENT_GROUPS"


@pytest.mark.parametrize("mutation", ["test_calibration", "budget", "artifact_route"])
def test_rehashed_semantic_provenance_corruption_fails(saved_experiment, mutation):
    manifest = _read(saved_experiment / "experiment.json")
    entry = manifest["runs"][0]
    root = saved_experiment / entry["directory"]
    if mutation == "test_calibration":
        path = root / "initial_calibration.json"
        calibration = _read(path)
        calibration["training_frame_ids"] = ["test-a0"]
        calibration["training_group_ids"] = ["test-molecule-a"]
        _write(path, calibration)
        entry["initial_calibration.json_sha256"] = file_hash(path)
        artifact_path = root / "best" / "route.json"
        artifact = _read(artifact_path)
        artifact["calibration"] = copy.deepcopy(calibration)
        _write(artifact_path, artifact)
        entry["artifact_sha256"] = canonical_hash(artifact)
    elif mutation == "budget":
        path = root / "resolved_config.json"
        resolved = _read(path)
        resolved["optimization"]["epochs"] += 1
        _write(path, resolved)
        entry["resolved_config.json_sha256"] = file_hash(path)
    else:
        path = root / "best" / "route.json"
        artifact = _read(path)
        artifact["route"] = "frozen"
        _write(path, artifact)
        entry["artifact_sha256"] = canonical_hash(artifact)
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises(ValueError):
        experiment.evaluate_experiment(saved_experiment)


def test_prediction_generation_rejects_finite_unconverged_energy():
    frame = _frame("held-out", "held-out-group", 0)
    model = SimpleNamespace(element_constants=torch.tensor([0.0, -0.025]))
    metadata = _metadata()
    metadata["scc_converged"] = False
    bridge = SimpleNamespace(
        model=model, cpu_threads=1, electronic_temperature=0.0,
        max_scc_iterations=250, charge_tolerance=1e-6, energy_tolerance=1e-8,
        baseline_energy=lambda structure: -0.8,
        self_consistent_torch=lambda *args, **kwargs: SimpleNamespace(
            energy=torch.tensor(-1.0), metadata=metadata,
        ),
    )
    rows = experiment._prediction_records([frame], bridge, 11, "frozen")
    assert rows[0]["status"] == "FAIL"
    assert "conver" in rows[0]["failure"]["reason"].lower()


@pytest.mark.parametrize("route", ["frozen", "self_consistent"])
def test_comparator_translates_facade_identity_and_preserves_conflict_guard(route):
    settings = SCCSettings()
    model = DeepXTBDPA4Model(19, 8, hidden_dim=4).double()
    calls = []

    class Native:
        def __init__(self):
            self.calculation_settings = settings
            self.native_backend = "cpu"
            self.cpu_threads = 1
            self.electronic_temperature = 0.0
            self.max_scc_iterations = settings.max_scc_iterations
            self.charge_tolerance = settings.charge_tolerance
            self.energy_tolerance = settings.energy_tolerance
            self.model = model

        def _compute_native(self):
            return SimpleNamespace(metadata={"scc_iterations": 4})

        def capture_baseline_snapshot(self, structure):
            self._compute_native()
            return SimpleNamespace(energy=-0.8)

        def self_consistent_torch(self, structure, **kwargs):
            assert kwargs["backend"].sc_bridge is self
            calls.append("self_consistent")
            return SimpleNamespace(route="self-consistent-result", metadata={})

        def frozen_baseline_torch(self, structure, **kwargs):
            assert kwargs["backend"].sc_bridge is self
            calls.append("frozen")
            return SimpleNamespace(route="frozen-result", metadata={
                "baseline_scc_solves": 0, "total_scc_solves": 0,
            })

    native = Native()
    bundle = SimpleNamespace(
        model=model, make_bridge=lambda **kwargs: native,
        validate_structure=lambda structure: None,
    )
    bridge = experiment.ComparatorBridge(bundle, "fake-library", route)
    structure = StructureInput(np.array([1, 1]), np.array([[0, 0, 0], [1.4, 0, 0]]))
    result = bridge.self_consistent_torch(
        structure, correction_model=model, backend=XTBloomBackend(sc_bridge=bridge),
    )
    expected = "frozen-result" if route == "frozen" else "self-consistent-result"
    assert result.route == expected
    assert calls == [route]
    if route == "frozen":
        assert result.metadata["baseline_scc_solves"] == 1
        assert result.metadata["total_scc_solves"] == 1
        assert bridge.cost["native_scc_solves"] == 1
        cached = bridge.self_consistent_torch(
            structure, correction_model=model,
            backend=XTBloomBackend(sc_bridge=bridge),
        )
        assert cached.metadata["baseline_scc_solves"] == 0
        assert cached.metadata["total_scc_solves"] == 0
        assert bridge.cost["native_scc_solves"] == 1
        assert bridge.cost["snapshot_cache_hits"] == 1
        assert calls == [route, route]
    completed_calls = list(calls)
    with pytest.raises(ValueError, match="conflicting"):
        bridge.self_consistent_torch(
            structure, correction_model=model,
            backend=XTBloomBackend(sc_bridge=bridge, max_scc_iterations=1),
        )
    assert calls == completed_calls


def test_comparator_loader_preserves_route_and_frozen_calibration(
    saved_experiment, monkeypatch,
):
    protocol = _read(saved_experiment / "protocol.json")
    protocol_hash = canonical_hash(protocol)
    artifact_dir = saved_experiment / "11-frozen" / "best"
    observed = []

    def factory(bundle, library, route):
        observed.append((library, route))
        return SimpleNamespace(model=bundle.model, route=route)

    monkeypatch.setattr(experiment, "ComparatorBridge", factory)
    bridge, artifact = experiment.load_comparator(
        artifact_dir, library="unused-native", protocol_hash=protocol_hash,
        protocol=protocol, expected_route="frozen",
    )
    assert observed == [("unused-native", "frozen")]
    assert bridge.route == artifact["route"] == "frozen"
    assert bridge.model.element_constants.detach().tolist() == [0.0, -0.025]
    with pytest.raises(ValueError, match="route identity"):
        experiment.load_comparator(
            artifact_dir, library="unused-native", protocol_hash=protocol_hash,
            protocol=protocol, expected_route="self_consistent",
        )
    assert len(observed) == 1


@pytest.mark.parametrize("mutation", ["manifest_bytes", "coordinates"])
def test_comparator_predict_rejects_changed_dataset_before_native_loading(
    saved_experiment, monkeypatch, mutation,
):
    protocol = _read(saved_experiment / "protocol.json")
    manifest_path = Path(protocol["training"]["manifest"])
    if mutation == "manifest_bytes":
        manifest_path.write_text(manifest_path.read_text() + "\n")
    else:
        manifest = _read(manifest_path)
        frame = next(record for record in manifest["records"]
                     if record["frame_id"] == "test-a0")
        array_path = manifest_path.parent / frame["arrays"]
        with np.load(array_path, allow_pickle=False) as stored:
            arrays = {name: stored[name].copy() for name in stored.files}
        arrays["positions"][1, 0] += 0.2
        np.savez_compressed(array_path, **arrays)

    def forbidden(*args, **kwargs):
        raise AssertionError("changed protocol data must fail before native loading")

    monkeypatch.setattr(experiment, "ComparatorBridge", forbidden)
    with pytest.raises(ValueError, match="dataset hash"):
        experiment.load_comparator(
            saved_experiment / "11-frozen" / "best", library="unused-native",
            protocol_hash=canonical_hash(protocol), protocol=protocol,
            expected_route="frozen",
        )


def test_relative_energy_requires_the_same_reference_anchor():
    frames = [
        _frame("anchor", "same-molecule", 0),
        _frame("middle", "same-molecule", 1),
        _frame("high", "same-molecule", 2),
    ]
    rows = [
        {"frame_id": "anchor", "energy_hartree": -0.9},
        {"frame_id": "middle", "energy_hartree": -0.87},
        {"frame_id": "high", "energy_hartree": -0.83},
    ]
    complete = experiment._errors(rows, frames, "energy_hartree")
    assert complete["relative_mae_hartree"] == pytest.approx((0 + 0.02 + 0.05) / 3)
    missing_anchor = experiment._errors(rows[1:], frames, "energy_hartree")
    assert missing_anchor["relative_mae_hartree"] is None
    assert missing_anchor["relative_group_count"] == 0


@pytest.mark.parametrize("mutation", ["duplicate", "unknown", "unconverged"])
def test_rehashed_baseline_corruption_fails(saved_experiment, mutation):
    manifest = _read(saved_experiment / "experiment.json")
    path = saved_experiment / "baselines.jsonl"
    rows = _jsonl(path)
    if mutation == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "unknown":
        rows[0]["frame_id"] = "invented"
    else:
        rows[0]["scc_metadata"]["scc_converged"] = False
    _write_jsonl(path, rows)
    manifest["baselines"]["predictions_sha256"] = file_hash(path)
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises((ValueError, SCCValidationError)):
        experiment.evaluate_experiment(saved_experiment)


def test_missing_baseline_id_cannot_disappear_from_coverage(saved_experiment):
    manifest = _read(saved_experiment / "experiment.json")
    path = saved_experiment / "baselines.jsonl"
    rows = _jsonl(path)
    rows.pop(0)
    _write_jsonl(path, rows)
    manifest["baselines"]["predictions_sha256"] = file_hash(path)
    _write(saved_experiment / "experiment.json", manifest)
    report = experiment.evaluate_experiment(saved_experiment)
    assert report["status"] == "INCOMPLETE"
    for route in ("raw", "calibrated"):
        assert report["baseline_metrics"][route]["coverage"] == 0.75
        assert any(row["frame_id"] == "test-a0" and row["route"] == route
                   for row in report["failures"])
    assert "test-a0" not in report["common_success_ids"]


@pytest.mark.parametrize("mutation", ["cutoff", "head_capacity"])
def test_rewrapped_incompatible_bundle_cannot_claim_matched_protocol(
    saved_experiment, monkeypatch, mutation,
):
    protocol = _read(saved_experiment / "protocol.json")
    directory = saved_experiment / "11-frozen" / "best"
    bundle = load_radial_inference_bundle(directory / "head")
    if mutation == "cutoff":
        changed = bundle.config.as_dict()
        changed["cutoff"] += 1.0
        changed_config = RadialInferenceConfig.from_dict(changed)
        changed_model = bundle.model
    else:
        changed_config = bundle.config
        changed_model = _model(changed_config, hidden_dim=12)
    save_radial_inference_bundle(
        changed_model, directory / "head", config=changed_config,
    )
    artifact_path = directory / "route.json"
    artifact = _read(artifact_path)
    artifact["head_sha256"] = experiment._head_hash(directory / "head")
    _write(artifact_path, artifact)

    def forbidden(*args, **kwargs):
        raise AssertionError("incompatible bundle must fail before native loading")

    monkeypatch.setattr(experiment, "ComparatorBridge", forbidden)
    with pytest.raises(ValueError, match="protocol|configuration|capacity|head"):
        experiment.load_comparator(
            directory, library="unused-native", protocol_hash=canonical_hash(protocol),
            protocol=protocol, expected_route="frozen",
        )


@pytest.mark.parametrize("mutation", ["constants", "geometry_encoder"])
def test_offline_checks_actual_comparator_head_semantics(saved_experiment, mutation):
    manifest = _read(saved_experiment / "experiment.json")
    entry = manifest["runs"][0]
    root = saved_experiment / entry["directory"]
    bundle = load_radial_inference_bundle(root / "best" / "head")
    with torch.no_grad():
        if mutation == "constants":
            bundle.model.element_constants[1] += 0.1
        else:
            next(bundle.model.electronic_encoder.parameters()).fill_(0.1)
    save_radial_inference_bundle(
        bundle.model, root / "best" / "head", config=bundle.config,
    )
    artifact_path = root / "best" / "route.json"
    artifact = _read(artifact_path)
    artifact["head_sha256"] = experiment._head_hash(root / "best" / "head")
    _write(artifact_path, artifact)
    entry.update(
        model_sha256=artifact["head_sha256"], artifact_sha256=canonical_hash(artifact),
    )
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises(ValueError, match="calibration|active electronic"):
        experiment.evaluate_experiment(saved_experiment)


def test_unfitted_calibration_cannot_bypass_protocol_validation(saved_experiment):
    manifest = _read(saved_experiment / "experiment.json")
    entry = manifest["runs"][0]
    root = saved_experiment / entry["directory"]
    calibration_path = root / "initial_calibration.json"
    calibration = _read(calibration_path)
    calibration.update(fitted=False, offsets_hartree={})
    _write(calibration_path, calibration)
    entry["initial_calibration.json_sha256"] = file_hash(calibration_path)
    artifact_path = root / "best" / "route.json"
    artifact = _read(artifact_path)
    artifact["calibration"] = copy.deepcopy(calibration)
    _write(artifact_path, artifact)
    entry["artifact_sha256"] = canonical_hash(artifact)
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises(ValueError, match="require fitted initial calibration"):
        experiment.evaluate_experiment(saved_experiment)


def test_feedback_offline_requires_genuine_no_feedback_markers(saved_experiment):
    def relabel_corrected_density(rows):
        rows[0]["scc_metadata"]["baseline_observer"] = False
        rows[0]["scc_metadata"]["learned_potential_injected"] = True

    _rewrite_predictions(saved_experiment, relabel_corrected_density)
    with pytest.raises(ValueError, match="no-feedback|uncorrected"):
        experiment.evaluate_experiment(saved_experiment)


def test_callback_disabled_baseline_must_match_frozen_baseline(saved_experiment):
    manifest = _read(saved_experiment / "experiment.json")
    entry = next(row for row in manifest["runs"] if row["route"] == "self_consistent")
    path = saved_experiment / entry["directory"] / "test-predictions.jsonl"
    rows = _jsonl(path)
    rows[0]["callback_disabled_baseline_hartree"] += 0.1
    _write_jsonl(path, rows)
    entry["predictions_sha256"] = file_hash(path)
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises(ValueError, match="baselines differ"):
        experiment.evaluate_experiment(saved_experiment)


def test_global_calibration_must_match_every_learned_route(saved_experiment):
    calibration_path = saved_experiment / "initial_calibration.json"
    calibration = _read(calibration_path)
    calibration["offsets_hartree"]["1"] = -0.03
    _write(calibration_path, calibration)
    baseline_path = saved_experiment / "baselines.jsonl"
    rows = _jsonl(baseline_path)
    for row in rows:
        row["calibrated_energy_hartree"] = row["raw_energy_hartree"] - 0.06
    _write_jsonl(baseline_path, rows)
    manifest = _read(saved_experiment / "experiment.json")
    manifest["baselines"].update(
        predictions_sha256=file_hash(baseline_path),
        calibration_sha256=file_hash(calibration_path),
    )
    _write(saved_experiment / "experiment.json", manifest)
    with pytest.raises(ValueError, match="calibration differs"):
        experiment.evaluate_experiment(saved_experiment)


@pytest.mark.parametrize("nn_device", [None, "cpu", "cuda"])
def test_failed_training_preserves_all_routes_seeds_and_requested_ids(
    saved_experiment, monkeypatch, nn_device,
):
    protocol = _read(saved_experiment / "protocol.json")
    training = protocol["training"]
    training.pop("execution", None)
    if nn_device is not None:
        training["execution"] = {"nn_device": nn_device, "scc_backend": "cpu"}
    training_path = saved_experiment / "training.json"
    _write(training_path, training)
    source_root = Path(__file__).resolve().parents[1]
    scientific = _read(source_root / "examples" / "feedback_protocol.json")
    scientific["seeds"] = SEEDS
    scientific["reference_subset"] = "synthetic failure fixture"
    scientific["source_selection"] = "all synthetic groups retained"
    scientific["training"].update({
        key: training["optimization"][key]
        for key in ("epochs", "batch_size", "learning_rate", "shuffle")
    })
    scientific_path = saved_experiment / "science.json"
    _write(scientific_path, scientific)
    execution = _read(source_root / "examples" / "feedback_experiment.json")
    execution.update(
        training_config="training.json", scientific_protocol="science.json",
        seeds=SEEDS, prior_information="synthetic failure propagation fixture",
    )
    config = saved_experiment / "execution.json"
    _write(config, execution)
    library = saved_experiment / "not-a-native-library.so"
    library.write_bytes(b"synthetic placeholder: this must never be loaded")
    attempted = []

    def fail_training(config_path, *, output, **kwargs):
        del kwargs
        assert _read(Path(config_path))["execution"] == {
            "nn_device": "cpu", "scc_backend": "cpu",
        }
        seed = _read(Path(config_path))["optimization"]["seed"]
        attempted.append((seed, Path(output).name.split("-", 1)[1]))
        if len(attempted) == 1:
            raise FloatingPointError("synthetic invalid gradient")
        raise RuntimeError("synthetic SCC unavailable")

    def forbidden_native(*args, **kwargs):
        raise AssertionError("failed synthetic runs must never load native SCC")

    monkeypatch.setattr(experiment, "run_training", fail_training)
    monkeypatch.setattr(experiment, "ComparatorBridge", forbidden_native)
    output = saved_experiment / "failed-study"
    if nn_device == "cuda":
        with pytest.raises(ValueError, match="requires CPU reference execution"):
            experiment.run_experiment(config, library=library, output=output)
        assert not attempted and not output.exists()
        return
    report = experiment.run_experiment(config, library=library, output=output)
    assert set(attempted) == {
        (seed, route) for seed in SEEDS for route in experiment.ROUTES
    }
    assert len(attempted) == 9
    assert report["status"] == "INCOMPLETE"
    assert report["common_success_ids"] == []
    assert report["baseline_metrics"]["raw"]["coverage"] == 0.0
    assert report["baseline_metrics"]["calibrated"]["coverage"] == 0.0
    manifest = _read(output / "experiment.json")
    assert "FloatingPointError" in manifest["runs"][0]["failure"]
    expected_ids = set(protocol["splits"]["test"])
    for entry in manifest["runs"]:
        assert entry["status"] == "FAIL"
        rows = _jsonl(output / entry["directory"] / "test-predictions.jsonl")
        assert {row["frame_id"] for row in rows} == expected_ids
        assert all(row["status"] == "FAIL" for row in rows)
    baselines = _jsonl(output / "baselines.jsonl")
    assert {row["frame_id"] for row in baselines} == expected_ids
    assert all(row["raw_status"] == row["calibrated_status"] == "FAIL"
               for row in baselines)
