"""Coverage, leakage and saved-model prediction contracts (#75)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepxtb.backend import SCCValidationError
from deepxtb.prediction import (
    canonical_hash,
    dataset_identity,
    evaluate_predictions,
    load_calibration,
    predict_frames,
    read_predictions,
    run_prediction,
    select_frames,
    write_predictions,
)
from deepxtb.reference_data import (
    ReferenceDataset,
    ReferenceFrame,
    save_reference_dataset,
)


def _frame(name, *, group=None, energy=-1.0, distance=1.4, forces=None):
    return ReferenceFrame.from_arrays(
        frame_id=name,
        group_id=name if group is None else group,
        atomic_numbers=[1, 1],
        positions=[[0, 0, 0], [distance, 0, 0]],
        charge=0,
        multiplicity=1,
        position_unit="bohr",
        energy=energy,
        energy_unit="hartree",
        forces=forces,
        force_unit="hartree/bohr" if forces is not None else None,
        force_convention="force" if forces is not None else None,
        electronic_temperature=0.0,
        method="reference",
        source="fixture",
        source_version="1",
    )


def _descriptor_metadata():
    return {
        "mode": "smooth_trace", "descriptor_id": "pdm-smooth-trace-v2",
        "projection_id": "native-shell-active-ao-v2", "scale": 4.0,
        "charge_orders": [1, 2, 3, 4], "spin_orders": [1, 2, 3, 4],
    }


def _metadata():
    return {
        "scc_validation": "strict",
        "scc_valid": True,
        "scc_status": 0,
        "scc_converged": True,
        "scc_iterations": 4,
        "energy_kind": "internal_energy",
        "energy_unit": "hartree",
        "electronic_temperature": 0.0,
        "nn_device": "cpu",
        "model_dtype": "torch.float64",
        "scc_backend": "cpu",
        "native_precision": "float64",
        "native_callback": True,
        "representation": _descriptor_metadata(),
        "projection_mode": "native-shell",
        "callback_metadata": {"descriptor": {"shell_sizes": [1]}},
    }


class FakeBridge:
    def __init__(self, fail_raw=False, fail_learned=False, diagnostic=False):
        self.fail_raw = fail_raw
        self.fail_learned = fail_learned
        self.diagnostic = diagnostic
        self.closed = False

    def baseline_singlepoint(self, structure, *, request_forces=False):
        if self.fail_raw:
            raise SCCValidationError("raw did not converge", iterations=1)
        metadata = {
            **_metadata(), "native_callback": False,
            "corrected_scc_solves": 0, "baseline_scc_solves": 1,
            "force_displaced_scc_solves": 0, "total_scc_solves": 1,
        }
        return SimpleNamespace(
            energy=-0.8, metadata=metadata,
            forces=np.zeros_like(structure.positions) if request_forces else None,
        )

    def self_consistent_torch(self, structure, **kwargs):
        assert torch.is_grad_enabled()
        requested = kwargs["request_forces"]
        if self.fail_learned:
            raise SCCValidationError("learned did not converge", iterations=2)
        metadata = _metadata()
        displaced = 6 * len(structure.atomic_numbers) if requested else 0
        metadata.update({
            "corrected_scc_solves": 1 + displaced,
            "baseline_scc_solves": 1,
            "force_displaced_scc_solves": displaced,
            "total_scc_solves": 2 + displaced,
            "strict_nn_forces": requested,
            "force_forward_mode": (
                getattr(self, "force_mode", "native") if requested else "none"
            ),
            "force_parameter_gradient_mode": (
                "finite_difference_total_scc" if requested else "none"
            ),
            "force_finite_difference_step": (
                getattr(self, "finite_difference_step", 1e-4) if requested else None
            ),
        })
        if self.diagnostic:
            metadata["scc_validation"] = "diagnostic-only"
        return SimpleNamespace(
            energy=torch.tensor(-0.95, dtype=torch.float64), metadata=metadata,
            forces=(
                torch.full(structure.positions.shape, -0.1, dtype=torch.float64)
                if requested else None
            ),
        )

    def close(self):
        self.closed = True


def _bundle():
    return SimpleNamespace(
        model=torch.nn.Linear(1, 1).double(),
        config=SimpleNamespace(scc_settings={"electronic_temperature": 0.0}),
    )


def _records(frames, bridge=None):
    calibration_provenance = {
        "manifest_sha256": "manifest", "dataset_sha256": "dataset",
        "split_sha256": "split", "library_identity": {"version": "fixture"},
        "scc_settings": {"electronic_temperature": 0.0},
    }
    return predict_frames(
        _bundle(),
        frames,
        bridge=FakeBridge() if bridge is None else bridge,
        provenance={
            "expected_frame_ids": [f.frame_id for f in frames],
            "model_sha256": "model",
            **calibration_provenance,
        },
        calibration={
            "fitted": True, "offsets_hartree": {"1": -0.025},
            "training_frame_ids": ["training-only"],
            "training_group_ids": ["training-only"],
            **calibration_provenance,
        },
    )


def test_prediction_offsets_are_initial_table_and_unlabeled_stays_unlabeled(tmp_path):
    frames = [_frame("test"), _frame("unlabeled", energy=None)]
    records = _records(frames)
    assert records[0]["predictions"]["raw"]["energy"] == -0.8
    assert records[0]["predictions"]["calibrated"]["energy"] == pytest.approx(-0.85)
    assert "reference_energy" not in records[1]
    report = evaluate_predictions(frames, records)
    assert report["labeled_count"] == 1
    assert report["routes"]["raw"]["conditional_metrics"][
        "total_energy_mae"
    ] == pytest.approx(0.2)
    assert report["routes"]["calibrated"]["conditional_metrics"][
        "per_atom_energy_mae"
    ] == pytest.approx(0.075)
    assert report["routes"]["learned"]["conditional_metrics"]["count"] == 1
    path = tmp_path / "predictions.jsonl"
    write_predictions(records, path)
    assert read_predictions(path) == records
    with pytest.raises(FileExistsError):
        write_predictions(records, path)


def test_partial_coverage_and_different_failures_are_explicit():
    frames = [_frame("one"), _frame("two"), _frame("missing")]
    records = _records(frames)
    records.pop()
    records[0]["predictions"]["learned"] = {
        "status": "failed",
        "energy": None,
        "failure_reason": "SCC failed",
        "scc_iterations": 1,
    }
    report = evaluate_predictions(frames, records)
    assert not report["complete_coverage"]
    assert report["missing_frame_ids"] == ["missing"]
    assert report["routes"]["learned"]["coverage"] == pytest.approx(1 / 3)
    assert report["routes"]["learned"]["failed_frame_ids"] == ["one"]
    assert report["common_success_frame_ids"] == ["two"]
    assert report["routes"]["raw"]["conditional_metrics"]["count"] == 2
    assert report["routes"]["raw"]["common_success_metrics"]["count"] == 1
    empty = evaluate_predictions(frames, [])
    assert (
        empty["routes"]["learned"]["conditional_metrics"]["total_energy_rmse"] is None
    )
    assert empty["routes"]["learned"]["coverage"] == 0


def test_swapping_ids_within_one_molecule_group_rejects_wrong_geometries():
    frames = [
        _frame("one", group="same-molecule", distance=1.3, energy=-1.0),
        _frame("two", group="same-molecule", distance=1.6, energy=-0.9),
    ]
    records = _records(frames)
    assert evaluate_predictions(frames, records)["complete_coverage"]
    records[0]["frame_id"], records[1]["frame_id"] = (
        records[1]["frame_id"], records[0]["frame_id"],
    )
    with pytest.raises(ValueError, match="geometry identity"):
        evaluate_predictions(frames, records)


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "unknown",
        "natom",
        "unit",
        "nan",
        "scc",
        "provenance",
        "diagnostic_metadata",
        "invalid_metadata",
        "temperature",
        "energy_kind",
        "calibration",
        "strict_flag",
    ],
)
def test_corrupt_predictions_fail_closed(mutation):
    frames = [_frame("one"), _frame("two")]
    records = _records(frames)
    if mutation == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif mutation == "unknown":
        records[0]["frame_id"] = "invented"
    elif mutation == "natom":
        records[0]["natom"] = 100
    elif mutation == "unit":
        records[0]["units"]["energy"] = "ev"
    elif mutation == "nan":
        records[0]["predictions"]["learned"]["energy"] = float("nan")
    elif mutation == "scc":
        records[0]["predictions"]["learned"]["scc_converged"] = False
    elif mutation == "diagnostic_metadata":
        records[0]["predictions"]["learned"]["metadata"]["scc_validation"] = (
            "diagnostic-only"
        )
    elif mutation == "invalid_metadata":
        records[0]["predictions"]["learned"]["metadata"]["scc_valid"] = False
    elif mutation == "strict_flag":
        records[0]["predictions"]["learned"]["scc_validation"] = "diagnostic-only"
    elif mutation == "temperature":
        records[0]["predictions"]["learned"]["metadata"]["electronic_temperature"] = (
            300.0
        )
    elif mutation == "energy_kind":
        records[0]["predictions"]["learned"]["metadata"]["energy_kind"] = (
            "helmholtz_free_energy"
        )
    elif mutation == "calibration":
        records[0]["predictions"]["calibrated"]["energy"] += 0.1
    else:
        records[1]["provenance"]["model_sha256"] = "changed"
    with pytest.raises(ValueError):
        evaluate_predictions(frames, records)


@pytest.mark.parametrize("failure", ["raw", "learned", "diagnostic"])
def test_failed_or_diagnostic_scc_retains_every_id(failure):
    bridge = FakeBridge(
        fail_raw=failure == "raw",
        fail_learned=failure == "learned",
        diagnostic=failure == "diagnostic",
    )
    frames = [_frame("one"), _frame("two")]
    records = _records(frames, bridge)
    route = "raw" if failure == "raw" else "learned"
    assert [r["frame_id"] for r in records] == ["one", "two"]
    assert all(r["predictions"][route]["status"] == "failed" for r in records)
    report = evaluate_predictions(frames, records)
    assert report["routes"][route]["coverage"] == 0
    assert len(report["routes"][route]["failures"]) == 2


def test_split_ids_and_group_leakage_rejected():
    frames = [_frame("train"), _frame("val"), _frame("test")]
    dataset = ReferenceDataset(tuple(frames))
    splits = {"train": ["train"], "validation": ["val"], "test": ["test"]}
    selected, resolved = select_frames(dataset, partition="test", splits=splits)
    assert selected == [frames[2]]
    assert resolved == splits
    bad = {**splits, "test": ["train"]}
    with pytest.raises(ValueError, match="duplicate"):
        select_frames(dataset, partition="test", splits=bad)
    frames[2] = _frame("test", group="train")
    with pytest.raises(ValueError, match="group crosses"):
        select_frames(ReferenceDataset(tuple(frames)), partition="test", splits=splits)


def test_initial_calibration_verifies_training_provenance(tmp_path):
    frames = [_frame("train"), _frame("val"), _frame("test")]
    dataset = ReferenceDataset(tuple(frames))
    splits = {"train": ["train"], "validation": ["val"], "test": ["test"]}
    config = SimpleNamespace(
        scc_settings={"electronic_temperature": 0.0},
        library_identity={"version": "pinned"},
    )
    identity = {"dataset_sha256": "dataset", "manifest_sha256": "manifest"}
    calibration = {
        "fitted": True,
        "offsets_hartree": {"1": -0.1},
        "training_frame_ids": ["train"],
        "training_group_ids": ["train"],
        **identity,
        "split_sha256": canonical_hash(splits),
        "scc_settings": config.scc_settings,
        "library_identity": config.library_identity,
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration))
    loaded = load_calibration(
        path,
        dataset=dataset,
        frames=[frames[2]],
        config=config,
        identity=identity,
        splits=splits,
    )
    assert loaded["offsets_hartree"] == {"1": -0.1}
    with pytest.raises(ValueError, match="overlap"):
        load_calibration(
            path,
            dataset=dataset,
            frames=[frames[0]],
            config=config,
            identity=identity,
            splits=splits,
        )
    calibration["training_frame_ids"] = ["test"]
    path.write_text(json.dumps(calibration))
    with pytest.raises(ValueError):
        load_calibration(
            path,
            dataset=dataset,
            frames=[frames[2]],
            config=config,
            identity=identity,
            splits=splits,
        )


def test_dataset_identity_covers_npz_bytes(tmp_path):
    manifest = save_reference_dataset([_frame("frame")], tmp_path / "dataset")
    before = dataset_identity(manifest)
    payload = json.loads(manifest.read_text())
    array = manifest.parent / payload["records"][0]["arrays"]
    array.write_bytes(array.read_bytes() + b"changed")
    after = dataset_identity(manifest)
    assert before["manifest_sha256"] == after["manifest_sha256"]
    assert before["dataset_sha256"] != after["dataset_sha256"]


@pytest.mark.parametrize("mutation", [
    "training_id", "training_group", "dataset_sha256", "manifest_sha256",
    "split_sha256", "library_identity", "scc_settings",
])
def test_offline_calibration_provenance_mutations_fail(mutation):
    frames = [_frame("test", group="test-group")]
    records = _records(frames)
    initial = records[0]["calibration"]
    if mutation == "training_id":
        initial["training_frame_ids"] = ["test"]
    elif mutation == "training_group":
        initial["training_group_ids"] = ["test-group"]
    else:
        initial[mutation] = "changed"
    with pytest.raises(ValueError, match="calibration"):
        evaluate_predictions(frames, records)


@pytest.mark.parametrize("mutation", ["validation_ids", "wrong_groups"])
def test_offline_calibration_checks_exact_training_split(mutation):
    frames = [_frame("train"), _frame("validation"), _frame("test")]
    dataset = ReferenceDataset(tuple(frames))
    splits = {
        "train": ["train"], "validation": ["validation"], "test": ["test"],
    }
    records = _records([frames[2]])
    initial = records[0]["calibration"]
    initial["training_frame_ids"] = ["train"]
    initial["training_group_ids"] = ["train"]
    initial["split_sha256"] = canonical_hash(splits)
    records[0]["provenance"]["split_sha256"] = canonical_hash(splits)
    assert evaluate_predictions(
        [frames[2]], records, dataset=dataset, splits=splits,
    )["complete_coverage"]
    if mutation == "validation_ids":
        initial["training_frame_ids"] = ["validation"]
        initial["training_group_ids"] = ["validation"]
    else:
        initial["training_group_ids"] = ["other-group"]
    with pytest.raises(ValueError, match="calibration"):
        evaluate_predictions([frames[2]], records, dataset=dataset, splits=splits)


def test_prediction_closes_bridge_and_cli_offline_recomputes(tmp_path, monkeypatch):
    import deepxtb.prediction as module

    frames = [_frame("one"), _frame("two", energy=None)]
    manifest = save_reference_dataset(frames, tmp_path / "dataset")
    fake = _bundle()
    fake.config = SimpleNamespace(
        scc_settings={"electronic_temperature": 0.0},
        supported_atomic_numbers=(1,),
        library_identity={"version": "fake"},
        descriptor_id="pdm-smooth-trace-v2",
        projection_id="native-shell-active-ao-v2",
        descriptor_config=SimpleNamespace(to_dict=_descriptor_metadata),
        native_backend="cpu",
        descriptor_parameters={}, projection_parameters={"shell_sizes": [1]},
        n_radial=1, cutoff=5.0,
    )
    fake.validate_structure = lambda value: None
    monkeypatch.setattr(
        module, "load_radial_inference_bundle", lambda *args, **kwargs: fake
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "metadata.json").write_text("{}")
    (bundle / "weights.npz").write_bytes(b"weights")
    library = tmp_path / "library.so"
    library.write_bytes(b"fake; not loaded")
    bridge = FakeBridge()
    predictions = tmp_path / "predictions.jsonl"
    records = run_prediction(
        bundle_path=bundle,
        manifest=manifest,
        library_path=library,
        output=predictions,
        bridge_factory=lambda **kwargs: bridge,
    )
    assert bridge.closed
    assert records[0]["calibration"]["fitted"] is False
    assert (
        records[0]["predictions"]["calibrated"]["energy"]
        == records[0]["predictions"]["raw"]["energy"]
    )
    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deepxtb.eval_cli",
            "--manifest",
            str(manifest),
            "--predictions",
            str(predictions),
            "--partition",
            "all",
            "--output",
            str(report),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    actual = json.loads(report.read_text())
    assert actual["routes"]["learned"]["conditional_metrics"]["count"] == 1
    assert actual["complete_coverage"] is True


def _runtime_predictions(
    tmp_path, monkeypatch, *, request_forces=True, bridge=None, **kwargs
):
    import deepxtb.prediction as module

    frames = [
        _frame("labeled", forces=np.full((2, 3), -0.2)),
        _frame("unlabeled", energy=None),
    ]
    manifest = save_reference_dataset(frames, tmp_path / "dataset")
    fake = _bundle()
    fake.config = SimpleNamespace(
        scc_settings={"electronic_temperature": 0.0}, native_backend="cpu",
        library_identity={"version": "fake"}, descriptor_id="pdm-smooth-trace-v2",
        projection_id="native-shell-active-ao-v2", descriptor_parameters={},
        descriptor_config=SimpleNamespace(to_dict=_descriptor_metadata),
        projection_parameters={"shell_sizes": [1]}, n_radial=1, cutoff=5.0,
    )
    fake.validate_structure = lambda value: None
    fake.validate_force_contract = lambda: None
    monkeypatch.setattr(module, "load_radial_inference_bundle", lambda *a, **k: fake)
    bundle_path = tmp_path / "bundle"
    bundle_path.mkdir()
    (bundle_path / "metadata.json").write_text("{}")
    (bundle_path / "weights.npz").write_bytes(b"weights")
    library = tmp_path / "library.so"
    library.write_bytes(b"fake; not loaded")
    bridge = FakeBridge() if bridge is None else bridge

    def factory(**options):
        bridge.force_mode = options.get("force_mode", "native")
        bridge.finite_difference_step = options.get("finite_difference_step", 1e-4)
        return bridge

    records = run_prediction(
        bundle_path=bundle_path, manifest=manifest, library_path=library,
        output=tmp_path / "predictions.jsonl", bridge_factory=factory,
        request_forces=request_forces, **kwargs,
    )
    return frames, records, bridge


@pytest.mark.parametrize("force_mode", ["native", "finite_difference"])
def test_explicit_runtime_force_coverage_and_duplicated_baseline_cost(
    tmp_path, monkeypatch, force_mode
):
    frames, records, bridge = _runtime_predictions(
        tmp_path, monkeypatch, force_mode=force_mode, finite_difference_step=2e-4,
    )
    assert bridge.closed
    assert records[0]["schema_version"] == 2
    for record in records:
        provenance = record["provenance"]
        assert provenance["execution"]["nn_device"] == "cpu"
        assert provenance["execution"]["actual_nn_device"] == "cpu"
        assert provenance["execution"]["actual_scc_backend"] == "cpu"
        assert provenance["execution"]["nn_precision"] == "float64"
        assert provenance["force_request"]["forward_mode"] == force_mode
        routes = record["predictions"]
        assert routes["raw"]["execution"]["nn_device"] is None
        assert routes["raw"]["execution"]["native_callback"] is False
        assert routes["learned"]["execution"]["nn_device"] == "cpu"
        assert routes["calibrated"]["forces"] == routes["raw"]["forces"]
        assert routes["raw"]["work"]["total_scc_solves"] == 1
        assert routes["calibrated"]["work"]["total_scc_solves"] == 0
        assert routes["learned"]["work"]["total_scc_solves"] == 14
        assert record["work"]["total_scc_solves"] == 15
    report = evaluate_predictions(frames, records)
    assert report["force_evaluation"]["requested"] is True
    assert report["force_evaluation"]["labeled_count"] == 1
    assert report["work"]["total_scc_solves"] == 30
    raw = report["routes"]["raw"]["forces"]["conditional_metrics"]
    assert raw["force_mae"] == pytest.approx(0.2)
    metrics = report["routes"]["learned"]["forces"]["conditional_metrics"]
    assert metrics["force_mae"] == pytest.approx(0.1)
    assert metrics["component_count"] == 6
    assert metrics["frame_count"] == 1


def test_energy_and_historical_records_have_no_force_metrics(tmp_path, monkeypatch):
    frames, records, _ = _runtime_predictions(
        tmp_path, monkeypatch, request_forces=False
    )
    assert records[0]["schema_version"] == 2
    assert records[0]["work"]["total_scc_solves"] == 3
    for items in (records, _records(frames)):
        report = evaluate_predictions(frames, items)
        assert report["force_evaluation"]["requested"] is False
        assert all("forces" not in route for route in report["routes"].values())


def test_historical_v1_needs_no_new_runtime_counts_or_representation_fields():
    frames = [_frame("legacy")]
    records = _records(frames)
    for route in records[0]["predictions"].values():
        for key in (
            "corrected_scc_solves", "baseline_scc_solves",
            "force_displaced_scc_solves", "total_scc_solves",
            "representation", "projection_mode", "callback_metadata",
        ):
            route["metadata"].pop(key, None)
    assert records[0]["schema_version"] == 1
    assert evaluate_predictions(frames, records)["complete_coverage"] is True


@pytest.mark.parametrize("mutation", [
    "execution_missing", "force_request_missing", "execution_hash", "force_hash",
    "requested_actual", "metadata_device", "metadata_precision", "metadata_mode",
    "metadata_count", "route_count", "overall_count", "forces_missing", "forces_shape",
    "forces_bool", "forces_mixed_bool", "forces_text", "forces_complex",
    "forces_nan", "calibrated_force",
    "representation_hash", "model_hash", "settings_hash", "version_downgrade",
])
def test_v2_runtime_and_force_records_fail_closed(tmp_path, monkeypatch, mutation):
    frames, records, _ = _runtime_predictions(tmp_path, monkeypatch)
    record = records[0]
    provenance = record["provenance"]
    learned = record["predictions"]["learned"]
    if mutation == "execution_missing":
        provenance.pop("execution")
    elif mutation == "force_request_missing":
        provenance.pop("force_request")
    elif mutation == "execution_hash":
        provenance["execution_sha256"] = "changed"
    elif mutation == "force_hash":
        provenance["force_request_sha256"] = "changed"
    elif mutation == "requested_actual":
        provenance["execution"]["actual_nn_device"] = "cuda:0"
        provenance["execution_sha256"] = canonical_hash(provenance["execution"])
    elif mutation.startswith("metadata_"):
        key, value = {
            "metadata_device": ("nn_device", "cuda:0"),
            "metadata_precision": ("native_precision", "float32"),
            "metadata_mode": ("force_forward_mode", "frozen_density"),
            "metadata_count": ("total_scc_solves", 2),
        }[mutation]
        learned["metadata"][key] = value
    elif mutation == "route_count":
        learned["work"]["total_scc_solves"] = 2
    elif mutation == "overall_count":
        record["work"]["total_scc_solves"] = 14
    elif mutation.startswith("forces_"):
        learned["forces"] = {
            "forces_missing": None, "forces_shape": [[0.0, 0.0, 0.0]],
            "forces_bool": [[True] * 3] * 2, "forces_text": [["0.0"] * 3] * 2,
            "forces_mixed_bool": [[True, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "forces_complex": [[0j] * 3] * 2, "forces_nan": [[float("nan")] * 3] * 2,
        }[mutation]
    elif mutation == "calibrated_force":
        record["predictions"]["calibrated"]["forces"] = [[0.1] * 3] * 2
    elif mutation == "version_downgrade":
        record["schema_version"] = 1
    else:
        provenance[{
            "representation_hash": "representation_sha256",
            "model_hash": "model_sha256", "settings_hash": "settings_sha256",
        }[mutation]] = "changed"
    with pytest.raises(ValueError):
        evaluate_predictions(frames, records)


def test_requested_forces_fail_route_when_backend_omits_them(tmp_path, monkeypatch):
    class MissingForces(FakeBridge):
        def self_consistent_torch(self, structure, **kwargs):
            result = super().self_consistent_torch(structure, **kwargs)
            result.forces = None
            return result

    frames, records, _ = _runtime_predictions(
        tmp_path, monkeypatch, bridge=MissingForces()
    )
    assert all(
        record["predictions"]["learned"]["status"] == "failed" for record in records
    )
    report = evaluate_predictions(frames, records)
    assert report["complete_coverage"] is False
    assert report["work"]["total_scc_solves"] is None
    assert report["routes"]["learned"]["forces"]["coverage"] == 0
    assert report["routes"]["learned"]["forces"]["conditional_metrics"][
        "force_mae"
    ] is None


def test_requested_gpu_cannot_accept_cpu_reconstruction(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="differs from the requested device"):
        _runtime_predictions(tmp_path, monkeypatch, nn_device="cuda")
    assert not (tmp_path / "predictions.jsonl").exists()


@pytest.mark.parametrize("change", ["dtype", "device", "not_tensor"])
def test_learned_force_tensors_retain_nn_placement_and_precision(
    tmp_path, monkeypatch, change
):
    class MisplacedForces(FakeBridge):
        def self_consistent_torch(self, structure, **kwargs):
            result = super().self_consistent_torch(structure, **kwargs)
            if change == "dtype":
                result.forces = result.forces.float()
            elif change == "device":
                result.forces = result.forces.to(device="meta")
            else:
                result.forces = result.forces.numpy()
            return result

    frames, records, _ = _runtime_predictions(
        tmp_path, monkeypatch, bridge=MisplacedForces()
    )
    for record in records:
        learned = record["predictions"]["learned"]
        assert learned["status"] == "failed"
        assert "forces left the requested NN device/precision" in learned[
            "failure_reason"
        ]
        assert learned["forces"] is None
    assert evaluate_predictions(frames, records)["complete_coverage"] is False


@pytest.mark.parametrize("key", [
    "corrected_scc_solves", "baseline_scc_solves", "force_displaced_scc_solves",
    "total_scc_solves",
])
@pytest.mark.parametrize("change", ["missing", "wrong", "boolean"])
def test_v2_baseline_counts_require_native_evidence(
    tmp_path, monkeypatch, key, change
):
    class InvalidBaselineCount(FakeBridge):
        def baseline_singlepoint(self, structure, **kwargs):
            result = super().baseline_singlepoint(structure, **kwargs)
            if change == "missing":
                result.metadata.pop(key)
            else:
                result.metadata[key] = True if change == "boolean" else 99
            return result

    frames, records, _ = _runtime_predictions(
        tmp_path, monkeypatch, bridge=InvalidBaselineCount()
    )
    for record in records:
        assert record["predictions"]["raw"]["status"] == "failed"
        assert record["predictions"]["calibrated"]["status"] == "failed"
        assert record["predictions"]["learned"]["status"] == "success"
    assert evaluate_predictions(frames, records)["complete_coverage"] is False


def _tamper_native_representation(metadata, mutation):
    if mutation == "missing":
        metadata.pop("representation")
    elif mutation == "malformed":
        metadata["representation"] = []
    elif mutation == "projection_mode":
        metadata["projection_mode"] = "deeptab"
    elif mutation == "shell_sizes":
        metadata["callback_metadata"]["descriptor"]["shell_sizes"] = [2]
    elif mutation == "callback_missing":
        metadata.pop("callback_metadata")
    else:
        metadata["representation"][mutation] = {
            "descriptor_id": "pdm-spectrum-v1", "projection_id": "native-shell-v1",
            "scale": 8.0, "charge_orders": [1, 3], "spin_orders": [2, 4],
        }[mutation]


@pytest.mark.parametrize("mutation", [
    "missing", "malformed", "descriptor_id", "projection_id", "scale",
    "charge_orders", "spin_orders", "projection_mode", "shell_sizes",
    "callback_missing",
])
def test_native_representation_must_match_declared_bundle(
    tmp_path, monkeypatch, mutation
):
    class WrongRepresentation(FakeBridge):
        def self_consistent_torch(self, structure, **kwargs):
            result = super().self_consistent_torch(structure, **kwargs)
            _tamper_native_representation(result.metadata, mutation)
            return result

    frames, records, _ = _runtime_predictions(
        tmp_path, monkeypatch, bridge=WrongRepresentation()
    )
    assert all(
        record["predictions"]["learned"]["status"] == "failed" for record in records
    )
    assert evaluate_predictions(frames, records)["complete_coverage"] is False


@pytest.mark.parametrize("mutation", [
    "raw_count", "missing", "malformed", "scale", "charge_orders", "spin_orders",
    "descriptor_id", "projection_id", "projection_mode", "shell_sizes",
    "callback_missing",
])
def test_offline_v2_checks_native_baseline_and_representation_evidence(
    tmp_path, monkeypatch, mutation
):
    frames, records, _ = _runtime_predictions(tmp_path, monkeypatch)
    if mutation == "raw_count":
        records[0]["predictions"]["raw"]["metadata"]["total_scc_solves"] = 100
    else:
        _tamper_native_representation(
            records[0]["predictions"]["learned"]["metadata"], mutation
        )
    with pytest.raises(ValueError):
        evaluate_predictions(frames, records)


@pytest.mark.native_cpu
def test_native_fresh_process_predictions_match_direct(tmp_path, native_cpu_library):
    from deepxtb import DeepXTBDPA4Model, PDMDescriptorConfig
    from deepxtb.bundle import RadialInferenceConfig, save_radial_inference_bundle
    from deepxtb.native_config import inspect_native_library

    report = inspect_native_library(native_cpu_library, kind="cpu")
    assert report.usable
    descriptor = PDMDescriptorConfig(
        mode="smooth_trace", projection_id="native-shell-active-ao-v2", scale=4.0
    )
    config = RadialInferenceConfig(
        n_radial=2,
        cutoff=5.5,
        descriptor_id=descriptor.descriptor_id,
        descriptor_parameters={
            "scale": 4.0,
            "charge_orders": [1, 2, 3, 4],
            "spin_orders": [1, 2, 3, 4],
        },
        projection_id=descriptor.projection_id,
        projection_parameters={"shell_sizes": [1]},
        coordinate_unit="bohr",
        energy_unit="hartree",
        supported_atomic_numbers=(1,),
        supported_states=((0, 1),),
        scc_settings={
            "method": "GFN2-xTB",
            "electronic_temperature": 0.0,
            "max_scc_iterations": 500,
            "charge_tolerance": 1e-10,
            "energy_tolerance": 1e-12,
        },
        library_identity={
            "name": "xTBloom",
            "version": "pinned",
            "library_sha256": report.library_sha256,
        },
    )
    torch.manual_seed(75)
    model = DeepXTBDPA4Model(
        5, 8, hidden_dim=4, output_scale=0.01, descriptor_config=descriptor
    ).double()
    bundle = tmp_path / "bundle"
    save_radial_inference_bundle(model, bundle, config=config)
    manifest = save_reference_dataset([_frame("native")], tmp_path / "dataset")
    direct_path = tmp_path / "direct.jsonl"
    direct = run_prediction(
        bundle_path=bundle,
        manifest=manifest,
        library_path=native_cpu_library,
        output=direct_path,
    )
    fresh_path = tmp_path / "fresh.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deepxtb.predict_cli",
            "--bundle",
            str(bundle),
            "--manifest",
            str(manifest),
            "--library",
            str(native_cpu_library),
            "--output",
            str(fresh_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    fresh = read_predictions(fresh_path)
    assert fresh == direct
    for route in ("raw", "learned"):
        assert fresh[0]["predictions"][route]["scc_converged"]
        assert fresh[0]["predictions"][route]["scc_iterations"] > 0
    assert (
        abs(
            fresh[0]["predictions"]["learned"]["energy"]
            - fresh[0]["predictions"]["raw"]["energy"]
        )
        > 1e-10
    )
