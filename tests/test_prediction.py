"""Coverage, leakage and saved-model prediction contracts (#75)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from types import SimpleNamespace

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


def _frame(name, *, group=None, energy=-1.0, distance=1.4):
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
        electronic_temperature=0.0,
        method="reference",
        source="fixture",
        source_version="1",
    )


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
    }


class FakeBridge:
    def __init__(self, fail_raw=False, fail_learned=False, diagnostic=False):
        self.fail_raw = fail_raw
        self.fail_learned = fail_learned
        self.diagnostic = diagnostic
        self.closed = False

    def baseline_singlepoint(self, structure):
        if self.fail_raw:
            raise SCCValidationError("raw did not converge", iterations=1)
        return SimpleNamespace(energy=-0.8, metadata=_metadata())

    def self_consistent_torch(self, structure, **kwargs):
        assert torch.is_grad_enabled()
        assert kwargs["request_forces"] is False
        if self.fail_learned:
            raise SCCValidationError("learned did not converge", iterations=2)
        metadata = _metadata()
        if self.diagnostic:
            metadata["scc_validation"] = "diagnostic-only"
        return SimpleNamespace(energy=torch.tensor(-0.95), metadata=metadata)

    def close(self):
        self.closed = True


def _bundle():
    return SimpleNamespace(
        model=object(),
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
        descriptor_id="fake",
        projection_id="fake",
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
