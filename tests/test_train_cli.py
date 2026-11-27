"""Portable contracts for the energy command; fake SCC is plumbing evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    ChargeSpinCondition,
    DifferentiableSCCBatchResult,
    DifferentiableSCCResult,
    NativeSCCBridge,
    ReferenceFrame,
    SCCValidationError,
    load_radial_inference_bundle,
    save_reference_dataset,
    train_cli,
)

IDENTITY = {"name": "fake-test-library", "version": "1", "library_sha256": "a" * 64}
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "spice_energy_cpu.json"


@pytest.mark.parametrize("request_forces", [None, 0, 1, "true", []])
def test_baseline_force_request_requires_boolean_before_native(
    request_forces, monkeypatch,
):
    bridge = NativeSCCBridge.__new__(NativeSCCBridge)
    called = []
    monkeypatch.setattr(
        bridge, "_compute_native_checked", lambda *args, **kwargs: called.append(True),
    )
    with pytest.raises(ValueError, match="request_forces must be a boolean"):
        bridge.baseline_singlepoint(None, request_forces=request_forces)
    assert not called


class FakeSCC:
    """Differentiable model evaluation with no claim of native SCC physics."""

    def __init__(self, bundle, *, padding=0, fail_at=None, wrong_kind=False):
        self.bundle = bundle
        self.model = bundle.model
        self.padding = padding
        self.fail_at = fail_at
        self.wrong_kind = wrong_kind
        self.calls = 0
        self.force_requests = 0
        self.baseline_structures = []
        self.evaluated_structures = []
        self.closed = False

    def baseline_energy(self, structure):
        self.baseline_structures.append(structure)
        return -0.1 * float(structure.atomic_numbers.sum())

    def self_consistent_torch(self, structure, *, request_forces=False, **kwargs):
        assert torch.is_grad_enabled(), "validation must preserve potential autograd"
        self.calls += 1
        self.force_requests += int(request_forces)
        if self.calls == self.fail_at:
            raise SCCValidationError("intentional fake SCC failure", iterations=1)
        self.evaluated_structures.append(structure)
        numbers = torch.tensor(structure.atomic_numbers.copy()).unsqueeze(0)
        positions = torch.tensor(structure.positions.copy()).unsqueeze(0)
        geometry = self.bundle.geometry_features(numbers, positions)
        electronic = (
            numbers[..., None].double()
            / torch.arange(1, self.model.electronic_dim + 1, dtype=torch.float64)
        )
        mask = torch.ones_like(numbers, dtype=torch.bool)
        if self.padding:
            geometry = torch.nn.functional.pad(geometry, (0, 0, 0, self.padding))
            electronic = torch.nn.functional.pad(electronic, (0, 0, 0, self.padding))
            numbers = torch.nn.functional.pad(numbers, (0, self.padding))
            mask = torch.nn.functional.pad(mask, (0, self.padding), value=False)
        correction = self.model.forward_from_features(
            geometry, electronic, numbers,
            ChargeSpinCondition(structure.charge, structure.multiplicity),
            atom_mask=mask, descriptor_id=self.bundle.config.descriptor_id,
        ).squeeze(0)
        energy = correction - 0.1 * float(structure.atomic_numbers.sum())
        return DifferentiableSCCResult(energy=energy, metadata={
            "scc_validation": "strict", "scc_valid": True,
            "scc_converged": True, "scc_status": 0, "scc_iterations": 3,
            "energy_kind": "helmholtz_free_energy" if self.wrong_kind else (
                "internal_energy"
            ),
            "energy_unit": "hartree", "native_electronic_temperature": 0.0,
            "scc_backend": "cpu", "native_precision": "float64",
            "nn_device": str(next(self.model.parameters()).device),
        })

    def self_consistent_torch_batch(self, structures, **kwargs):
        results = [self.self_consistent_torch(item, **kwargs) for item in structures]
        return DifferentiableSCCBatchResult(
            energies=torch.stack([result.energy for result in results]),
            metadata=[result.metadata for result in results],
        )

    def close(self):
        self.closed = True


def _setup(tmp_path, *, validation_shift=0.0, rank_deficient=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frames = []
    specifications = [
        ("a", [1, 1], -0.35),
        ("b", [8, 1, 1], -1.4),
        ("v", [8, 1, 1], -1.35 + validation_shift),
        ("t", [1, 1], -0.3),
    ]
    if rank_deficient:
        specifications = [
            ("a", [8, 1, 1], -1.4), ("b", [8, 1, 1], -1.3),
            ("v", [8, 1, 1], -1.3 + validation_shift),
            ("t", [8, 1, 1], -1.4),
        ]
    for name, numbers, energy in specifications:
        positions = np.zeros((len(numbers), 3))
        positions[:, 0] = np.arange(len(numbers)) * 1.7
        frames.append(ReferenceFrame.from_arrays(
            name, f"group-{name}", numbers, positions,
            charge=0, multiplicity=1, method="fake-reference",
            source="portable fixture", source_version="1", position_unit="bohr",
            electronic_temperature=0.0, energy=energy,
        ))
    splits = {"train": ["a", "b"], "validation": ["v"], "test": ["t"]}
    manifest = save_reference_dataset(frames, tmp_path / "dataset", metadata={
        "splits": splits,
    })
    config = json.loads(EXAMPLE.read_text())
    config["manifest"] = str(manifest)
    config["inference"]["supported_atomic_numbers"] = [1, 8]
    config["optimization"].update({"epochs": 3, "batch_size": 2, "seed": 17})
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    return config_path


def _run(config_path, output, **fake_options):
    instances = []

    def factory(bundle, _library):
        bridge = FakeSCC(bundle, **fake_options)
        instances.append(bridge)
        return bridge

    result = train_cli.run_training(
        config_path, library_path="fake", output=output,
        bridge_factory=factory, library_identity=IDENTITY,
    )
    return result, instances[0]


def test_fake_cli_multiple_epochs_and_reload(tmp_path, monkeypatch):
    config = _setup(tmp_path / "input")
    original = train_cli.run_training
    instances = []

    def run(config_path, *, library_path, output):
        def factory(bundle, _path):
            instance = FakeSCC(bundle)
            instances.append(instance)
            return instance
        return original(
            config_path, library_path=library_path, output=output,
            bridge_factory=factory, library_identity=IDENTITY,
        )

    monkeypatch.setattr(train_cli, "run_training", run)
    output = tmp_path / "run"
    assert train_cli.main([
        str(config), "--library", "fake", "--output", str(output),
    ]) == 0
    history = json.loads((output / "metrics.json").read_text())
    assert history["status"] == "PASS"
    assert history["identity"]["execution"]["route"] == "cpu_reference"
    assert history["identity"]["execution"]["actual_nn_device"] == "cpu"
    evidence = history["training_device_evidence"]
    assert evidence["parameter_devices"] == evidence["gradient_devices"] == ["cpu"]
    assert evidence["checked_optimizer_steps"] == 3
    assert evidence["active_gradient_parameters"] > 0
    assert len(history["epochs"]) == 3
    assert history["parameter_changes_l2"]["electronic_encoder"] > 0
    assert history["parameter_changes_l2"]["fitting"] > 0
    for epoch in history["epochs"]:
        assert epoch["training_coverage"] == 1.0
        assert epoch["validation"]["coverage"] == 1.0
        assert epoch["validation"]["records"][0]["scc_iterations"] == 3
        assert epoch["wall_seconds"] > 0
    assert instances[0].closed
    assert instances[0].force_requests == 0
    assert len(instances[0].baseline_structures) == 2
    for name in ("best", "last"):
        bundle = load_radial_inference_bundle(output / name)
        assert bundle.config.descriptor_id == "pdm-smooth-trace-v2"
        assert next(bundle.model.parameters()).dtype == torch.float64
    calibration = json.loads((output / "initial_calibration.json").read_text())
    assert calibration["fitted"] is True
    assert calibration["training_frame_ids"] == ["a", "b"]
    assert calibration["training_group_ids"] == ["group-a", "group-b"]
    assert calibration["rank"] == 2
    assert len(calibration["dataset_sha256"]) == 64
    assert history["test_partition_used_for_training_or_selection"] is False


def test_saved_resolved_configuration_replays_without_original_config(tmp_path):
    config = _setup(tmp_path / "input")
    first, _ = _run(config, tmp_path / "original")
    resolved = tmp_path / "original" / "resolved_config.json"
    assert isinstance(json.loads(resolved.read_text())["splits"], dict)
    config.unlink()
    replay, _ = _run(resolved, tmp_path / "replay")
    assert replay["first_update_model_sha256"] == first["first_update_model_sha256"]
    assert replay["bundle_sha256"] == first["bundle_sha256"]
    payload = json.loads(resolved.read_text())
    payload["splits"]["test"].append(payload["splits"]["train"][0])
    resolved.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate split"):
        _run(resolved, tmp_path / "invalid-replay")


def test_validation_labels_do_not_change_offsets_or_first_update(tmp_path):
    first = _setup(tmp_path / "input1")
    second = _setup(tmp_path / "input2", validation_shift=1000.0)
    a, _ = _run(first, tmp_path / "run1")
    b, _ = _run(second, tmp_path / "run2")
    assert a["first_update_model_sha256"] == b["first_update_model_sha256"]
    ca = json.loads((tmp_path / "run1" / "initial_calibration.json").read_text())
    cb = json.loads((tmp_path / "run2" / "initial_calibration.json").read_text())
    assert ca["offsets_hartree"] == cb["offsets_hartree"]
    assert ca["dataset_sha256"] != cb["dataset_sha256"]


def test_padding_cannot_change_ragged_energy_loss_or_update(tmp_path):
    config = _setup(tmp_path / "input")
    a, _ = _run(config, tmp_path / "compact")
    b, _ = _run(config, tmp_path / "padded", padding=20)
    a_loss = a["epochs"][0]["training_energy_mse_hartree2"]
    b_loss = b["epochs"][0]["training_energy_mse_hartree2"]
    assert b_loss == pytest.approx(a_loss, abs=1e-15)
    first = load_radial_inference_bundle(tmp_path / "compact" / "last")
    second = load_radial_inference_bundle(tmp_path / "padded" / "last")
    for key, tensor in first.model.state_dict().items():
        torch.testing.assert_close(second.model.state_dict()[key], tensor)


def test_scc_failure_after_completed_epoch_never_emits_success_bundle(tmp_path):
    config = _setup(tmp_path / "input")
    output = tmp_path / "failed"
    with pytest.raises(SCCValidationError, match="intentional"):
        _run(config, output, fail_at=4)
    history = json.loads((output / "metrics.json").read_text())
    assert history["status"] == "FAIL"
    assert len(history["epochs"]) == 1
    assert not (output / "best").exists()
    assert not (output / "last").exists()
    failure = json.loads((output / "failure.json").read_text())
    assert failure["stage"] == "epoch 2 training"
    assert failure["scc_iterations"] == 1


def test_actual_energy_kind_checked_before_optimizer_update(tmp_path):
    config = _setup(tmp_path / "input")
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="energy/temperature"):
        _run(config, output, wrong_kind=True)
    history = json.loads((output / "metrics.json").read_text())
    assert "first_update_model_sha256" not in history
    assert history["status"] == "FAIL"


def test_missing_offset_table_and_invalid_splits_fail_closed(tmp_path):
    config = _setup(tmp_path / "input")
    payload = json.loads(config.read_text())
    payload["head"]["fit_element_constants"] = False
    config.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="requires fit_element_constants"):
        _run(config, tmp_path / "run")
    payload["head"]["fit_element_constants"] = True
    payload["splits"] = str(tmp_path / "splits.json")
    (tmp_path / "splits.json").write_text(json.dumps({
        "train": ["a", "b"], "validation": ["v"], "test": ["a", "t"],
    }))
    config.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate split"):
        _run(config, tmp_path / "run")


def test_rank_deficient_offsets_require_an_explicit_policy(tmp_path):
    config = _setup(tmp_path / "input", rank_deficient=True)
    with pytest.raises(ValueError, match="rank-deficient calibration"):
        _run(config, tmp_path / "rejected")
    payload = json.loads(config.read_text())
    payload["calibration"]["rank_deficient_policy"] = "minimum_norm"
    config.write_text(json.dumps(payload))
    _run(config, tmp_path / "allowed")
    calibration = json.loads(
        (tmp_path / "allowed/initial_calibration.json").read_text()
    )
    assert calibration["rank"] == 1
    assert calibration["identifiable"] is False


def test_calibration_disabled_is_explicit_and_does_not_run_baselines(tmp_path):
    config = _setup(tmp_path / "input")
    payload = json.loads(config.read_text())
    payload["calibration"]["enabled"] = False
    payload["head"]["fit_element_constants"] = False
    config.write_text(json.dumps(payload))
    _, bridge = _run(config, tmp_path / "run")
    assert not bridge.baseline_structures
    calibration = json.loads((tmp_path / "run/initial_calibration.json").read_text())
    assert calibration["fitted"] is False
    assert calibration["offsets_hartree"] == {}


def test_missing_cuda_fails_before_native_or_output(tmp_path, monkeypatch):
    config_path = _setup(tmp_path / "input")
    payload = json.loads(config_path.read_text())
    payload.pop("execution")  # No device configuration means GPU required.
    config_path.write_text(json.dumps(payload))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def forbidden(*args, **kwargs):
        pytest.fail("unavailable GPU must fail before native library discovery")

    monkeypatch.setattr(train_cli, "inspect_native_library", forbidden)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        train_cli.run_training(
            config_path, library_path="unused", output=tmp_path / "run"
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("execution", [
    None,
    {"nn_device": "mps", "scc_backend": "cpu"},
    {"nn_device": "cpu:0", "scc_backend": "cpu"},
    {"nn_device": "cpu", "scc_backend": "cuda"},
    {"nn_device": "cpu", "scc_backend": "cpu", "fallback": "cpu"},
    {"nn_device": 0, "scc_backend": "cpu"},
])
def test_unsupported_execution_cannot_reach_native(tmp_path, execution):
    config_path = _setup(tmp_path / "input")
    payload = json.loads(config_path.read_text())
    payload["execution"] = execution
    config_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="execution"):
        train_cli.run_training(
            config_path, library_path="unused", output=tmp_path / "run"
        )
    assert not (tmp_path / "run").exists()


def test_unavailable_cuda_index_fails_before_native(tmp_path, monkeypatch):
    config_path = _setup(tmp_path / "input")
    payload = json.loads(config_path.read_text())
    payload["execution"] = {"nn_device": "cuda:3", "scc_backend": "cpu"}
    config_path.write_text(json.dumps(payload))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="device index is unavailable"):
        train_cli.run_training(
            config_path, library_path="unused", output=tmp_path / "run"
        )


@pytest.mark.parametrize("energy_weight", [0.0, 1.0])
def test_gpu_force_objectives_require_cuda_before_native(
    tmp_path, energy_weight, monkeypatch,
):
    config_path = _setup(tmp_path / "input")
    payload = json.loads(config_path.read_text())
    payload["format"] = "deepxtb.scc_training"
    payload["execution"] = {"nn_device": "cuda", "scc_backend": "cpu"}
    payload["objective"] = {
        "energy_weight": energy_weight, "force_weight": 0.1,
        "force_mode": "native",
        "force_parameter_gradient_mode": "finite_difference_total_scc",
        "finite_difference_step": 1e-4,
    }
    config_path.write_text(json.dumps(payload))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        train_cli.run_training(
            config_path, library_path="unused", output=tmp_path / "run"
        )
    assert not (tmp_path / "run").exists()


def test_replay_resolves_execution_instead_of_trusting_saved_observation(tmp_path):
    config_path = _setup(tmp_path / "input")
    payload = json.loads(config_path.read_text())
    payload["execution"].update({
        "actual_nn_device": "cuda:99", "actual_scc_backend": "cuda",
    })
    config_path.write_text(json.dumps(payload))
    result, _ = _run(config_path, tmp_path / "run")
    execution = result["identity"]["execution"]
    assert execution["nn_device"] == execution["actual_nn_device"] == "cpu"
    assert execution["actual_scc_backend"] == "cpu"


@pytest.mark.parametrize("key,value", [
    ("supported_atomic_numbers", [1, 8, 16]),
    ("supported_states", [[0, 1], [1, 2]]),
])
def test_gpu_domain_rejects_undeclared_chemistry(tmp_path, monkeypatch, key, value):
    config_path = _setup(tmp_path / "input")
    payload = json.loads(config_path.read_text())
    payload["execution"] = {"nn_device": "cuda", "scc_backend": "cpu"}
    payload["inference"][key] = value
    config_path.write_text(json.dumps(payload))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="HCNO neutral-singlet"):
        _run(config_path, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_shared_scc_checker_preserves_historical_offline_contract(tmp_path):
    config_path = _setup(tmp_path / "input")
    manifest = json.loads(config_path.read_text())["manifest"]
    frame = next(iter(train_cli.load_reference_dataset(manifest)))
    metadata = {
        "scc_validation": "strict", "scc_valid": True,
        "scc_converged": True, "scc_status": 0, "scc_iterations": 3,
        "energy_kind": "internal_energy", "energy_unit": "hartree",
        "native_electronic_temperature": 0.0,
    }
    # Old offline CPU records remain evaluable; they cannot establish the new
    # optimizer's explicit NN/SCC execution contract.
    train_cli._check_result(metadata, frame)
    with pytest.raises(ValueError, match="actual NN/SCC execution"):
        train_cli._check_result(metadata, frame, nn_device=torch.device("cpu"))
    metadata["scc_converged"] = False
    with pytest.raises(SCCValidationError, match="scc_converged=False"):
        train_cli._check_result(metadata, frame)


@pytest.mark.parametrize("key,value", [
    ("nn_device", "cuda:0"),
    ("scc_backend", "cuda"),
    ("native_precision", "float32"),
])
def test_trainer_scc_checker_requires_matching_observed_execution(tmp_path, key, value):
    config_path = _setup(tmp_path / "input")
    manifest = json.loads(config_path.read_text())["manifest"]
    frame = next(iter(train_cli.load_reference_dataset(manifest)))
    metadata = {
        "scc_validation": "strict", "scc_valid": True,
        "scc_converged": True, "scc_status": 0, "scc_iterations": 3,
        "energy_kind": "internal_energy", "energy_unit": "hartree",
        "native_electronic_temperature": 0.0,
        "nn_device": "cpu", "scc_backend": "cpu", "native_precision": "float64",
    }
    metadata[key] = value
    with pytest.raises(ValueError, match="actual NN/SCC execution"):
        train_cli._check_result(metadata, frame, nn_device=torch.device("cpu"))
