"""Force CLI plumbing contracts; fake SCC is not native derivative evidence."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_train_cli import IDENTITY, FakeSCC, _setup

from deepxtb import (
    DifferentiableSCCBatchResult,
    DifferentiableSCCResult,
    StructureInput,
    load_radial_inference_bundle,
    load_reference_dataset,
    save_reference_dataset,
    train_cli,
)


class FakeForceSCC(FakeSCC):
    def __init__(self, bundle, objective, **kwargs):
        # Native ragged SCC evaluates each real structure before padding only
        # the returned forces. Padding the MLP inputs changes its GEMM shape
        # and tests unrelated floating-point cancellation in the FD stencil.
        self.force_padding = kwargs.pop("padding", 0)
        super().__init__(bundle, padding=0, **kwargs)
        self.objective = objective

    def self_consistent_torch(self, structure, *, request_forces=False, **kwargs):
        central = super().self_consistent_torch(structure, **kwargs)
        displaced = 0
        forces = None
        if request_forces:
            self.force_requests += 1
            components = []
            step = self.objective["finite_difference_step"]
            for atom in range(len(structure.atomic_numbers)):
                for axis in range(3):
                    values = []
                    for sign in (1, -1):
                        positions = structure.positions.copy()
                        positions[atom, axis] += sign * step
                        item = StructureInput(
                            structure.atomic_numbers, positions,
                            charge=structure.charge,
                            multiplicity=structure.multiplicity,
                        )
                        values.append(super().self_consistent_torch(item).energy)
                        displaced += 1
                    components.append(-(values[0] - values[1]) / (2 * step))
            forces = torch.stack(components).reshape(-1, 3)
        return DifferentiableSCCResult(
            energy=central.energy, forces=forces, metadata={
                **central.metadata,
                "strict_nn_forces": request_forces,
                "force_forward_mode": (
                    self.objective["force_mode"] if request_forces else "none"
                ),
                "force_parameter_gradient_mode": (
                    "finite_difference_total_scc" if request_forces else "none"
                ),
                "force_finite_difference_step": (
                    self.objective["finite_difference_step"] if request_forces else None
                ),
                "corrected_scc_solves": 1 + displaced,
                "baseline_scc_solves": 1,
                "force_displaced_scc_solves": displaced,
                "total_scc_solves": 2 + displaced,
            },
        )

    def self_consistent_torch_batch(
        self, structures, *, request_forces=False, **kwargs
    ):
        results = [self.self_consistent_torch(
            item, request_forces=request_forces, **kwargs
        ) for item in structures]
        forces = atom_mask = None
        if request_forces:
            max_atoms = (
                max(len(item.atomic_numbers) for item in structures)
                + self.force_padding
            )
            forces = torch.stack([
                torch.nn.functional.pad(
                    result.forces, (0, 0, 0, max_atoms - len(item.atomic_numbers)),
                    value=123.0,
                ) for item, result in zip(structures, results, strict=True)
            ])
            atom_mask = torch.stack([
                torch.arange(max_atoms) < len(item.atomic_numbers)
                for item in structures
            ])
        return DifferentiableSCCBatchResult(
            energies=torch.stack([item.energy for item in results]),
            forces=forces, atom_mask=atom_mask,
            metadata=[item.metadata for item in results],
        )


def _force_setup(tmp_path, *, energy_weight=1.0, force_weight=0.1, missing=None):
    config_path = _setup(tmp_path)
    payload = json.loads(config_path.read_text())
    dataset = load_reference_dataset(payload["manifest"])
    frames = [replace(
        frame, forces=(
            None if frame.frame_id == missing
            else np.full(frame.positions.shape, 0.001, dtype=np.float64)
        ),
        source_units={},
    ) for frame in dataset]
    manifest = save_reference_dataset(
        frames, tmp_path / "forces", metadata=dataset.metadata
    )
    payload.update({
        "format": "deepxtb.scc_training", "manifest": str(manifest),
        "objective": {
            "energy_weight": energy_weight, "force_weight": force_weight,
            "force_mode": "finite_difference",
            "force_parameter_gradient_mode": "finite_difference_total_scc",
            "finite_difference_step": 1e-4,
        },
    })
    payload["optimization"]["epochs"] = 2
    config_path.write_text(json.dumps(payload))
    return config_path


def _run_force(config_path, output, **options):
    instances = []
    objective = json.loads(config_path.read_text())["objective"]

    def factory(bundle, _library):
        instance = FakeForceSCC(bundle, objective, **options)
        instances.append(instance)
        return instance

    result = train_cli.run_training(
        config_path, library_path="fake", output=output,
        bridge_factory=factory, library_identity=IDENTITY,
    )
    return result, instances[0]


@pytest.mark.parametrize("energy_weight", [0.0, 1.0])
def test_force_only_and_mixed_train_reload_and_report(tmp_path, energy_weight):
    config = _force_setup(tmp_path / "input", energy_weight=energy_weight)
    with pytest.warns(UserWarning, match="6 \\* natom"):
        history, bridge = _run_force(config, tmp_path / "run")
    assert history["status"] == "PASS"
    assert bridge.force_requests == 6
    assert history["parameter_changes_l2"]["electronic_encoder"] > 0
    assert history["parameter_changes_l2"]["fitting"] > 0
    assert history["actual_native_solves"] == 110
    assert history["actual_native_solves"] == history["scc_cost_contract"][
        "planned_native_solves"
    ]
    for epoch in history["epochs"]:
        validation = epoch["validation"]
        assert validation["force_components"] == 9
        assert validation["force_rmse_hartree_per_bohr"] > 0
        assert epoch["training_force_components"] == 15
        for row in epoch["training_scc"] + validation["records"]:
            assert row["force_parameter_gradient_mode"] == "finite_difference_total_scc"
            assert row["force_finite_difference_step"] == 1e-4
        if energy_weight == 0:
            assert validation["weighted_objective"] == pytest.approx(
                0.1 * validation["force_rmse_hartree_per_bohr"] ** 2
            )
    best = min(
        history["epochs"], key=lambda row: row["validation"]["weighted_objective"]
    )
    assert history["best_epoch"] == best["epoch"]
    bundle = load_radial_inference_bundle(tmp_path / "run/best")
    assert bundle.config.descriptor_id == "pdm-smooth-trace-v2"
    initial = json.loads((tmp_path / "run/initial_calibration.json").read_text())
    last = load_radial_inference_bundle(tmp_path / "run/last")
    changed = any(
        float(last.model.element_constants[int(z)].detach()) != value
        for z, value in initial["offsets_hartree"].items()
    )
    assert changed is (energy_weight > 0)


def test_force_padding_cannot_change_loss_or_update(tmp_path):
    config = _force_setup(tmp_path / "input", energy_weight=0.0)
    first, _ = _run_force(config, tmp_path / "compact")
    second, _ = _run_force(config, tmp_path / "padded", padding=8)
    assert second["first_update_model_sha256"] == first["first_update_model_sha256"]
    key = "training_force_mse_hartree2_per_bohr2"
    assert second["epochs"][0][key] == pytest.approx(first["epochs"][0][key], abs=1e-15)


def test_saved_force_configuration_replays_without_original_config(tmp_path):
    config = _force_setup(tmp_path / "input")
    first, _ = _run_force(config, tmp_path / "original")
    resolved = tmp_path / "original/resolved_config.json"
    config.unlink()
    replay, _ = _run_force(resolved, tmp_path / "replay")
    assert replay["first_update_model_sha256"] == first["first_update_model_sha256"]
    assert replay["bundle_sha256"] == first["bundle_sha256"]


@pytest.mark.parametrize("missing", ["a", "v"])
def test_force_labels_preflight_before_bridge_or_updates(tmp_path, missing):
    config = _force_setup(tmp_path / "input", missing=missing)
    called = []
    with pytest.raises(ValueError, match="requires force labels"):
        train_cli.run_training(
            config, library_path="fake", output=tmp_path / "run",
            bridge_factory=lambda *args: called.append(True), library_identity=IDENTITY,
        )
    assert not called
    assert not (tmp_path / "run").exists()


def test_zero_force_weight_never_requests_forces_or_stencils(tmp_path):
    config = _force_setup(tmp_path / "input", force_weight=0.0, missing="v")
    history, bridge = _run_force(config, tmp_path / "run")
    assert bridge.force_requests == 0
    assert bridge.calls == 6
    assert history["actual_native_solves"] == 14
    assert history["scc_cost_contract"]["no_force_stencils"] is True
    assert history["epochs"][0]["validation"]["force_rmse_hartree_per_bohr"] is None


def test_force_only_best_selection_uses_active_objective(tmp_path, monkeypatch):
    config = _force_setup(tmp_path / "input", energy_weight=0.0)
    original = train_cli._validation
    calls = []

    def validation(*args):
        result = original(*args)
        calls.append(True)
        # Opposing rankings ensure the inactive energy cannot select the model.
        result["energy_rmse_hartree"] = float(len(calls))
        result["weighted_objective"] = 1.0 / len(calls)
        return result

    monkeypatch.setattr(train_cli, "_validation", validation)
    history, _ = _run_force(config, tmp_path / "run")
    assert history["best_epoch"] == 2
    assert history["best_validation_rmse_hartree"] == 2


def test_wrong_force_derivative_metadata_rejects_before_update(tmp_path, monkeypatch):
    config = _force_setup(tmp_path / "input")
    original = FakeForceSCC.self_consistent_torch

    def bad_result(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        result.metadata["force_parameter_gradient_mode"] = "fixed_density"
        return result

    monkeypatch.setattr(FakeForceSCC, "self_consistent_torch", bad_result)
    with pytest.raises(ValueError, match="incompatible force derivative"):
        _run_force(config, tmp_path / "run")
    history = json.loads((tmp_path / "run/metrics.json").read_text())
    assert history["status"] == "FAIL"
    assert "first_update_model_sha256" not in history
    assert not (tmp_path / "run/best").exists()


@pytest.mark.parametrize("key,value", [
    ("energy_weight", -1), ("force_weight", True),
    ("force_parameter_gradient_mode", "fixed_density"),
    ("finite_difference_step", 0), ("force_mode", "unsupported"),
])
def test_invalid_force_contract_fails_before_bridge(tmp_path, key, value):
    config = _force_setup(tmp_path / "input")
    payload = json.loads(config.read_text())
    payload["objective"][key] = value
    config.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        _run_force(config, tmp_path / "run")
    assert not (tmp_path / "run").exists()
