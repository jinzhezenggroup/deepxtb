"""Real CUDA NN / CPU SCC command updates and fail-closed force gates.

These deterministic synthetic labels exercise the command contract. Independent
scientific derivative evidence is in test_gpu_force_contract; frozen real-data
training/evaluation is a separate acceptance run.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    ReferenceFrame,
    SCCValidationError,
    load_radial_inference_bundle,
    save_reference_dataset,
    train_cli,
)

pytestmark = pytest.mark.native_cpu_cuda
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "spice_force_gpu.json"


def _config(
    tmp_path, *, energy_weight=1., force_weight=0.1, mode="native", missing=None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame_id, numbers, positions in (
        ("co", [6, 8], [[0., 0., 0.], [2.13, 0., 0.]]),
        ("water", [8, 1, 1], [[0., 0., 0.], [1.81, 0., 0.], [-0.45, 1.75, 0.]]),
        ("validation", [8, 1, 1], [[0., 0., 0.], [1.83, 0., 0.], [-0.45, 1.73, 0.]]),
        ("test", [6, 8], [[0., 0., 0.], [2.14, 0., 0.]]),
    ):
        forces = (
            np.arange(1, len(numbers) + 1)[:, None] * np.array([0.03, -0.02, 0.01])
            if frame_id != missing else None
        )
        frames.append(ReferenceFrame.from_arrays(
            frame_id, f"group-{frame_id}", numbers, positions,
            charge=0, multiplicity=1, method="synthetic command-gate labels",
            source="native GPU CLI fixture", source_version="1", position_unit="bohr",
            electronic_temperature=0., energy=-1., forces=forces,
            force_unit="hartree/bohr" if forces is not None else None,
            force_convention="force" if forces is not None else None,
        ))
    manifest = save_reference_dataset(frames, tmp_path / "data", metadata={
        "splits": {
            "train": ["co", "water"], "validation": ["validation"], "test": ["test"],
        },
    })
    config = json.loads(EXAMPLE.read_text())
    config["manifest"] = str(manifest)
    config["calibration"]["enabled"] = False
    config["optimization"].update({"epochs": 1, "batch_size": 2, "shuffle": False})
    config["objective"].update({
        "energy_weight": energy_weight, "force_weight": force_weight,
        "force_mode": mode,
    })
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def _factory(config_path, instances, *, inject=None, execution_seen=None):
    objective = json.loads(config_path.read_text())["objective"]

    def make(bundle, library):
        bridge = bundle.make_bridge(
            library_path=library, force_mode=objective["force_mode"],
            force_parameter_gradient_mode=objective["force_parameter_gradient_mode"],
            finite_difference_step=objective["finite_difference_step"],
        )
        instances.append(bridge)
        bridge.test_initial_state = copy.deepcopy(bundle.model.state_dict())
        bridge.test_native_calls = []
        if execution_seen is not None:
            for name in ("electronic_encoder", "geometry_encoder", "fitting"):
                branch = getattr(bundle.model, name)
                branch.register_forward_hook(
                    lambda _module, _inputs, output, label=name:
                    execution_seen["forward"].add((label, str(output.device)))
                )
                for parameter in branch.parameters():
                    parameter.register_hook(
                        lambda gradient, label=name:
                        execution_seen["backward"].add((label, str(gradient.device)))
                    )
        compute = bridge._compute_native_checked

        def checked(context, structure, **kwargs):
            bridge.test_native_calls.append((context, kwargs))
            if inject == "stencil" and context.startswith("force stencil"):
                limit = bridge.max_scc_iterations
                bridge.max_scc_iterations = 1
                try:
                    return compute(context, structure, **kwargs)
                finally:
                    bridge.max_scc_iterations = limit
            return compute(context, structure, **kwargs)

        bridge._compute_native_checked = checked
        if inject == "unconverged":
            bridge.max_scc_iterations = 1
        if inject == "nonfinite_gradient":
            bundle.model.fitting.layers[-1].weight.register_hook(
                lambda gradient: torch.full_like(gradient, float("nan")),
            )
        if inject == "nonfinite_loss":
            original = bridge.self_consistent_torch_batch

            def invalid_loss(*args, **kwargs):
                result = original(*args, **kwargs)
                return replace(result, forces=result.forces * float("inf"))

            bridge.self_consistent_torch_batch = invalid_loss
        return bridge

    return make


@pytest.mark.parametrize("mode", ["native", "finite_difference"])
@pytest.mark.parametrize("energy_weight", [0., 1.])
def test_gpu_force_command_updates_and_reports_actual_work(
    tmp_path, native_cpu_library, native_cuda_runtime, mode, energy_weight,
):
    del native_cuda_runtime
    config = _config(tmp_path / "input", mode=mode, energy_weight=energy_weight)
    instances = []
    execution_seen = {"forward": set(), "backward": set()}
    with pytest.warns(UserWarning, match="6 \\* natom"):
        history = train_cli.run_training(
            config, library_path=native_cpu_library, output=tmp_path / "run",
            bridge_factory=_factory(config, instances, execution_seen=execution_seen),
        )
    bridge = instances[0]
    assert history["status"] == "PASS"
    evidence = history["training_device_evidence"]
    device = history["identity"]["execution"]["actual_nn_device"]
    assert evidence["parameter_devices"] == evidence["gradient_devices"] == [device]
    assert execution_seen["forward"] == execution_seen["backward"] == {
        (name, device) for name in ("electronic_encoder", "geometry_encoder", "fitting")
    }
    assert evidence["checked_optimizer_steps"] == 1
    assert all(value > 0 for value in history["parameter_changes_l2"].values())
    assert all(
        p.device.type == "cuda" and p.grad is not None
        and p.grad.device.type == "cuda" and torch.isfinite(p.grad).all()
        for p in bridge.model.parameters()
    )
    assert history["actual_native_solves"] == len(bridge.test_native_calls) == 54
    assert history["scc_cost_contract"]["planned_native_solves"] == 54
    assert history["scc_cost_contract"]["no_force_stencils"] is False
    assert history["test_partition_used_for_training_or_selection"] is False
    epoch = history["epochs"][0]
    assert epoch["training_force_components"] == 15
    validation = epoch["validation"]
    assert validation["force_components"] == 9
    assert validation["coverage"] == 1.
    assert np.isfinite(validation["force_rmse_hartree_per_bohr"])
    assert validation["weighted_objective"] == pytest.approx(
        energy_weight * validation["energy_rmse_hartree"] ** 2
        + 0.1 * validation["force_rmse_hartree_per_bohr"] ** 2
    )
    for row in epoch["training_scc"] + validation["records"]:
        assert row["force_forward_mode"] == mode
        assert row["force_parameter_gradient_mode"] == "finite_difference_total_scc"
        assert row["force_finite_difference_step"] == 1e-4
        assert row["corrected_scc_solves"] == 1 + row["force_displaced_scc_solves"]
        assert row["baseline_scc_solves"] == 1
        assert row["total_scc_solves"] == 2 + row["force_displaced_scc_solves"]
        assert row["nn_device"].startswith("cuda:") and row["scc_backend"] == "cpu"
    for name in ("best", "last"):
        artifact = load_radial_inference_bundle(tmp_path / "run" / name)
        assert next(artifact.model.parameters()).device.type == "cpu"
    if energy_weight == 0.:
        torch.testing.assert_close(
            bridge.model.element_constants.detach().cpu(),
            bridge.test_initial_state["element_constants"], atol=0, rtol=0,
        )


def test_gpu_zero_force_weight_avoids_native_force_and_displacement_work(
    tmp_path, native_cpu_library, native_cuda_runtime,
):
    del native_cuda_runtime
    config = _config(tmp_path / "input", force_weight=0., missing="validation")
    instances = []
    history = train_cli.run_training(
        config, library_path=native_cpu_library, output=tmp_path / "run",
        bridge_factory=_factory(config, instances),
    )
    assert history["status"] == "PASS"
    assert history["actual_native_solves"] == len(instances[0].test_native_calls) == 6
    assert all(
        not kwargs["request_forces"] and not context.startswith("force stencil")
        for context, kwargs in instances[0].test_native_calls
    )
    assert history["scc_cost_contract"]["no_force_stencils"] is True
    for row in history["epochs"][0]["training_scc"]:
        assert row["force_displaced_scc_solves"] == 0
    assert history["epochs"][0]["validation"]["force_rmse_hartree_per_bohr"] is None


@pytest.mark.parametrize("missing", ["co", "validation"])
def test_gpu_missing_force_labels_fail_before_native_or_output(
    tmp_path, native_cpu_library, native_cuda_runtime, missing,
):
    del native_cuda_runtime
    config = _config(tmp_path / "input", missing=missing)
    instances = []
    with pytest.raises(ValueError, match="requires force labels"):
        train_cli.run_training(
            config, library_path=native_cpu_library, output=tmp_path / "run",
            bridge_factory=_factory(config, instances),
        )
    assert not instances
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("mode", ["native", "finite_difference"])
@pytest.mark.parametrize("failure,exception,match", [
    ("stencil", SCCValidationError, r"force stencil atom=0 axis=0 sign=\+"),
    ("unconverged", SCCValidationError, "corrected SCC solve"),
    ("nonfinite_gradient", FloatingPointError, "non-finite gradient"),
    ("nonfinite_loss", FloatingPointError, "non-finite loss"),
])
def test_gpu_force_command_failure_prevents_every_update_and_success_bundle(
    tmp_path, native_cpu_library, native_cuda_runtime,
    monkeypatch, mode, failure, exception, match,
):
    del native_cuda_runtime
    config = _config(tmp_path / "input", energy_weight=0., mode=mode)
    instances, optimizers, step_calls = [], [], []
    adam = torch.optim.Adam

    def observed_adam(*args, **kwargs):
        optimizer = adam(*args, **kwargs)
        optimizer.register_step_pre_hook(lambda *_: step_calls.append(True))
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(train_cli.torch.optim, "Adam", observed_adam)
    with pytest.warns(UserWarning, match="6 \\* natom"):
        with pytest.raises(exception, match=match):
            train_cli.run_training(
                config, library_path=native_cpu_library, output=tmp_path / "run",
                bridge_factory=_factory(config, instances, inject=failure),
            )
    assert not step_calls
    assert not optimizers[0].state
    bridge = instances[0]
    for name, value in bridge.model.state_dict().items():
        torch.testing.assert_close(
            value.cpu(), bridge.test_initial_state[name], atol=0, rtol=0,
        )
    history = json.loads((tmp_path / "run/metrics.json").read_text())
    assert history["status"] == "FAIL"
    assert history["training_device_evidence"]["checked_optimizer_steps"] == 0
    assert "first_update_model_sha256" not in history
    assert (tmp_path / "run/failure.json").is_file()
    assert not (tmp_path / "run/best").exists()
    assert not (tmp_path / "run/last").exists()
