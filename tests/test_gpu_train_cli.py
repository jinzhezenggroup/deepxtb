"""Real GPU energy command acceptance; derivative certification is separate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from deepxtb import load_radial_inference_bundle, train_cli
from tools import import_spice_des_monomers as importer


@pytest.mark.native_cpu_cuda
def test_gpu_energy_command_frozen_data_and_actual_nn_execution(
    tmp_path, monkeypatch, native_cpu_library, native_cuda_runtime, record_property
):
    del native_cuda_runtime
    data = tmp_path / "data"
    monkeypatch.setattr("sys.argv", [
        "import_spice_des_monomers", "--first-per-group", "--output", str(data),
    ])
    assert importer.main() == 0
    config = json.loads((
        Path(__file__).resolve().parents[1] / "examples" / "spice_energy_gpu.json"
    ).read_text())
    config["manifest"] = str(data / "manifest.json")
    config["optimization"].update({"epochs": 1, "batch_size": 4})
    config_path = tmp_path / "gpu-training.json"
    config_path.write_text(json.dumps(config))
    evidence = {"linear_forward": 0, "linear_backward": 0}

    def forward(module, inputs, output):
        if isinstance(module, torch.nn.Linear):
            assert output.device.type == "cuda"
            assert all(
                parameter.device.type == "cuda" for parameter in module.parameters()
            )
            evidence["linear_forward"] += 1

    def backward(module, grad_input, grad_output):
        if isinstance(module, torch.nn.Linear):
            assert all(
                value.device.type == "cuda"
                for value in grad_output if value is not None
            )
            evidence["linear_backward"] += 1

    forward_handle = torch.nn.modules.module.register_module_forward_hook(forward)
    backward_handle = torch.nn.modules.module.register_module_full_backward_hook(
        backward
    )
    output = tmp_path / "run"
    try:
        history = train_cli.run_training(
            config_path, library_path=native_cpu_library, output=output
        )
    finally:
        forward_handle.remove()
        backward_handle.remove()
    assert history["status"] == "PASS"
    assert evidence["linear_forward"] > 0
    assert evidence["linear_backward"] > 0
    execution = history["identity"]["execution"]
    assert execution["route"] == "gpu_nn_cpu_scc"
    assert execution["nn_device"] == "cuda"
    assert execution["actual_nn_device"].startswith("cuda:")
    assert execution["actual_scc_backend"] == "cpu"
    assert execution["precision"] == "float64"
    assert execution["gpu"]["name"]
    update = history["training_device_evidence"]
    assert update["parameter_devices"] == update["gradient_devices"] == [
        execution["actual_nn_device"]
    ]
    assert update["checked_optimizer_steps"] == 1
    assert update["active_gradient_parameters"] > 0
    assert all(value > 0 for value in history["parameter_changes_l2"].values())
    assert history["test_partition_used_for_training_or_selection"] is False
    assert history["scc_cost_contract"]["no_force_stencils"] is True
    assert history["actual_native_solves"] == 16  # 4 calibration + 2 * (4 + 2).
    epoch = history["epochs"][0]
    assert epoch["training_coverage"] == epoch["validation"]["coverage"] == 1.0
    assert sum(len(batch["frame_ids"]) for batch in epoch["training_batches"]) == 4
    for row in epoch["training_scc"] + epoch["validation"]["records"]:
        assert row["scc_status"] == 0
        assert row["force_displaced_scc_solves"] == 0
    calibration = json.loads((output / "initial_calibration.json").read_text())
    splits = json.loads((output / "splits.json").read_text())
    assert calibration["fitted"] is True
    assert calibration["training_frame_ids"] == splits["train"]
    resolved = json.loads((output / "resolved_config.json").read_text())
    assert resolved["execution"]["actual_nn_device"] == execution["actual_nn_device"]
    # CPU artifact export is deliberate; GPU reconstruction belongs to Slice C.
    for name in ("best", "last"):
        artifact = load_radial_inference_bundle(output / name)
        assert next(artifact.model.parameters()).device.type == "cpu"
        assert artifact.config.native_backend == "cpu"
    record_property("gpu_nn_execution", json.dumps({**evidence, **update}))
    record_property("training_metrics", json.dumps({
        "actual_native_solves": history["actual_native_solves"],
        "parameter_changes_l2": history["parameter_changes_l2"],
        "validation_energy_rmse_hartree": epoch["validation"]["energy_rmse_hartree"],
        "execution": execution,
    }))
