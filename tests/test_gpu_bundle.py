"""Portable device rejection and real-GPU safe bundle reconstruction gates."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    RadialInferenceBundle,
    RadialInferenceConfig,
    StructureInput,
    load_radial_inference_bundle,
    save_radial_inference_bundle,
)
from deepxtb.native_config import inspect_native_library


def _config(*, library_hash=None):
    return RadialInferenceConfig(
        n_radial=2, cutoff=4.3,
        descriptor_id="pdm-smooth-trace-v2",
        projection_id="native-shell-active-ao-v2",
        projection_parameters={"shell_sizes": [4]},
        descriptor_parameters={
            "scale": 4.0, "charge_orders": [1, 3], "spin_orders": [1, 2],
        },
        coordinate_unit="bohr", energy_unit="hartree",
        supported_atomic_numbers=(1, 6, 7, 8), supported_states=((0, 1),),
        scc_settings={
            "method": "GFN2-xTB", "electronic_temperature": 0.0,
            "electronic_temperature_unit": "kelvin", "energy_kind": "internal_energy",
            "cpu_threads": 1, "max_scc_iterations": 500,
            "charge_tolerance": 1e-10, "energy_tolerance": 1e-12,
        },
        library_identity={
            "name": "xtbloom", "version": "fixture-or-pinned-cpu",
            **({"library_sha256": library_hash} if library_hash is not None else {}),
        },
    )


def _model(config):
    torch.manual_seed(116)
    model = DeepXTBDPA4Model(
        5, config.electronic_dim, hidden_dim=6,
        max_atomic_number=max(config.supported_atomic_numbers),
        output_scale=0.1, descriptor_config=config.descriptor_config,
    ).double()
    with torch.no_grad():
        model.element_constants[1] = 0.01
        model.element_constants[8] = -0.02
    return model


def _mock_available_cuda(monkeypatch):
    """Allow only pre-transfer rejection checks; never emulate GPU computation."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


def test_bundle_cuda_unavailable_never_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        load_radial_inference_bundle(tmp_path / "not-read", device="cuda")


@pytest.mark.parametrize("device", ["mps", "meta", "cuda:-1", "cuda:x", None, 0])
def test_bundle_rejects_malformed_or_unsupported_devices(tmp_path, device):
    with pytest.raises(ValueError, match="device must be"):
        load_radial_inference_bundle(tmp_path / "not-read", device=device)


def test_bundle_rejects_unavailable_cuda_index(tmp_path, monkeypatch):
    _mock_available_cuda(monkeypatch)
    with pytest.raises(ValueError, match="index 1 is unavailable"):
        load_radial_inference_bundle(tmp_path / "not-read", device="cuda:1")


@pytest.mark.parametrize("device", ["cpu:0", torch.device("cpu:0")])
def test_bundle_cpu_zero_index_is_an_explicit_alias(tmp_path, device):
    config = _config()
    save_radial_inference_bundle(_model(config), tmp_path, config=config)
    assert load_radial_inference_bundle(tmp_path, device=device).nn_device == (
        torch.device("cpu")
    )


@pytest.mark.parametrize("device", ["cpu:1", "cpu:2", torch.device("cpu:1")])
def test_bundle_rejects_unsupported_cpu_index_before_reading(tmp_path, device):
    with pytest.raises(ValueError, match="unsupported CPU NN device index"):
        load_radial_inference_bundle(tmp_path / "not-read", device=device)


@pytest.mark.parametrize("request_forces", [None, 0, 1, "false", [], {}])
def test_bundle_rejects_non_boolean_force_request_before_bridge_or_library(
    monkeypatch, request_forces,
):
    config = _config()
    bundle = RadialInferenceBundle(_model(config), config)
    calls = []

    def unexpected_call(*args, **kwargs):
        calls.append(True)
        raise AssertionError("invalid force request reached native setup")

    monkeypatch.setattr(RadialInferenceBundle, "make_bridge", unexpected_call)
    monkeypatch.setattr("deepxtb.bundle.inspect_native_library", unexpected_call)
    structure = StructureInput(
        [8, 1, 1], [[0., 0, 0], [1.81, 0, 0], [-.45, 1.75, 0]],
    )
    with pytest.raises(ValueError, match="request_forces must be a boolean"):
        bundle.self_consistent(
            structure, library_path="not-read", request_forces=request_forces,
        )
    assert not calls


def _unsupported(config, mutation):
    if mutation == "spectrum":
        return replace(
            config, descriptor_id="pdm-spectrum-v1", projection_id="native-shell-v1",
            descriptor_parameters={},
        )
    if mutation == "smooth_v1":
        return replace(
            config, descriptor_id="pdm-smooth-trace-v1",
            projection_id="native-shell-v1",
        )
    if mutation == "element":
        return replace(config, supported_atomic_numbers=(1, 8, 9))
    if mutation == "state":
        return replace(config, supported_states=((0, 1), (0, 2)))
    if mutation == "temperature":
        return replace(config, scc_settings={
            **config.scc_settings, "electronic_temperature": 300.0,
            "energy_kind": "helmholtz_free_energy",
        })
    return config


@pytest.mark.parametrize(("mutation", "message"), [
    ("fp32", "FP64"), ("fp32_override", "FP64"),
    ("spectrum", "smooth V2 / active-AO V2"),
    ("smooth_v1", "smooth V2 / active-AO V2"),
    ("element", "HCNO neutral-singlet"), ("state", "HCNO neutral-singlet"),
    ("temperature", "zero-temperature"),
])
def test_bundle_cuda_rejects_unsupported_contract_before_transfer(
    tmp_path, monkeypatch, mutation, message,
):
    _mock_available_cuda(monkeypatch)
    config = _unsupported(_config(), mutation)
    model = _model(config)
    if mutation == "fp32":
        model.float()
    save_radial_inference_bundle(model, tmp_path, config=config)
    kwargs = {"dtype": torch.float32} if mutation == "fp32_override" else {}
    with pytest.raises(ValueError, match=message):
        load_radial_inference_bundle(tmp_path, device="cuda", **kwargs)
    # The same portable artifact retains its CPU energy-loading contract.
    assert load_radial_inference_bundle(tmp_path).nn_device == torch.device("cpu")


@pytest.mark.parametrize(("mutation", "message"), [
    ("fp32", "FP64"), ("spectrum", "smooth V2 / active-AO V2"),
    ("smooth_v1", "smooth V2 / active-AO V2"),
    ("element", "HCNO neutral-singlet"), ("state", "HCNO neutral-singlet"),
    ("temperature", "zero-temperature"),
])
def test_bundle_force_preflight_rejects_unvalidated_cpu_contract(
    mutation, message,
):
    config = _unsupported(_config(), mutation)
    model = _model(config)
    if mutation == "fp32":
        model.float()
    bundle = RadialInferenceBundle(model, config)
    with pytest.raises(ValueError, match=message):
        bundle.validate_force_contract()


@pytest.mark.native_cpu_cuda
@pytest.mark.parametrize("force_mode", ["native", "finite_difference"])
def test_gpu_bundle_export_and_fresh_process_native_predictions(
    tmp_path, native_cpu_library, native_cuda_runtime, force_mode, record_property,
):
    assert native_cuda_runtime
    report = inspect_native_library(native_cpu_library)
    assert report.usable
    config = _config(library_hash=report.library_sha256)
    model = _model(config).cuda()
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    pointers = {name: value.data_ptr() for name, value in model.named_parameters()}
    save_radial_inference_bundle(model, tmp_path, config=config)
    for name, value in model.named_parameters():
        assert value.is_cuda and value.data_ptr() == pointers[name]
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)
    payload = json.loads((tmp_path / "metadata.json").read_text())
    assert payload["format"] == "deepxtb.radial_cpu_inference"
    assert payload["version"] == 2
    assert "device" not in payload["model"] and "nn_device" not in payload["config"]
    cpu = load_radial_inference_bundle(tmp_path)
    gpu = load_radial_inference_bundle(
        tmp_path, device=next(model.parameters()).device,
    )
    assert cpu.nn_device.type == "cpu"
    assert gpu.nn_device == next(model.parameters()).device
    assert gpu.config.as_dict() == config.as_dict()
    for name, value in gpu.model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)
    structure = StructureInput(
        [8, 1, 1], [[0., 0, 0], [1.81, 0, 0], [-.45, 1.75, 0]],
    )
    kwargs = dict(
        library_path=native_cpu_library, request_forces=True, force_mode=force_mode,
        finite_difference_step=1e-4,
    )
    direct = RadialInferenceBundle(model, config).self_consistent(structure, **kwargs)
    expected = gpu.self_consistent(structure, **kwargs)
    cpu_result = cpu.self_consistent(structure, **kwargs)
    assert expected.energy.is_cuda and expected.forces.is_cuda
    assert abs(expected.metadata["correction_energy"]) > 1e-6
    torch.testing.assert_close(expected.energy, direct.energy, atol=1e-9, rtol=0)
    torch.testing.assert_close(expected.forces, direct.forces, atol=1e-9, rtol=0)
    # Same FP64 weights, physical state, representation, library, and SCC settings.
    torch.testing.assert_close(
        expected.energy.cpu(), cpu_result.energy, atol=1e-9, rtol=0,
    )
    torch.testing.assert_close(
        expected.forces.cpu(), cpu_result.forces, atol=1e-9, rtol=0,
    )
    energy_only = gpu.self_consistent(structure, library_path=native_cpu_library)
    assert energy_only.forces is None
    assert energy_only.metadata["force_displaced_scc_solves"] == 0
    assert energy_only.metadata["total_scc_solves"] == 2
    torch.testing.assert_close(energy_only.energy, expected.energy, atol=1e-9, rtol=0)
    script = """
import json, sys, torch
from deepxtb import StructureInput, load_radial_inference_bundle
bundle = load_radial_inference_bundle(sys.argv[1], device=sys.argv[3])
evidence = {"cuda_linear_forward": 0}
def capture(module, inputs, output):
    if isinstance(module, torch.nn.Linear):
        assert output.is_cuda
        assert all(parameter.is_cuda for parameter in module.parameters())
        evidence["cuda_linear_forward"] += 1
handle = torch.nn.modules.module.register_module_forward_hook(capture)
try:
    result = bundle.self_consistent(
        StructureInput([8,1,1], [[0,0,0],[1.81,0,0],[-.45,1.75,0]]),
        library_path=sys.argv[2], request_forces=True, force_mode=sys.argv[4],
        finite_difference_step=1e-4,
    )
finally:
    handle.remove()
assert result.energy.is_cuda and result.forces.is_cuda
keys = ["nn_device", "scc_backend", "native_precision", "scc_converged",
        "scc_valid", "force_forward_mode", "force_parameter_gradient_mode",
        "force_finite_difference_step", "corrected_scc_solves", "baseline_scc_solves",
        "force_displaced_scc_solves", "total_scc_solves", "energy_kind",
        "electronic_temperature", "representation"]
print(json.dumps({"energy": result.energy.item(),
                  "forces": result.forces.detach().cpu().tolist(),
                  "actual_device": str(bundle.nn_device), "evidence": evidence,
                  "metadata": {key: result.metadata[key] for key in keys}}))
"""
    process = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(native_cpu_library),
         str(gpu.nn_device), force_mode],
        check=True, text=True, capture_output=True,
    )
    fresh = json.loads(process.stdout)
    assert fresh["actual_device"] == str(gpu.nn_device)
    assert fresh["evidence"]["cuda_linear_forward"] > 0
    assert fresh["energy"] == pytest.approx(expected.energy.item(), abs=1e-9, rel=0)
    torch.testing.assert_close(
        torch.tensor(fresh["forces"], dtype=torch.float64), expected.forces.cpu(),
        atol=1e-9, rtol=0,
    )
    metadata = fresh["metadata"]
    assert metadata["nn_device"] == str(gpu.nn_device)
    assert metadata["scc_backend"] == "cpu"
    assert metadata["native_precision"] == "float64"
    assert metadata["scc_converged"] and metadata["scc_valid"]
    assert metadata["force_forward_mode"] == force_mode
    assert metadata["force_parameter_gradient_mode"] == "finite_difference_total_scc"
    assert metadata["force_finite_difference_step"] == 1e-4
    assert metadata["corrected_scc_solves"] == 19
    assert metadata["baseline_scc_solves"] == 1
    assert metadata["force_displaced_scc_solves"] == 18
    assert metadata["total_scc_solves"] == 20
    assert metadata["representation"] == config.descriptor_config.to_dict()
    assert metadata["energy_kind"] == "internal_energy"
    assert metadata["electronic_temperature"] == 0
    record_property("gpu_bundle_reconstruction", json.dumps({
        "same_weight_energy_atol_hartree": 1e-9,
        "same_weight_force_atol_hartree_per_bohr": 1e-9,
        "library_sha256": report.library_sha256, **fresh,
    }))
