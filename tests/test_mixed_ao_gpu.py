"""Real CUDA NN / CPU SCC acceptance for smooth active-AO V2 energy training.

Numerical gates are inherited from the CPU stationary first-parameter contract:
steps 3e-3, 1e-3, 3e-4, 1e-4; absolute 1e-8 plus relative 2e-3;
smaller steps must improve the error or remain below a 2e-10 plateau.
These are energy derivative tests, not force or general state derivatives.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    NativeSCCBridge,
    PDMDescriptorConfig,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    scc_train_batch_step,
)

pytestmark = pytest.mark.native_cpu_cuda


def _model() -> DeepXTBDPA4Model:
    torch.manual_seed(20261126)
    return DeepXTBDPA4Model(
        19, 8, hidden_dim=8, output_scale=0.1,
        descriptor_config=PDMDescriptorConfig(
            mode="smooth_trace", scale=4.0,
            projection_id="native-shell-active-ao-v2",
        ),
    ).double()


def _structure(name: str) -> StructureInput:
    if name == "water":
        return StructureInput(
            np.array([8, 1, 1]),
            np.array([[0., 0., 0.], [1.81, 0., 0.], [-0.45, 1.75, 0.]]),
        )
    return StructureInput(
        np.array([6, 8]), np.array([[0., 0., 0.], [2.13, 0., 0.]]),
    )


def _bridge(model, library, tolerances=(1e-10, 1e-12), **kwargs):
    return NativeSCCBridge(
        model, library_path=library, projection_mode="native-shell",
        max_scc_iterations=500, charge_tolerance=tolerances[0],
        energy_tolerance=tolerances[1], **kwargs,
    )


def _solve(bridge, structure):
    return bridge.self_consistent_torch(
        structure, correction_model=bridge.model,
        backend=XTBloomBackend(sc_bridge=bridge),
    )


def _assert_strict_energy_result(result, counts):
    assert result.energy.device.type == "cuda"
    assert result.energy.dtype == torch.float64
    assert result.state is not None and result.state.device.type == "cuda"
    assert result.state.is_leaf and result.state.requires_grad
    metadata = result.metadata
    assert metadata["nn_device"].startswith("cuda:")
    assert metadata["scc_backend"] == "cpu"
    assert metadata["native_precision"] == "float64"
    assert metadata["scc_converged"] and metadata["scc_valid"]
    assert metadata["scc_validation"] == "strict"
    assert metadata["energy_kind"] == "internal_energy"
    assert metadata["electronic_temperature"] == 0
    assert metadata["energy_derivative_mode"] == "parameter_gradient_surrogate"
    assert metadata["state_derivatives_supported"] is False
    assert metadata["force_displaced_scc_solves"] == 0
    assert metadata["corrected_scc_solves"] == 1
    assert metadata["baseline_scc_solves"] == 1
    assert metadata["total_scc_solves"] == 2
    descriptor = metadata["callback_metadata"]["descriptor"]
    assert descriptor["descriptor_id"] == "pdm-smooth-trace-v2"
    assert descriptor["projection_id"] == "native-shell-active-ao-v2"
    assert descriptor["active_ao_counts"] == counts


@pytest.mark.parametrize("molecule", ["CO", "water"])
@pytest.mark.parametrize("tolerances", [(1e-8, 1e-10), (1e-10, 1e-12)])
def test_gpu_stationary_parameters_match_independent_resolved_differences(
    native_cpu_library: Path, native_cuda_runtime: bool, tolerances, molecule,
):
    del native_cuda_runtime
    model = _model().cuda()
    structure = _structure(molecule)
    bridge = _bridge(model, native_cpu_library, tolerances)
    try:
        central = _solve(bridge, structure)
        _assert_strict_energy_result(
            central, [4, 1, 1] if molecule == "water" else [4, 4],
        )
        names = ("electronic_encoder", "fitting", "geometry_encoder")
        branches = [getattr(model, name) for name in names]
        parameters = [
            parameter for branch in branches for parameter in branch.parameters()
        ]
        gradients = torch.autograd.grad(central.energy, parameters)
        assert all(gradient.device.type == "cuda" for gradient in gradients)
        offset = 0
        for name, branch in zip(names, branches, strict=True):
            params = list(branch.parameters())
            grads = gradients[offset:offset + len(params)]
            offset += len(params)
            norm = torch.sqrt(sum(gradient.square().sum() for gradient in grads))
            assert norm.item() > 1e-8
            directions = [gradient / norm for gradient in grads]
            originals = [parameter.detach().clone() for parameter in params]
            errors = []
            try:
                for epsilon in (3e-3, 1e-3, 3e-4, 1e-4):
                    energies = []
                    for sign in (1, -1):
                        with torch.no_grad():
                            for parameter, original, direction in zip(
                                params, originals, directions, strict=True,
                            ):
                                parameter.copy_(original + sign * epsilon * direction)
                        # This oracle re-solves native SCC with perturbed weights;
                        # it does not reuse the converged-density surrogate graph.
                        result = bridge._compute_native_checked(
                            f"{molecule} {name} epsilon={epsilon} sign={sign}",
                            structure, callback_enabled=True, request_forces=False,
                        )
                        assert result.metadata["scc_converged"]
                        energies.append(result.energy)
                    numerical = (energies[0] - energies[1]) / (2 * epsilon)
                    analytic = norm.item()
                    error = abs(numerical - analytic)
                    errors.append(error)
                    print(
                        "GPU NN/CPU SCC GFN2 FP64 q=0 M=1 T=0 internal_energy",
                        molecule, name, "SCC", tolerances, "step", epsilon,
                        "analytic", analytic, "resolved", numerical, "error", error,
                    )
                    assert error <= 1e-8 + 2e-3 * max(abs(analytic), abs(numerical))
            finally:
                with torch.no_grad():
                    for parameter, original in zip(params, originals, strict=True):
                        parameter.copy_(original)
            assert min(errors[1:]) <= max(errors[0], 2e-10)
    finally:
        bridge.close()


def test_gpu_mixed_ragged_energy_matches_cpu_and_owns_closed_context_graphs(
    native_cpu_library: Path, native_cuda_runtime: bool,
):
    del native_cuda_runtime
    cpu_model = _model()
    gpu_model = copy.deepcopy(cpu_model).cuda()
    structures = [_structure("CO"), _structure("water")]
    cpu_bridge = _bridge(cpu_model, native_cpu_library)
    gpu_bridge = _bridge(gpu_model, native_cpu_library)
    padded_bridge = _bridge(gpu_model, native_cpu_library, projection_width=7)
    try:
        cpu_batch = cpu_bridge.self_consistent_torch_batch(
            structures, correction_model=cpu_model,
            backend=XTBloomBackend(sc_bridge=cpu_bridge),
        )
        gpu_batch = gpu_bridge.self_consistent_torch_batch(
            structures, correction_model=gpu_model,
            backend=XTBloomBackend(sc_bridge=gpu_bridge),
        )
        assert gpu_batch.energies.device.type == "cuda"
        assert gpu_batch.states is not None
        assert [tuple(state.shape) for state in gpu_batch.states] == [
            (1, 1, 8, 8), (1, 1, 6, 6),
        ]
        states_before = [state.detach().clone() for state in gpu_batch.states]
        assert gpu_batch.states[0].data_ptr() != gpu_batch.states[1].data_ptr()
        # A new native solve and eventual context destruction must not mutate
        # or invalidate earlier members' retained CUDA leaves and graphs.
        _solve(gpu_bridge, structures[0])
        padded = _solve(padded_bridge, structures[1])
        torch.testing.assert_close(
            padded.energy.detach(), gpu_batch.energies[1].detach(),
            atol=1e-9, rtol=0,
        )
        for state, before in zip(gpu_batch.states, states_before, strict=True):
            torch.testing.assert_close(state, before, atol=0, rtol=0)
        torch.testing.assert_close(
            gpu_batch.energies.detach().cpu(), cpu_batch.energies.detach(),
            atol=1e-9, rtol=0,
        )
        for metadata, counts in zip(
            gpu_batch.metadata, ([4, 4], [4, 1, 1]), strict=True,
        ):
            descriptor = metadata["callback_metadata"]["descriptor"]
            assert descriptor["active_ao_counts"] == counts
            assert metadata["scc_backend"] == "cpu"
            assert metadata["nn_device"].startswith("cuda:")
            assert metadata["force_displaced_scc_solves"] == 0
    finally:
        cpu_bridge.close()
        gpu_bridge.close()
        padded_bridge.close()
    cpu_gradients = torch.autograd.grad(
        cpu_batch.energies.sum(), list(cpu_model.parameters()),
    )
    gpu_gradients = torch.autograd.grad(
        gpu_batch.energies.sum(), list(gpu_model.parameters()),
    )
    for cpu, gpu in zip(cpu_gradients, gpu_gradients, strict=True):
        assert gpu.device.type == "cuda" and torch.isfinite(gpu).all()
        torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-10, rtol=1e-7)


def test_gpu_zero_correction_matches_same_library_baseline(
    native_cpu_library: Path, native_cuda_runtime: bool,
):
    del native_cuda_runtime
    model = _model().cuda()
    with torch.no_grad():
        model.fitting.layers[-1].weight.zero_()
        model.fitting.layers[-1].bias.zero_()
        model.element_constants.zero_()
    bridge = _bridge(model, native_cpu_library)
    try:
        for molecule in ("CO", "water"):
            result = _solve(bridge, _structure(molecule))
            assert result.base_energy is not None
            assert abs(result.energy.item() - result.base_energy) < 1e-10
            assert result.metadata["scc_converged"]
            assert result.metadata["baseline_scc_converged"]
            print(molecule, "GPU zero correction energy/base", result.energy.item(),
                  result.base_energy)
    finally:
        bridge.close()


def test_gpu_energy_updates_and_failure_gates(
    native_cpu_library: Path, native_cuda_runtime: bool, monkeypatch,
):
    del native_cuda_runtime
    model = _model()
    bridge = _bridge(model, native_cpu_library)
    # The trainer validates a CPU inference bundle before moving that same
    # model object to CUDA. Check this supported migration at solve time.
    model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    structures = [_structure("CO"), _structure("water")]
    seen_forward, seen_backward = set(), set()
    handles = []
    for name in ("electronic_encoder", "geometry_encoder", "fitting"):
        branch = getattr(model, name)
        handles.append(branch.register_forward_hook(
            lambda module, inputs, output, label=name:
            seen_forward.add((label, output.device.type))
        ))
        for parameter in branch.parameters():
            handles.append(parameter.register_hook(
                lambda gradient, label=name:
                seen_backward.add((label, gradient.device.type))
            ))
    try:
        initial = [_solve(bridge, item).energy.item() for item in structures]
        before = {
            name: value.detach().clone() for name, value in model.named_parameters()
        }
        metrics = scc_train_batch_step(
            model, bridge, structures, np.array(initial) + 0.01, optimizer,
            target_forces=[np.zeros((2, 3)), np.zeros((3, 3))],
            force_weight=0.0,
        )
        assert np.isfinite(metrics["total_loss"])
        assert seen_forward == seen_backward == {
            (name, "cuda")
            for name in ("electronic_encoder", "geometry_encoder", "fitting")
        }
        for prefix in ("electronic_encoder", "geometry_encoder", "fitting"):
            assert any(
                not torch.equal(parameter, before[name])
                for name, parameter in model.named_parameters()
                if name.startswith(prefix)
            )
        assert all(
            parameter.device.type == "cuda" and parameter.grad is not None
            and parameter.grad.device.type == "cuda"
            and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        before = {
            name: value.detach().clone() for name, value in model.named_parameters()
        }
        original_step = optimizer.step
        step_calls = []
        monkeypatch.setattr(
            optimizer, "step", lambda *args, **kwargs: step_calls.append(1),
        )
        # A real insufficient SCC budget must reject the batch before a step.
        bridge.max_scc_iterations = 1
        with pytest.raises(SCCValidationError, match="batch member 0"):
            scc_train_batch_step(model, bridge, structures, initial, optimizer)
        bridge.max_scc_iterations = 500
        assert not step_calls
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
        with pytest.raises(ValueError, match="target_energies must be finite"):
            scc_train_batch_step(
                model, bridge, structures, [np.nan, initial[1]], optimizer,
            )
        assert not step_calls
        optimizer_before = copy.deepcopy(optimizer.state_dict())
        bad_gradient = model.fitting.layers[-1].weight.register_hook(
            lambda gradient: torch.full_like(gradient, float("nan")),
        )
        try:
            with pytest.raises(FloatingPointError, match="non-finite gradient"):
                scc_train_batch_step(model, bridge, structures, initial, optimizer)
        finally:
            bad_gradient.remove()
        assert not step_calls
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
        current_states = optimizer.state_dict()["state"]
        for parameter_id, state in optimizer_before["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(
                    current_states[parameter_id][name], value, atol=0, rtol=0,
                )
        # Force acceptance belongs to Slice C. Both forward modes must fail
        # before any callback/native solve, including force-only objectives.
        native_calls = []
        monkeypatch.setattr(
            bridge, "_compute_native_checked",
            lambda *args, **kwargs: native_calls.append(1),
        )
        for force_mode in ("native", "finite_difference"):
            bridge.force_mode = force_mode
            with pytest.raises(ValueError, match="CUDA smooth V2 force training"):
                bridge.self_consistent_torch(
                    structures[0], correction_model=model,
                    backend=XTBloomBackend(sc_bridge=bridge), request_forces=True,
                )
            # The ragged entry preserves member context by wrapping this
            # direct-entry ValueError in its existing RuntimeError contract.
            with pytest.raises(RuntimeError, match="CUDA smooth V2 force training"):
                scc_train_batch_step(
                    model, bridge, structures, initial, optimizer,
                    target_forces=[np.zeros((2, 3)), np.zeros((3, 3))],
                    energy_weight=0.0, force_weight=1.0,
                )
        assert not native_calls and not step_calls
        monkeypatch.setattr(optimizer, "step", original_step)
    finally:
        for handle in handles:
            handle.remove()
        bridge.close()
