"""Required real-GPU full-SCC force derivatives at the unchanged CPU gates.

The matrix is declared before execution: CO/water, native/finite_difference,
SCC (charge, energy) tolerances (1e-8,1e-10)/(1e-10,1e-12), coordinate
steps 1e-3/3e-4/1e-4 bohr and parameter steps 3e-3/1e-3/3e-4.
The default eight-feature smooth V2 representation matches the GPU example.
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
    StructureInput,
    XTBloomBackend,
)

pytestmark = pytest.mark.native_cpu_cuda


def _fixture(molecule):
    torch.manual_seed(20261126)
    model = DeepXTBDPA4Model(
        19, 8, hidden_dim=8, output_scale=0.1,
        descriptor_config=PDMDescriptorConfig(
            mode="smooth_trace", projection_id="native-shell-active-ao-v2",
            scale=4, charge_orders=(1, 2, 3, 4), spin_orders=(1, 2, 3, 4),
        ),
    ).double()
    if molecule == "water":
        structure = StructureInput(
            np.array([8, 1, 1]),
            np.array([[0., 0., 0.], [1.81, 0., 0.], [-0.45, 1.75, 0.]]),
        )
    else:
        structure = StructureInput(
            np.array([6, 8]), np.array([[0., 0., 0.], [2.13, 0., 0.]]),
        )
    return model, structure


def _bridge(model, library, *, forward_mode="native", tolerances=(1e-10, 1e-12)):
    return NativeSCCBridge(
        model, library_path=library, projection_mode="native-shell",
        force_mode=forward_mode, max_scc_iterations=500,
        charge_tolerance=tolerances[0], energy_tolerance=tolerances[1],
    )


@pytest.mark.parametrize("molecule", ["CO", "water"])
@pytest.mark.parametrize("forward_mode", ["finite_difference", "native"])
@pytest.mark.parametrize("tolerances", [(1e-8, 1e-10), (1e-10, 1e-12)])
def test_gpu_force_loss_parameter_directions(
    native_cpu_library: Path, native_cuda_runtime: bool,
    molecule, forward_mode, tolerances, monkeypatch, record_property,
):
    del native_cuda_runtime
    model, structure = _fixture(molecule)
    model.cuda()
    bridge = _bridge(
        model, native_cpu_library, forward_mode=forward_mode, tolerances=tolerances,
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    calls = []
    compute = bridge._compute_native

    def counted_compute(current, **kwargs):
        calls.append((kwargs["callback_enabled"], kwargs["request_forces"]))
        return compute(current, **kwargs)

    monkeypatch.setattr(bridge, "_compute_native", counted_compute)

    def solve_native(current=structure, forces=True):
        return bridge._compute_native_checked(
            "independent GPU force oracle", current,
            callback_enabled=True, request_forces=forces,
        )

    rows = []
    try:
        reference = solve_native()
        target = torch.as_tensor(reference.forces, device="cuda") + (
            torch.arange(1, len(reference.forces) + 1, device="cuda")[:, None]
            * torch.tensor([0.03, -0.02, 0.01], device="cuda")
        )
        coordinate_direction = np.zeros_like(structure.positions)
        coordinate_direction[1] = [0.6, 0.8, 0.]
        exact_force = float((reference.forces * coordinate_direction).sum())
        force_errors = []
        gradient_errors = {"electronic_encoder": [], "fitting": []}
        for h in (1e-3, 3e-4, 1e-4):
            bridge.finite_difference_step = h
            calls.clear()
            result = bridge.self_consistent_torch(
                structure, correction_model=model, backend=backend,
                request_forces=True,
            )
            metadata = result.metadata
            displaced = 6 * len(structure.atomic_numbers)
            assert metadata["corrected_scc_solves"] == 1 + displaced
            assert metadata["force_displaced_scc_solves"] == displaced
            assert metadata["baseline_scc_solves"] == 1
            assert metadata["total_scc_solves"] == len(calls) == 2 + displaced
            assert calls.count((False, False)) == 1
            assert calls.count((True, True)) == int(forward_mode == "native")
            assert metadata["force_forward_mode"] == forward_mode
            assert metadata["force_parameter_gradient_mode"] == (
                "finite_difference_total_scc"
            )
            assert metadata["force_finite_difference_step"] == h
            assert metadata["scc_backend"] == "cpu"
            assert metadata["native_precision"] == "float64"
            assert metadata["nn_device"].startswith("cuda:")
            assert metadata["scc_converged"] and metadata["scc_valid"]
            assert metadata["scc_validation"] == "strict"
            assert result.forces is not None
            assert result.forces.device.type == "cuda"
            assert result.forces.dtype == torch.float64
            np.testing.assert_allclose(
                result.forces.detach().cpu().numpy(), reference.forces,
                atol=1e-11 if forward_mode == "native" else 5e-6, rtol=0,
            )
            loss = (result.forces - target).square().mean()
            branches = [model.electronic_encoder, model.fitting]
            gradients = torch.autograd.grad(
                loss, [p for branch in branches for p in branch.parameters()],
            )
            assert all(
                g.device.type == "cuda" and torch.isfinite(g).all() for g in gradients
            )
            offset = 0
            for name, branch in zip(gradient_errors, branches, strict=True):
                params = list(branch.parameters())
                grads = gradients[offset:offset + len(params)]
                offset += len(params)
                norm = torch.sqrt(sum(g.square().sum() for g in grads))
                assert norm > 1e-10
                directions = [g / norm for g in grads]
                originals = [p.detach().clone() for p in params]
                errors = []
                try:
                    for epsilon in (3e-3, 1e-3, 3e-4):
                        losses = []
                        for sign in (1, -1):
                            with torch.no_grad():
                                for p, original, direction in zip(
                                    params, originals, directions, strict=True,
                                ):
                                    p.copy_(original + sign * epsilon * direction)
                            native = solve_native()
                            losses.append(float((
                                torch.as_tensor(native.forces, device="cuda") - target
                            ).square().mean()))
                        numeric = (losses[0] - losses[1]) / (2 * epsilon)
                        error = abs(numeric - norm.item())
                        errors.append(error)
                        row = {
                            "molecule": molecule, "mode": forward_mode,
                            "scc_tolerances": tolerances, "branch": name,
                            "coordinate_step_bohr": h, "parameter_step": epsilon,
                            "analytic": norm.item(), "numeric": numeric,
                            "error": error,
                        }
                        rows.append(row)
                        print("GPU force direction", row)
                        assert error <= 1e-8 + 3e-3 * max(abs(numeric), norm.item())
                finally:
                    with torch.no_grad():
                        for p, original in zip(params, originals, strict=True):
                            p.copy_(original)
                gradient_errors[name].append(min(errors))
            plus = solve_native(StructureInput(
                structure.atomic_numbers,
                structure.positions + h * coordinate_direction,
            ), forces=False)
            minus = solve_native(StructureInput(
                structure.atomic_numbers,
                structure.positions - h * coordinate_direction,
            ), forces=False)
            force_fd = -(plus.energy - minus.energy) / (2 * h)
            force_errors.append(abs(force_fd - exact_force))
            print("GPU force coordinate", molecule, forward_mode, tolerances, h,
                  "error", force_errors[-1], "total_scc_solves",
                  metadata["total_scc_solves"])
            assert force_errors[-1] < 5e-6
        assert force_errors[-1] <= max(force_errors[0], 5e-8)
        for errors in gradient_errors.values():
            assert errors[-1] <= max(errors[0], 1e-8)
        record_property("coordinate_errors", force_errors)
        record_property("force_direction_rows", rows)
    finally:
        bridge.close()


@pytest.mark.parametrize("forward_mode", ["native", "finite_difference"])
def test_gpu_ragged_forces_match_cpu_after_context_close(
    native_cpu_library, native_cuda_runtime, forward_mode,
):
    del native_cuda_runtime
    cpu_model, _ = _fixture("CO")
    gpu_model = copy.deepcopy(cpu_model).cuda()
    structures = [_fixture(name)[1] for name in ("CO", "water")]
    cpu_bridge = _bridge(cpu_model, native_cpu_library, forward_mode=forward_mode)
    gpu_bridge = _bridge(gpu_model, native_cpu_library, forward_mode=forward_mode)
    padded_bridge = NativeSCCBridge(
        gpu_model, library_path=native_cpu_library, projection_mode="native-shell",
        projection_width=7, force_mode=forward_mode, max_scc_iterations=500,
        charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    try:
        cpu_batch = cpu_bridge.self_consistent_torch_batch(
            structures, correction_model=cpu_model,
            backend=XTBloomBackend(sc_bridge=cpu_bridge), request_forces=True,
        )
        gpu_batch = gpu_bridge.self_consistent_torch_batch(
            structures, correction_model=gpu_model,
            backend=XTBloomBackend(sc_bridge=gpu_bridge), request_forces=True,
        )
        padded = padded_bridge.self_consistent_torch(
            structures[1], correction_model=gpu_model,
            backend=XTBloomBackend(sc_bridge=padded_bridge), request_forces=True,
        )
        assert gpu_batch.forces.device.type == "cuda"
        assert gpu_batch.atom_mask.device.type == "cuda"
        assert gpu_batch.atom_mask.tolist() == [[True, True, False], [True, True, True]]
        torch.testing.assert_close(
            gpu_batch.forces.detach().cpu(), cpu_batch.forces.detach(),
            atol=1e-9, rtol=0,
        )
        torch.testing.assert_close(
            padded.forces.detach(), gpu_batch.forces[1].detach(), atol=1e-9, rtol=0,
        )
    finally:
        cpu_bridge.close()
        gpu_bridge.close()
        padded_bridge.close()
    cpu_loss = cpu_batch.forces[cpu_batch.atom_mask].square().mean()
    gpu_loss = gpu_batch.forces[gpu_batch.atom_mask].square().mean()
    cpu_grads = torch.autograd.grad(cpu_loss, list(cpu_model.parameters()))
    gpu_grads = torch.autograd.grad(gpu_loss, list(gpu_model.parameters()))
    for cpu, gpu in zip(cpu_grads, gpu_grads, strict=True):
        assert gpu.device.type == "cuda" and torch.isfinite(gpu).all()
        torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-10, rtol=1e-7)


def test_gpu_baseline_forces_are_one_strict_same_library_solve(
    native_cpu_library, native_cuda_runtime, monkeypatch,
):
    del native_cuda_runtime
    model, structure = _fixture("water")
    bridge = _bridge(model.cuda(), native_cpu_library)
    calls = []
    compute = bridge._compute_native

    def counted(current, **kwargs):
        calls.append(kwargs)
        return compute(current, **kwargs)

    monkeypatch.setattr(bridge, "_compute_native", counted)
    try:
        result = bridge.baseline_singlepoint(structure, request_forces=True)
        assert calls == [{"callback_enabled": False, "request_forces": True}]
        assert result.forces.shape == structure.positions.shape
        assert np.isfinite(result.forces).all()
        assert result.metadata["scc_valid"] and result.metadata["scc_converged"]
        assert result.metadata["corrected_scc_solves"] == 0
        assert result.metadata["baseline_scc_solves"] == 1
        assert result.metadata["total_scc_solves"] == 1
        assert result.metadata["force_displaced_scc_solves"] == 0
        assert result.metadata["force_forward_mode"] == "native"
        assert result.metadata["force_parameter_gradient_mode"] == "none"
    finally:
        bridge.close()


@pytest.mark.parametrize("forward_mode", ["native", "finite_difference"])
def test_gpu_zero_correction_forces_match_same_library_baseline(
    native_cpu_library, native_cuda_runtime, forward_mode,
):
    del native_cuda_runtime
    model, _ = _fixture("CO")
    model.cuda()
    with torch.no_grad():
        model.fitting.layers[-1].weight.zero_()
        model.fitting.layers[-1].bias.zero_()
        model.element_constants.zero_()
    bridge = _bridge(model, native_cpu_library, forward_mode=forward_mode)
    try:
        for molecule in ("CO", "water"):
            structure = _fixture(molecule)[1]
            baseline = bridge.baseline_singlepoint(structure, request_forces=True)
            corrected = bridge.self_consistent_torch(
                structure, correction_model=model,
                backend=XTBloomBackend(sc_bridge=bridge), request_forces=True,
            )
            assert abs(corrected.energy.item() - baseline.energy) < 1e-10
            np.testing.assert_allclose(
                corrected.forces.detach().cpu().numpy(), baseline.forces,
                atol=1e-11 if forward_mode == "native" else 5e-6, rtol=0,
            )
            assert corrected.metadata["scc_converged"]
            assert corrected.metadata["baseline_scc_converged"]
    finally:
        bridge.close()
