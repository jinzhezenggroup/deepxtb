"""Complete-SCC force supervision and independent mixed-derivative checks."""

from __future__ import annotations

import copy
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    BackendResult,
    DeepXTBDPA4Model,
    NativeSCCBridge,
    PDMDescriptorConfig,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    scc_train_step,
)


def test_missing_response_counterexample():
    theta = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    density = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    # E=0.5*(1+R)*D²-theta*D => F=-0.5*D², D*=theta/(1+R).
    # At R=1, theta=2 the full mixed derivative is -0.5, while the
    # explicit fixed-density force has no parameter dependence at all.
    frozen_force = -0.5 * density.square() + 0 * theta
    assert torch.autograd.grad(frozen_force, theta)[0].item() == 0
    errors = []
    for h in (3e-3, 1e-3, 3e-4):
        energies = []
        for sign in (1, -1):
            state = (theta.detach() / (2 + sign * h)).requires_grad_(True)
            full = 0.5 * (2 + sign * h) * state.square() - theta * state
            correction = -theta * state
            energies.append(full.detach() + correction - correction.detach())
        force = -(energies[0] - energies[1]) / (2 * h)
        gradient = torch.autograd.grad(force, theta)[0].item()
        errors.append(abs(gradient + 0.5))
    assert errors[-1] < 2e-8
    assert errors[-1] < errors[0]


def test_fixed_density_force_training_request_fails_before_library_load():
    model = DeepXTBDPA4Model(19, 2, hidden_dim=4).double()
    with pytest.raises(ValueError, match="fixed-density"):
        NativeSCCBridge(
            model, library_path="missing.so", force_mode="native",
            force_parameter_gradient_mode="fixed_density",
        )


def test_native_forward_rejects_missing_central_force_callback(monkeypatch):
    model, structure = _fixture("water")
    bridge = NativeSCCBridge.__new__(NativeSCCBridge)
    bridge.model = model
    bridge.cpu_threads = 1
    bridge.max_scc_iterations = 500
    bridge.charge_tolerance = 1e-10
    bridge.energy_tolerance = 1e-12
    bridge.electronic_temperature = 0.
    bridge.native_backend = "cpu"
    bridge.force_mode = "native"
    bridge._lock = threading.RLock()
    bridge._retain_energy_graph = False
    bridge._last_correction_force_tensor = None
    bridge._last_density_state_tensor = None
    calls = []

    def energy_without_force_callback(context, current, **kwargs):
        calls.append(kwargs)
        bridge._last_correction_energy_tensor = model.element_constants.sum()
        return BackendResult(
            energy=0., forces=np.zeros_like(current.positions),
            charges=np.zeros(len(current.atomic_numbers)),
            metadata={"scc_valid": True, "scc_validation": "strict"},
        )

    monkeypatch.setattr(
        bridge, "_compute_native_checked", energy_without_force_callback,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = copy.deepcopy(model.state_dict())
    step_calls = []
    monkeypatch.setattr(optimizer, "step", lambda: step_calls.append(True))
    with pytest.raises(RuntimeError, match="without an analytic force callback"):
        scc_train_step(
            model, bridge, structure, 0., optimizer,
            target_forces=np.zeros_like(structure.positions),
            energy_weight=0., force_weight=1.,
        )
    assert calls == [{"callback_enabled": True, "request_forces": True}]
    assert not step_calls
    assert not optimizer.state
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


def _fixture(molecule):
    torch.manual_seed(20261126)
    config = PDMDescriptorConfig(
        mode="smooth_trace", projection_id="native-shell-active-ao-v2",
        scale=4, charge_orders=(1, 2), spin_orders=(1, 2),
    )
    model = DeepXTBDPA4Model(
        19, 4, hidden_dim=8, output_scale=0.1, descriptor_config=config,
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


@pytest.mark.native_cpu
@pytest.mark.parametrize("molecule", ["CO", "water"])
@pytest.mark.parametrize("forward_mode", ["finite_difference", "native"])
@pytest.mark.parametrize("tolerances", [(1e-8, 1e-10), (1e-10, 1e-12)])
def test_native_force_only_loss_parameter_directions(
    native_cpu_library: Path, molecule, forward_mode, tolerances,
    monkeypatch: pytest.MonkeyPatch,
):
    model, structure = _fixture(molecule)
    bridge = NativeSCCBridge(
        model, library_path=native_cpu_library, projection_mode="native-shell",
        force_mode=forward_mode, max_scc_iterations=500,
        charge_tolerance=tolerances[0], energy_tolerance=tolerances[1],
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    calls = []
    original_compute = bridge._compute_native

    def counted_compute(current, **kwargs):
        calls.append((kwargs["callback_enabled"], kwargs["request_forces"]))
        return original_compute(current, **kwargs)

    monkeypatch.setattr(bridge, "_compute_native", counted_compute)

    def solve_native(current=structure, forces=True):
        return bridge._compute_native_checked(
            "independent force oracle", current,
            callback_enabled=True, request_forces=forces,
        )

    try:
        reference = solve_native()
        # A fixed force-only target with all three axes represented. No
        # energy loss enters either the analytic or numerical derivative.
        atom_weights = torch.arange(1, len(reference.forces) + 1)[:, None]
        target = torch.tensor(reference.forces) + (
            atom_weights * torch.tensor([0.03, -0.02, 0.01])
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
            expected_displaced = 6 * structure.atomic_numbers.size
            assert metadata["corrected_scc_solves"] == 1 + expected_displaced
            assert metadata["force_displaced_scc_solves"] == expected_displaced
            assert metadata["baseline_scc_solves"] == 1
            assert metadata["total_scc_solves"] == len(calls) == 2 + expected_displaced
            assert calls.count((False, False)) == 1
            assert calls.count((True, True)) == int(forward_mode == "native")
            assert metadata["force_forward_mode"] == forward_mode
            assert metadata["force_parameter_gradient_mode"] == (
                "finite_difference_total_scc"
            )
            assert metadata["force_finite_difference_step"] == h
            assert result.forces is not None
            if forward_mode == "native":
                np.testing.assert_allclose(
                    result.forces.detach().numpy(), reference.forces,
                    atol=1e-11, rtol=0,
                )
            else:
                np.testing.assert_allclose(
                    result.forces.detach().numpy(), reference.forces,
                    atol=5e-6, rtol=0,
                )
            loss = (result.forces - target).square().mean()
            branches = [model.electronic_encoder, model.fitting]
            gradients = torch.autograd.grad(
                loss, [p for branch in branches for p in branch.parameters()],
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
                            losses.append(float(
                                (torch.tensor(native.forces) - target).square().mean()
                            ))
                        numeric = (losses[0] - losses[1]) / (2 * epsilon)
                        error = abs(numeric - norm.item())
                        errors.append(error)
                        print(
                            molecule, forward_mode, tolerances, name, "h", h,
                            "epsilon", epsilon, "analytic", norm.item(),
                            "numeric", numeric, "error", error,
                        )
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
            assert force_errors[-1] < 5e-6
            print("cost", molecule, forward_mode, h, metadata["total_scc_solves"])
        print("coordinate errors", molecule, tolerances, force_errors)
        print("mixed error plateau", molecule, tolerances, gradient_errors)
        assert force_errors[-1] <= max(force_errors[0], 5e-8)
        for errors in gradient_errors.values():
            assert errors[-1] <= max(errors[0], 1e-8)
    finally:
        bridge.close()


@pytest.mark.native_cpu
def test_coarse_co_force_difference_is_rejected(native_cpu_library: Path):
    """Preserve the rejected 3e-3 bohr candidate at the unchanged force gate."""
    model, structure = _fixture("CO")
    bridge = NativeSCCBridge(
        model, library_path=native_cpu_library, projection_mode="native-shell",
        finite_difference_step=3e-3, max_scc_iterations=500,
        charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    try:
        exact = bridge._compute_native_checked(
            "coarse-step force oracle", structure,
            callback_enabled=True, request_forces=True,
        )
        candidate = bridge.self_consistent_torch(
            structure, correction_model=model, backend=XTBloomBackend(sc_bridge=bridge),
            request_forces=True,
        )
        assert candidate.forces is not None
        error = np.max(np.abs(candidate.forces.detach().numpy() - exact.forces))
        print("REJECTED coordinate step 3e-3 bohr: error", error, "gate", 5e-6)
        assert error > 5e-6
    finally:
        bridge.close()


@pytest.mark.native_cpu
@pytest.mark.parametrize("forward_mode", ["native", "finite_difference"])
def test_real_failed_force_stencil_invalidates_both_modes(
    native_cpu_library: Path, forward_mode, monkeypatch: pytest.MonkeyPatch,
):
    model, structure = _fixture("water")
    bridge = NativeSCCBridge(
        model, library_path=native_cpu_library, projection_mode="native-shell",
        force_mode=forward_mode, max_scc_iterations=500,
        charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = copy.deepcopy(model.state_dict())
    compute = bridge._compute_native

    def fail_displacement(current, **kwargs):
        limit = bridge.max_scc_iterations
        if not np.array_equal(current.positions, structure.positions):
            bridge.max_scc_iterations = 1
        try:
            return compute(current, **kwargs)
        finally:
            bridge.max_scc_iterations = limit

    monkeypatch.setattr(bridge, "_compute_native", fail_displacement)
    try:
        with pytest.raises(
            SCCValidationError, match=r"force stencil atom=0 axis=0 sign=\+",
        ):
            scc_train_step(
                model, bridge, structure, 0., optimizer,
                target_forces=np.zeros_like(structure.positions),
                energy_weight=0., force_weight=1., backend=backend,
            )
        assert not optimizer.state
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    finally:
        bridge.close()
