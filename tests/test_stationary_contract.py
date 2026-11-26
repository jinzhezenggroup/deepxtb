"""Stationary first-parameter derivatives, not complete state objectives."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    DifferentiableSCCResult,
    NativeSCCBridge,
    PDMDescriptorConfig,
    StructureInput,
    XTBloomBackend,
    implicit_adjoint_gradients,
    scc_train_step,
    scc_train_step_implicit,
)
from deepxtb.scc_settings import KELVIN_TO_HARTREE, SCCSettings, temperature_in_hartree


def _model(projection_id="native-shell-v1"):
    torch.manual_seed(20261126)
    return DeepXTBDPA4Model(
        19, 8, hidden_dim=8, output_scale=0.1,
        descriptor_config=PDMDescriptorConfig(
            mode="smooth_trace", scale=4, projection_id=projection_id,
        ),
    ).double()


def _structure():
    return StructureInput(np.array([6, 8]), np.array([[0., 0., 0.], [2.13, 0., 0.]]))


def _configuration_bridge(model):
    bridge = NativeSCCBridge.__new__(NativeSCCBridge)
    bridge.model = model
    bridge.cpu_threads = 1
    bridge.max_scc_iterations = 500
    bridge.charge_tolerance = 1e-10
    bridge.energy_tolerance = 1e-12
    bridge.electronic_temperature = 0.0
    bridge.native_backend = "cpu"
    return bridge


@pytest.mark.parametrize("setting,value", [
    ("method", "GFN1-xTB"), ("backend", "cuda"), ("cpu_threads", 2),
    ("max_scc_iterations", 2), ("charge_tolerance", 1e-6),
    ("energy_tolerance", 1e-8), ("electronic_temperature", 300),
    ("energy_kind", "helmholtz_free_energy"), ("warm_start", True),
])
def test_conflicting_configuration_prevents_optimizer_update(setting, value):
    model = _model()
    bridge = _configuration_bridge(model)
    backend = XTBloomBackend(sc_bridge=bridge, **{setting: value})
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="conflicting|warm_start"):
        scc_train_step(model, bridge, _structure(), 0., optimizer, backend=backend)
    assert not optimizer.state
    for parameter, previous in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, previous, rtol=0, atol=0)


def test_kelvin_conversion_and_finite_temperature_training_gate():
    assert temperature_in_hartree(300, "kelvin") == 300 * 3.166808578545117e-6
    bridge = _configuration_bridge(_model())
    bridge.electronic_temperature = temperature_in_hartree(300, "kelvin")
    backend = XTBloomBackend(sc_bridge=bridge)
    assert backend.electronic_temperature == bridge.electronic_temperature
    assert backend.energy_kind == "helmholtz_free_energy"
    bridge._check_backend(backend)
    with pytest.raises(ValueError, match="zero electronic temperature"):
        bridge._check_backend(backend, training=True)
    assert bridge.calculation_settings.as_dict()["electronic_temperature"] == 300
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            temperature_in_hartree(value, "kelvin")
    with pytest.raises(ValueError, match="unit"):
        temperature_in_hartree(1, "celsius")


@pytest.mark.parametrize("temperature_options", [
    {"electronic_temperature": 300.},
    {"electronic_temperature": 300., "electronic_temperature_unit": "kelvin"},
    {
        "electronic_temperature": 300. * KELVIN_TO_HARTREE,
        "electronic_temperature_unit": "hartree",
    },
    {},  # Inherit the native bridge's canonical k_B T, not a Kelvin number.
])
def test_public_python_adapter_receives_kelvin(temperature_options, monkeypatch):
    bridge = _configuration_bridge(_model())
    bridge.electronic_temperature = 300. * KELVIN_TO_HARTREE
    backend = XTBloomBackend(sc_bridge=bridge, **temperature_options)
    calls = []

    class PublicCalculator:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def singlepoint(self):
            return SimpleNamespace(
                energy=-6., forces=np.zeros((2, 3)), charges=np.zeros(2),
                scc_status=0, scc_converged=True, scc_iterations=5,
            )

    monkeypatch.setattr(backend, "_import_xtbloom", lambda: PublicCalculator)
    result = backend.singlepoint(_structure())
    assert calls[0]["electronic_temperature"] == pytest.approx(300.)
    assert backend.electronic_temperature == pytest.approx(300. * KELVIN_TO_HARTREE)
    assert result.metadata["electronic_temperature"] == pytest.approx(300.)
    assert result.metadata["electronic_temperature_unit"] == "kelvin"
    assert result.metadata["native_electronic_temperature"] == pytest.approx(
        300. * KELVIN_TO_HARTREE
    )
    assert result.metadata["native_electronic_temperature_unit"] == "hartree"
    assert result.metadata["energy_kind"] == "helmholtz_free_energy"


@pytest.mark.parametrize("temperature,energy_kind", [
    (300., "internal_energy"), (0., "helmholtz_free_energy"), (0., "unknown"),
])
def test_public_energy_kind_mismatch_fails_before_import(
    temperature, energy_kind, monkeypatch,
):
    backend = XTBloomBackend(
        electronic_temperature=temperature, energy_kind=energy_kind,
    )

    def unexpected_import():
        pytest.fail("invalid energy-kind requests must fail before backend import")

    monkeypatch.setattr(backend, "_import_xtbloom", unexpected_import)
    with pytest.raises(ValueError, match="energy_kind"):
        backend.singlepoint(_structure())


def test_requested_energy_kind_fails_before_native_library_load():
    with pytest.raises(ValueError, match="energy_kind"):
        NativeSCCBridge(
            _model(), projection_mode="native-shell",
            electronic_temperature=300, electronic_temperature_unit="kelvin",
            energy_kind="internal_energy", library_path="missing.so",
        )
    with pytest.raises(ValueError, match="max_scc_iterations"):
        SCCSettings(max_scc_iterations=0)


def test_stationary_counterexample_rejects_double_response_correction():
    # E(R,D,theta)=0.5*(1+R)*D²-theta*D. R=1, theta=2 => D*=1.
    theta = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    density = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    full = density.square() - theta * density
    correction = -theta * density
    surrogate = full.detach() + correction - correction.detach()
    def residual(d):
        return 2 * d - theta
    (stationary,) = torch.autograd.grad(surrogate, theta, retain_graph=True)
    assert stationary.item() == -1
    wrong = implicit_adjoint_gradients(surrogate, density, residual, [theta])
    assert wrong.parameter_gradients[0].item() == -2
    full = density.square() - theta * density
    correct = implicit_adjoint_gradients(full, density, residual, [theta])
    assert correct.parameter_gradients[0].item() == -1


def test_implicit_training_requires_explicit_genuine_state_objective():
    model = _model()
    theta = model.element_constants
    state = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    result = DifferentiableSCCResult(energy=-theta[6], state=state)
    bridge = SimpleNamespace(self_consistent_torch=lambda *a, **kw: result)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    def residual(d):
        return 2 * d - theta[6]
    with pytest.raises(ValueError, match="parameter-gradient surrogate"):
        scc_train_step_implicit(
            model, bridge, _structure(), 0., optimizer, residual,
        )
    assert theta[6].item() == 0
    assert not optimizer.state
    with pytest.raises(ValueError, match="returned the parameter-gradient surrogate"):
        scc_train_step_implicit(
            model, bridge, _structure(), 0., optimizer, residual,
            state_objective_fn=lambda d: result.energy,
        )
    # Independent analytic reference: E=0.5*D², D*=theta/2=1.
    with torch.no_grad():
        theta[6] = 2
    scc_train_step_implicit(
        model, bridge, _structure(), 0., optimizer, residual,
        state_objective_fn=lambda d: 0.5 * d.square(),
    )
    assert theta[6].item() == pytest.approx(2 - 1e-3 * 0.5)


@pytest.mark.native_cpu
@pytest.mark.parametrize("molecule", ["CO", "water"])
@pytest.mark.parametrize("tolerances", [(1e-8, 1e-10), (1e-10, 1e-12)])
def test_native_stationary_parameter_directions(
    native_cpu_library: Path, tolerances, molecule,
):
    model = _model(
        "native-shell-active-ao-v2" if molecule == "water" else "native-shell-v1"
    )
    bridge = NativeSCCBridge(
        model, library_path=native_cpu_library, projection_mode="native-shell",
        max_scc_iterations=500, charge_tolerance=tolerances[0],
        energy_tolerance=tolerances[1],
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    structure = (
        StructureInput(
            np.array([8, 1, 1]),
            np.array([[0., 0., 0.], [1.81, 0., 0.], [-0.45, 1.75, 0.]]),
        ) if molecule == "water" else _structure()
    )
    try:
        result = bridge.self_consistent_torch(
            structure, correction_model=model, backend=backend,
        )
        assert result.energy_derivative_mode == "parameter_gradient_surrogate"
        metadata = result.metadata
        assert metadata["energy_kind"] == "internal_energy"
        assert metadata["electronic_temperature"] == 0
        assert metadata["electronic_temperature_unit"] == "kelvin"
        assert metadata["native_electronic_temperature_unit"] == "hartree"
        assert metadata["position_unit"] == "bohr"
        assert metadata["energy_unit"] == "hartree"
        assert metadata["state_derivatives_supported"] is False
        print("stationary contract:", metadata)
        branches = [model.electronic_encoder, model.fitting, model.geometry_encoder]
        parameters = [p for branch in branches for p in branch.parameters()]
        gradients = torch.autograd.grad(result.energy, parameters)
        offset = 0
        for name, branch in zip(
            ["electronic_encoder", "fitting", "geometry_encoder"],
            branches, strict=True,
        ):
            params = list(branch.parameters())
            grads = gradients[offset:offset + len(params)]
            offset += len(params)
            norm = torch.sqrt(sum(g.square().sum() for g in grads))
            assert norm > 1e-8
            directions = [g / norm for g in grads]
            originals = [p.detach().clone() for p in params]
            errors = []
            for epsilon in (3e-3, 1e-3, 3e-4, 1e-4):
                energies = []
                for sign in (1, -1):
                    with torch.no_grad():
                        for p, original, direction in zip(
                            params, originals, directions, strict=True,
                        ):
                            p.copy_(original + sign * epsilon * direction)
                    solved = bridge._compute_native_checked(
                        f"parameter {name} epsilon={epsilon} sign={sign}", structure,
                        callback_enabled=True, request_forces=False,
                    )
                    energies.append(solved.energy)
                numerical = (energies[0] - energies[1]) / (2 * epsilon)
                analytic = norm.item()
                error = abs(numerical - analytic)
                errors.append(error)
                print(molecule, name, tolerances, epsilon, analytic, numerical, error)
                assert error <= 1e-8 + 2e-3 * max(abs(analytic), abs(numerical))
            with torch.no_grad():
                for p, original in zip(params, originals, strict=True):
                    p.copy_(original)
            assert min(errors[1:]) <= max(errors[0], 2e-10)
    finally:
        bridge.close()
