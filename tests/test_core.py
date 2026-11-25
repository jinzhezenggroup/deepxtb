from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from deepxtb import (
    BackendResult,
    ChargeSpinCondition,
    DeepXTBCalculator,
    DeepXTBDPA4Model,
    FeatureSet,
    SCCValidationError,
    StructureInput,
    ToyBackend,
    TrainingBatch,
    TrainingFrame,
    build_and_write_dataset,
    build_training_frame,
    collate_training_frames,
    compute_frozen_correction_force,
    correction_loss,
    fit_atomic_energy_offsets,
    implicit_adjoint_gradients,
    load_training_frame,
    make_charge_spin_descriptor,
    predict_energy_force,
    radial_feature_dim,
    radial_geometry_features,
    save_training_frame,
    train_step,
)

pytestmark = pytest.mark.portable


def test_implicit_adjoint_matches_converged_fixed_point_gradient() -> None:
    """The CP-SCF adjoint reproduces the derivative of a solved fixed point.

    For ``R(x, theta) = x - theta`` and ``E(x) = x²/2`` the converged state is
    ``x*=theta`` and the total derivative is simply ``dE/dtheta = theta``.
    This exercises both the transposed residual solve and the residual-parameter
    contraction while keeping the expected answer analytic.
    """

    theta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    state = theta.detach().clone().requires_grad_(True)

    def residual_fn(value: torch.Tensor) -> torch.Tensor:
        return value - theta

    energy = 0.5 * state.square()
    result = implicit_adjoint_gradients(energy, state, residual_fn, [theta])
    assert torch.allclose(result.adjoint, 2.0 * torch.ones_like(state))
    assert torch.allclose(result.residual, torch.zeros_like(state))
    assert torch.allclose(result.parameter_gradients[0], theta)


def test_charge_spin_condition_and_parity() -> None:
    state = ChargeSpinCondition(charge=-1, multiplicity=2)
    assert state.uhf == 1
    assert state.spin_channels == 2
    assert np.allclose(state.as_array(), [-1.0, 1.0, 2.0])
    state.validate_atomic_numbers(np.array([6, 1, 1]))

    # H2 has two electrons: singlet and triplet are allowed, doublet is not.
    ChargeSpinCondition(multiplicity=1).validate_atomic_numbers(np.array([1, 1]))
    ChargeSpinCondition(multiplicity=3).validate_atomic_numbers(np.array([1, 1]))
    with pytest.raises(ValueError, match="parity"):
        ChargeSpinCondition(multiplicity=2).validate_atomic_numbers(np.array([1, 1]))
    # Fractional charge deliberately leaves state realizability to xTBloom.
    ChargeSpinCondition(charge=0.25, multiplicity=2).validate_atomic_numbers(
        np.array([1, 1])
    )


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_multiplicity(bad: object) -> None:
    with pytest.raises(ValueError):
        ChargeSpinCondition(multiplicity=bad)  # type: ignore[arg-type]


def _descriptor_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    density = torch.tensor(
        [[[0.8, 0.1, 0.0], [0.1, 0.4, 0.2], [0.0, 0.2, 0.6]]],
        dtype=torch.float64,
    )
    density = 0.5 * (density + density.transpose(-1, -2))
    spin = torch.tensor(
        [[[0.2, 0.0, 0.1], [0.0, -0.1, 0.0], [0.1, 0.0, 0.3]]],
        dtype=torch.float64,
    )
    overlap = torch.tensor(
        [
            [[1.0, 0.0], [0.1, 0.2]],
            [[0.0, 0.4], [1.0, 0.0]],
            [[0.2, 0.1], [0.0, 1.0]],
        ],
        dtype=torch.float64,
    )
    return density, spin, overlap


def test_projected_density_is_batched_and_alpha_beta_exchange_invariant() -> None:
    density, spin, overlap = _descriptor_inputs()
    descriptor = make_charge_spin_descriptor(density, [overlap], spin)
    swapped = make_charge_spin_descriptor(density, [overlap], -spin)
    assert descriptor.charge.shape == (1, 2, 2)
    assert descriptor.fused.shape == (1, 2, 4)
    assert torch.allclose(descriptor.charge, swapped.charge)
    assert torch.allclose(descriptor.spin, swapped.spin, atol=1.0e-12)
    assert torch.isfinite(descriptor.fused).all()


def test_geometry_reference_descriptor_and_mask() -> None:
    numbers = torch.tensor([8, 1, 1])
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]])
    features = radial_geometry_features(numbers, positions, n_radial=6)
    assert features.shape == (3, radial_feature_dim(6))
    batched = radial_geometry_features(
        numbers[None, :],
        positions[None, :, :],
        n_radial=6,
        atom_mask=torch.tensor([[1, 1, 0]]),
    )
    assert batched.shape == (1, 3, radial_feature_dim(6))
    assert torch.allclose(batched[0, 2], torch.zeros_like(batched[0, 2]))


def test_model_accepts_mixed_input_dtype_and_exposes_spin_potentials() -> None:
    density, spin, overlap = _descriptor_inputs()
    geometry = torch.randn(1, 2, 3, dtype=torch.float32)
    atomic_numbers = torch.tensor([[1, 6]])
    model = DeepXTBDPA4Model(3, 4, hidden_dim=12).double()
    result = model.correction_from_density(
        geometry,
        atomic_numbers,
        ChargeSpinCondition(charge=-1, multiplicity=2),
        density,
        [overlap],
        spin,
        create_graph=True,
    )
    assert result.energy.dtype == torch.float64
    assert result.potential_alpha.shape == density.shape
    assert result.potential_beta.shape == density.shape
    assert torch.allclose(
        result.potential_alpha + result.potential_beta,
        2.0 * result.potential_charge,
        atol=1.0e-12,
    )
    assert torch.allclose(
        result.potential_alpha - result.potential_beta,
        2.0 * result.potential_spin,
        atol=1.0e-12,
    )
    assert torch.allclose(
        result.potential_charge, result.potential_charge.transpose(-1, -2)
    )
    assert torch.allclose(
        result.potential_spin, result.potential_spin.transpose(-1, -2)
    )


def test_model_can_preserve_density_graph_for_implicit_scc() -> None:
    """Implicit SCC callers may keep an upstream density leaf attached."""

    density, spin, overlap = _descriptor_inputs()
    density = density.requires_grad_(True)
    model = DeepXTBDPA4Model(3, 4, hidden_dim=12).double()
    geometry = torch.randn(1, 2, 3, dtype=torch.float64)
    atomic_numbers = torch.tensor([[1, 6]])
    result = model.correction_from_density(
        geometry,
        atomic_numbers,
        ChargeSpinCondition(),
        density,
        [overlap],
        spin,
        create_graph=True,
        detach_density=False,
    )
    (density_gradient,) = torch.autograd.grad(result.energy.sum(), density)
    assert torch.isfinite(density_gradient).all()


def test_frozen_force_contraction_matches_manual_einsum() -> None:
    torch.manual_seed(4)
    model = DeepXTBDPA4Model(2, 4, hidden_dim=10).double()
    geometry = torch.randn(1, 2, 2, dtype=torch.float64)
    electronic = torch.randn(1, 2, 4, dtype=torch.float64)
    atom_types = torch.tensor([[1, 6]])
    grad_vx = torch.randn(1, 2, 3, 2, 4, dtype=torch.float64)
    energy, force = compute_frozen_correction_force(
        model,
        geometry,
        electronic,
        atom_types,
        ChargeSpinCondition(),
        grad_vx,
    )
    descriptor = electronic.detach().requires_grad_(True)
    expected_energy = model.forward_from_features(
        geometry, descriptor, atom_types, ChargeSpinCondition()
    )
    (derivative,) = torch.autograd.grad(expected_energy.sum(), descriptor)
    expected_force = -torch.einsum("...bxap,...ap->...bx", grad_vx, derivative)
    assert torch.allclose(energy, expected_energy)
    assert torch.allclose(force, expected_force)


def test_toy_backend_and_calculator_without_xtbloom() -> None:
    numbers = np.array([8, 1, 1])
    positions = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]])
    structure = StructureInput(numbers, positions, charge=-1, multiplicity=2)
    result = ToyBackend().singlepoint(structure)
    assert result.forces.shape == (3, 3)
    assert np.isclose(result.charges.sum(), -1.0)
    assert np.isclose(result.spin_populations.sum(), 1.0)

    model = DeepXTBDPA4Model(1, 1, hidden_dim=4)
    calculator = DeepXTBCalculator(model, backend=ToyBackend(), mode="base")
    output = calculator.singlepoint(numbers, positions, charge=-1, multiplicity=2)
    assert np.isfinite(output.energy)
    assert output.correction_energy == 0.0
    batch = calculator.batch_singlepoint(
        [
            structure,
            StructureInput(numbers, positions, charge=0, multiplicity=1),
        ]
    )
    assert [item.metadata["multiplicity"] for item in batch] == [2, 1]

    strict = DeepXTBCalculator(model, backend=ToyBackend(), mode="sc")
    with pytest.raises(NotImplementedError, match="native xTBloom bridge"):
        strict.singlepoint(numbers, positions, charge=-1, multiplicity=2)


def test_private_scc_bridge_is_injected_without_touching_xtbloom() -> None:
    class Bridge:
        def self_consistent(self, structure, *, correction_model, backend):
            assert structure.charge == -1.0
            assert structure.multiplicity == 2
            assert correction_model is model
            assert backend.sc_bridge is self
            return result

    model = DeepXTBDPA4Model(1, 1, hidden_dim=4)
    result = ToyBackend().singlepoint(
        StructureInput(
            np.array([8, 1, 1]),
            np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]]),
            charge=-1,
            multiplicity=2,
        )
    )
    from deepxtb import XTBloomBackend

    backend = XTBloomBackend(sc_bridge=Bridge())
    output = backend.self_consistent(
        StructureInput(
            np.array([8, 1, 1]),
            np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]]),
            charge=-1,
            multiplicity=2,
        ),
        correction_model=model,
    )
    assert output is result


def test_training_batch_supports_variable_atoms_and_checkpoint(tmp_path) -> None:
    """The supervised correction path preserves masks, forces, and conditions."""

    torch.manual_seed(19)
    model = DeepXTBDPA4Model(3, 4, hidden_dim=8).double()

    def frame(n: int, condition: ChargeSpinCondition, energy: float) -> TrainingFrame:
        return TrainingFrame(
            atomic_numbers=np.array([1] * n),
            geometry_features=np.random.default_rng(n).normal(size=(n, 3)),
            electronic_features=np.random.default_rng(10 + n).normal(size=(n, 4)),
            condition=condition,
            energy=energy,
            forces=np.zeros((n, 3)),
            geometry_jacobian=np.zeros((n, 3, n, 3)),
            electronic_jacobian=np.zeros((n, 3, n, 4)),
        )

    batch = collate_training_frames(
        [
            frame(2, ChargeSpinCondition(charge=0, multiplicity=1), 0.2),
            frame(3, ChargeSpinCondition(charge=0, multiplicity=2), -0.1),
        ]
    )
    assert batch.geometry_features.shape == (2, 3, 3)
    assert batch.electronic_features.shape == (2, 3, 4)
    assert batch.atom_mask.tolist() == [[True, True, False], [True, True, True]]
    assert batch.condition.tolist() == [[0.0, 0.0, 1.0], [0.0, 1.0, 2.0]]

    energy, force = predict_energy_force(model, batch)
    assert energy.shape == (2,)
    assert force is not None and force.shape == (2, 3, 3)
    loss, diagnostics = correction_loss(model, batch)
    assert torch.isfinite(loss)
    assert set(diagnostics) == {"energy_loss", "force_loss", "total_loss"}
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    values = train_step(model, batch, optimizer)
    assert all(np.isfinite(value) for value in values.values())

    no_jacobian = collate_training_frames(
        [
            TrainingFrame(
                atomic_numbers=np.array([1, 1]),
                geometry_features=np.zeros((2, 3)),
                electronic_features=np.zeros((2, 4)),
                condition=ChargeSpinCondition(),
                energy=0.0,
                forces=np.zeros((2, 3)),
            )
        ]
    )
    with pytest.raises(ValueError, match="feature Jacobian"):
        correction_loss(model, no_jacobian)
    inactive_loss, inactive_diagnostics = correction_loss(
        model, no_jacobian, force_weight=0.0
    )
    assert torch.isfinite(inactive_loss)
    assert inactive_diagnostics["force_loss"].item() == 0.0

    frame_path = tmp_path / "frame.npz"
    frame_to_save = frame(2, ChargeSpinCondition(), 0.2)
    save_training_frame(frame_to_save, frame_path)
    loaded_frame = load_training_frame(frame_path)
    assert loaded_frame.condition == frame_to_save.condition
    np.testing.assert_allclose(
        loaded_frame.geometry_features, frame_to_save.geometry_features
    )
    np.testing.assert_allclose(
        loaded_frame.electronic_jacobian, frame_to_save.electronic_jacobian
    )

    path = tmp_path / "deepxtb-model.pt"
    model.save(path)
    restored = DeepXTBDPA4Model.load(path)
    restored_energy, _ = predict_energy_force(restored, batch)
    torch.testing.assert_close(
        model.forward_from_features(
            batch.geometry_features,
            batch.electronic_features,
            batch.atom_types,
            batch.condition,
            atom_mask=batch.atom_mask,
        ),
        restored_energy,
    )


def test_atomic_energy_offsets_remove_composition_zero_point() -> None:
    """Element-count least squares recovers and removes an energy zero."""

    frames = [
        np.array([1, 1, 6]),
        np.array([1, 8]),
        np.array([6, 8, 8]),
        np.array([1, 6, 8]),
    ]
    baseline = np.array([-1.0, -2.0, -3.0, -4.0])
    true_offsets = {1: 0.25, 6: -1.5, 8: 2.0}
    correction = np.asarray(
        [sum(true_offsets[int(number)] for number in numbers) for numbers in frames]
    )
    reference = baseline + correction

    result = fit_atomic_energy_offsets(frames, reference, baseline)

    assert result.rank == 3
    assert result.rms_after < 1.0e-12
    assert result.rms_after < result.rms_before
    assert result.as_dict() == pytest.approx(true_offsets)
    np.testing.assert_allclose(result.residual, 0.0, atol=1.0e-12)


def test_training_force_contraction_matches_feature_finite_difference() -> None:
    """Feature Jacobians produce the negative coordinate energy derivative."""

    torch.manual_seed(23)
    model = DeepXTBDPA4Model(2, 3, hidden_dim=10).double()
    natom = 2
    geometry = torch.randn(natom, 2, dtype=torch.float64)
    electronic = torch.randn(natom, 3, dtype=torch.float64)
    geometry_jacobian = torch.randn(natom, 3, natom, 2, dtype=torch.float64)
    electronic_jacobian = torch.randn(natom, 3, natom, 3, dtype=torch.float64)
    frame = TrainingFrame(
        atomic_numbers=np.array([1, 1]),
        geometry_features=geometry.numpy(),
        electronic_features=electronic.numpy(),
        condition=ChargeSpinCondition(multiplicity=1),
        energy=0.0,
        forces=np.zeros((natom, 3)),
        geometry_jacobian=geometry_jacobian.numpy(),
        electronic_jacobian=electronic_jacobian.numpy(),
    )
    batch = collate_training_frames([frame])
    predicted_energy, predicted_force = predict_energy_force(model, batch)
    assert predicted_force is not None
    step = 1.0e-6
    expected_force = torch.zeros_like(predicted_force)
    for atom in range(natom):
        for axis in range(3):
            geo_plus = geometry + step * geometry_jacobian[atom, axis]
            geo_minus = geometry - step * geometry_jacobian[atom, axis]
            elec_plus = electronic + step * electronic_jacobian[atom, axis]
            elec_minus = electronic - step * electronic_jacobian[atom, axis]
            energy_plus = model.forward_from_features(
                geo_plus[None],
                elec_plus[None],
                torch.tensor([[1, 1]]),
                ChargeSpinCondition(),
            )
            energy_minus = model.forward_from_features(
                geo_minus[None],
                elec_minus[None],
                torch.tensor([[1, 1]]),
                ChargeSpinCondition(),
            )
            expected_force[0, atom, axis] = -(
                energy_plus - energy_minus
            ) / (2.0 * step)
    torch.testing.assert_close(
        predicted_energy,
        model.forward_from_features(
            geometry[None],
            electronic[None],
            torch.tensor([[1, 1]]),
            ChargeSpinCondition(),
        ),
    )
    torch.testing.assert_close(
        predicted_force, expected_force, atol=1.0e-7, rtol=1.0e-6
    )


def test_dataset_builder_writes_reference_minus_baseline_frames(tmp_path) -> None:
    """Dataset construction keeps charge/spin metadata and correction signs."""

    class ConstantBackend:
        def __init__(self, energy: float, force: float) -> None:
            self.energy = energy
            self.force = force

        def singlepoint(self, structure: StructureInput) -> BackendResult:
            return BackendResult(
                energy=self.energy,
                forces=np.full_like(structure.positions, self.force),
            )

    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=3,
    )

    def features(
        value: StructureInput, _baseline: BackendResult
    ) -> FeatureSet:
        natom = value.atomic_numbers.size
        return FeatureSet(
            geometry_features=np.ones((natom, 2)),
            electronic_features=np.ones((natom, 3)),
            electronic_jacobian=np.zeros((natom, 3, natom, 3)),
        )

    frame = build_training_frame(
        structure,
        baseline_backend=ConstantBackend(-1.0, 0.1),
        reference_backend=ConstantBackend(-0.25, 0.4),
        feature_builder=features,
    )
    assert frame.condition == ChargeSpinCondition(multiplicity=3)
    assert frame.energy == 0.75
    np.testing.assert_allclose(frame.forces, 0.3)

    paths = build_and_write_dataset(
        [structure],
        baseline_backend=ConstantBackend(-1.0, 0.1),
        reference_backend=ConstantBackend(-0.25, 0.4),
        feature_builder=features,
        output_dir=tmp_path / "dataset",
    )
    assert len(paths) == 1 and paths[0].name == "frame-000000.npz"
    assert paths[0].is_file()


def test_dataset_builder_rejects_diagnostic_scc_result() -> None:
    class DiagnosticBackend:
        def singlepoint(self, structure: StructureInput) -> BackendResult:
            return BackendResult(
                energy=-1.0,
                forces=np.zeros_like(structure.positions),
                metadata={
                    "scc_validation": "diagnostic-only",
                    "scc_valid": False,
                    "scc_iterations": 12,
                    "scc_max_iterations": 12,
                    "charge_tolerance": 2.0e-6,
                    "energy_tolerance": 3.0e-8,
                    "scc_validation_error": "scc_converged=False",
                },
            )

    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )
    with pytest.raises(SCCValidationError, match="baseline"):
        build_training_frame(
            structure,
            baseline_backend=DiagnosticBackend(),
            reference_backend=DiagnosticBackend(),
            feature_builder=lambda *_: None,
        )


def _training_update_fixture(
    *, target_energy: float = 1.0
) -> tuple[DeepXTBDPA4Model, TrainingBatch]:
    """Build a small feature batch with a deterministic trainable path."""

    torch.manual_seed(20260915)
    model = DeepXTBDPA4Model(2, 2, hidden_dim=4).double()
    frame = TrainingFrame(
        atomic_numbers=np.array([1, 1]),
        geometry_features=np.array([[0.2, -0.1], [0.3, 0.4]]),
        electronic_features=np.array([[0.5, 0.1], [-0.2, 0.6]]),
        condition=ChargeSpinCondition(),
        energy=target_energy,
    )
    return model, collate_training_frames([frame])


def _assert_optimizer_state_unchanged(
    optimizer: torch.optim.Optimizer, before: dict[str, object]
) -> None:
    """Compare optimizer state tensors and scalar configuration exactly."""

    after = optimizer.state_dict()
    assert after["param_groups"] == before["param_groups"]
    before_state = before["state"]
    after_state = after["state"]
    assert before_state.keys() == after_state.keys()
    for key, values in before_state.items():
        current = after_state[key]
        assert current.keys() == values.keys()
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(current[name], value)
            else:
                assert current[name] == value


@pytest.mark.parametrize("optimizer_kind", ["sgd", "adam"])
@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_checked_update_rejects_nonfinite_loss_without_state_mutation(
    optimizer_kind: str, nonfinite: float,
) -> None:
    """A non-finite loss cannot initialize or advance an optimizer."""

    model, batch = _training_update_fixture()
    if optimizer_kind == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-2, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-2)
    train_step(model, batch, optimizer, force_weight=0.0)
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    batch.energies.fill_(nonfinite)

    with pytest.raises(FloatingPointError, match="non-finite loss"):
        train_step(model, batch, optimizer, force_weight=0.0)

    for parameter, before in zip(model.parameters(), parameters_before, strict=True):
        torch.testing.assert_close(parameter, before)
    _assert_optimizer_state_unchanged(optimizer, optimizer_before)


@pytest.mark.parametrize("optimizer_kind", ["sgd", "adam"])
@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_checked_update_rejects_bad_gradient_without_state_mutation(
    optimizer_kind: str, nonfinite: float,
) -> None:
    """One invalid active gradient blocks the whole optimizer update."""

    model, batch = _training_update_fixture(target_energy=2.0)
    if optimizer_kind == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-2, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-2)
    train_step(model, batch, optimizer, force_weight=0.0)
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    parameter = model.fitting.layers[4].bias
    hook = parameter.register_hook(
        lambda gradient: torch.full_like(gradient, nonfinite)
    )
    try:
        with pytest.raises(FloatingPointError, match="fitting.layers.4.bias"):
            train_step(model, batch, optimizer, force_weight=0.0)
    finally:
        hook.remove()

    for current, before in zip(model.parameters(), parameters_before, strict=True):
        torch.testing.assert_close(current, before)
    _assert_optimizer_state_unchanged(optimizer, optimizer_before)


def test_checked_update_allows_frozen_and_unused_parameters() -> None:
    """Frozen branches and genuinely unused trainable parameters are explicit."""

    model, batch = _training_update_fixture(target_energy=100.0)
    model.unused_parameter = torch.nn.Parameter(torch.tensor(3.0, dtype=torch.float64))
    for parameter in model.geometry_encoder.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    frozen_before = [
        parameter.detach().clone() for parameter in model.geometry_encoder.parameters()
    ]
    unused_before = model.unused_parameter.detach().clone()
    active_before = model.fitting.layers[4].bias.detach().clone()

    metrics = train_step(model, batch, optimizer, force_weight=0.0)

    assert np.isfinite(metrics["total_loss"])
    for parameter, before in zip(
        model.geometry_encoder.parameters(), frozen_before, strict=True
    ):
        torch.testing.assert_close(parameter, before)
    torch.testing.assert_close(model.unused_parameter, unused_before)
    assert model.unused_parameter.grad is None
    assert not torch.equal(model.fitting.layers[4].bias, active_before)


def test_checked_update_rejects_all_zero_objective_weights() -> None:
    """An optimizer step with no active objective fails before forward work."""

    model, batch = _training_update_fixture()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    with pytest.raises(ValueError, match="at least one objective weight"):
        train_step(
            model,
            batch,
            optimizer,
            energy_weight=0.0,
            force_weight=0.0,
        )
