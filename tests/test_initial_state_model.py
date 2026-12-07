from __future__ import annotations

import numpy as np
import pytest

from deepxtb import GFN2SCCState, StructureInput
from deepxtb.initial_state_model import (
    GeometricInitialStateModel,
    GeometricInitialStateMultibodyModel,
)


def water() -> StructureInput:
    return StructureInput(
        np.array([8, 1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.3, 1.2, 0.0]]),
    )


def unpack(values: np.ndarray, structure: StructureInput):
    shells = sum(1 if int(z) == 1 else 2 for z in structure.atomic_numbers)
    return (
        values[:shells],
        values[shells : shells + 3 * len(structure.atomic_numbers)].reshape(-1, 3),
        values[shells + 3 * len(structure.atomic_numbers) :].reshape(-1, 6),
    )


def test_prediction_is_finite_constrained_and_native_compatible() -> None:
    structure = water()
    model = GeometricInitialStateModel(hidden_dim=8, radial_centers=5)
    predicted = model.predict(structure)
    assert isinstance(predicted, GFN2SCCState)
    assert predicted.values.dtype == np.dtype(np.float64)
    assert predicted.values.size == 4 + 9 * 3
    assert np.isfinite(predicted.values).all()
    assert np.sum(predicted.values[: predicted.shell_count]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="detach prediction"):
        model(structure).to_native(structure)
    shifted = StructureInput(structure.atomic_numbers, structure.positions + 0.01)
    with pytest.raises(ValueError, match="geometry differs"):
        model(structure).to_native(shifted)


def test_translation_does_not_change_the_state() -> None:
    structure = water()
    model = GeometricInitialStateModel(hidden_dim=8, radial_centers=5)
    shifted = StructureInput(
        structure.atomic_numbers, structure.positions + [4.0, -2.0, 1.5]
    )
    np.testing.assert_allclose(
        model.predict(structure).values, model.predict(shifted).values
    )


def test_rotation_transforms_vector_and_tensor_blocks() -> None:
    structure = water()
    model = GeometricInitialStateModel(hidden_dim=8, radial_centers=5)
    theta = 0.63
    rotation = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotated = StructureInput(structure.atomic_numbers, structure.positions @ rotation.T)
    original = model.predict(structure).values
    transformed = model.predict(rotated).values
    charge, dipole, quadrupole = unpack(original, structure)
    r_charge, r_dipole, r_quadrupole = unpack(transformed, rotated)
    np.testing.assert_allclose(r_charge, charge, atol=1e-12, rtol=0)
    np.testing.assert_allclose(r_dipole, dipole @ rotation.T, atol=1e-10, rtol=0)
    def matrix(values: np.ndarray) -> np.ndarray:
        return np.stack([
            np.array([
                [v[0], v[1], v[3]],
                [v[1], v[2], v[4]],
                [v[3], v[4], v[5]],
            ])
            for v in values
        ])

    q, rq = matrix(quadrupole), matrix(r_quadrupole)
    np.testing.assert_allclose(rq, rotation @ q @ rotation.T, atol=1e-10, rtol=0)


def test_atom_permutation_permutates_atom_blocks() -> None:
    structure = water()
    model = GeometricInitialStateModel(hidden_dim=8, radial_centers=5)
    permutation = np.array([2, 0, 1])
    permuted = StructureInput(
        structure.atomic_numbers[permutation], structure.positions[permutation]
    )
    charge, dipole, quadrupole = unpack(model.predict(structure).values, structure)
    p_charge, p_dipole, p_quadrupole = unpack(model.predict(permuted).values, permuted)
    # Shell order follows atom order; H has one shell and O has two.
    shell_indices = np.array([3, 0, 1, 2])
    np.testing.assert_allclose(p_charge, charge[shell_indices])
    np.testing.assert_allclose(p_dipole, dipole[permutation])
    np.testing.assert_allclose(p_quadrupole, quadrupole[permutation])


def test_multibody_model_preserves_state_invariances() -> None:
    structure = water()
    model = GeometricInitialStateMultibodyModel(hidden_dim=8, radial_centers=5)
    assert model.architecture == "multibody-v1"
    predicted = model.predict(structure)
    assert predicted.values.dtype == np.dtype(np.float64)
    assert np.isfinite(predicted.values).all()
    assert np.sum(predicted.values[: predicted.shell_count]) == pytest.approx(0.0)

    theta = 0.63
    rotation = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotated = StructureInput(
        structure.atomic_numbers, structure.positions @ rotation.T
    )
    original = predicted.values
    transformed = model.predict(rotated).values
    charge, dipole, quadrupole = unpack(original, structure)
    r_charge, r_dipole, r_quadrupole = unpack(transformed, rotated)
    np.testing.assert_allclose(r_charge, charge, atol=1e-12, rtol=0)
    np.testing.assert_allclose(r_dipole, dipole @ rotation.T, atol=1e-10, rtol=0)

    def matrix(values: np.ndarray) -> np.ndarray:
        return np.stack([
            np.array([
                [v[0], v[1], v[3]],
                [v[1], v[2], v[4]],
                [v[3], v[4], v[5]],
            ])
            for v in values
        ])

    q, rq = matrix(quadrupole), matrix(r_quadrupole)
    np.testing.assert_allclose(rq, rotation @ q @ rotation.T, atol=1e-10, rtol=0)

    permutation = np.array([2, 0, 1])
    permuted = StructureInput(
        structure.atomic_numbers[permutation], structure.positions[permutation]
    )
    p_charge, p_dipole, p_quadrupole = unpack(
        model.predict(permuted).values, permuted
    )
    shell_indices = np.array([3, 0, 1, 2])
    np.testing.assert_allclose(p_charge, charge[shell_indices])
    np.testing.assert_allclose(p_dipole, dipole[permutation])
    np.testing.assert_allclose(p_quadrupole, quadrupole[permutation])


@pytest.mark.parametrize("numbers", [np.array([2]), np.array([6, 2])])
def test_unsupported_elements_fail_closed(numbers: np.ndarray) -> None:
    structure = StructureInput(numbers, np.zeros((numbers.size, 3)))
    with pytest.raises(ValueError, match="H/C/N/O"):
        GeometricInitialStateModel()(structure)
