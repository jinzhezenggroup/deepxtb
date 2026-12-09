from __future__ import annotations

import numpy as np
import pytest
import torch

from deepxtb import GFN2SCCState, StructureInput
from deepxtb.initial_state_model import (
    GeometricInitialStateModel,
    LocalEquivariantInitialStateModel,
    make_initial_state_model,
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


@pytest.mark.parametrize("numbers", [np.array([2]), np.array([6, 2])])
def test_unsupported_elements_fail_closed(numbers: np.ndarray) -> None:
    structure = StructureInput(numbers, np.zeros((numbers.size, 3)))
    with pytest.raises(ValueError, match="H/C/N/O"):
        GeometricInitialStateModel()(structure)
    with pytest.raises(ValueError, match="H/C/N/O"):
        LocalEquivariantInitialStateModel()(structure)


def test_local_equivariant_preserves_o3_permutation_charge_and_traceless() -> None:
    torch.manual_seed(11)
    structure = StructureInput(
        np.array([6, 8, 1, 1]),
        np.array([
            [0.0, 0.0, 0.0],
            [2.28, 0.0, 0.0],
            [-1.1, 1.75, 0.15],
            [-1.05, -1.72, -0.22],
        ]),
    )
    model = LocalEquivariantInitialStateModel(
        hidden_dim=8, radial_centers=6, num_layers=3, cutoff=8.0
    )
    assert model.architecture == "local-equivariant-v1"
    predicted = model.predict(structure)
    assert predicted.values.dtype == np.dtype(np.float64)
    assert np.isfinite(predicted.values).all()
    charge, dipole, quadrupole = unpack(predicted.values, structure)
    assert np.sum(charge) == pytest.approx(0.0, abs=1e-14)
    traces = quadrupole[:, 0] + quadrupole[:, 2] + quadrupole[:, 5]
    np.testing.assert_allclose(traces, 0.0, atol=1e-14, rtol=0)

    # Translation invariance.
    shifted = StructureInput(
        structure.atomic_numbers, structure.positions + [3.5, -1.2, 7.0]
    )
    np.testing.assert_allclose(
        model.predict(shifted).values, predicted.values, atol=1e-12, rtol=0
    )

    def matrix(values: np.ndarray) -> np.ndarray:
        return np.stack([
            np.array([
                [v[0], v[1], v[3]],
                [v[1], v[2], v[4]],
                [v[3], v[4], v[5]],
            ])
            for v in values
        ])

    # Proper rotation (det = +1) and improper reflection (det = -1).
    theta = 0.71
    proper = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    improper = proper @ np.diag([-1.0, 1.0, 1.0])
    q_mat = matrix(quadrupole)
    for transform in (proper, improper):
        rotated = StructureInput(
            structure.atomic_numbers, structure.positions @ transform.T
        )
        r_charge, r_dipole, r_quad = unpack(model.predict(rotated).values, rotated)
        np.testing.assert_allclose(r_charge, charge, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r_dipole, dipole @ transform.T, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            matrix(r_quad), transform @ q_mat @ transform.T, atol=1e-10, rtol=0
        )

    # Atom permutation equivariance (C:2, O:2, H:1, H:1 -> [2, 0, 3, 1]).
    permutation = np.array([2, 0, 3, 1])
    permuted = StructureInput(
        structure.atomic_numbers[permutation], structure.positions[permutation]
    )
    p_charge, p_dipole, p_quad = unpack(model.predict(permuted).values, permuted)
    shell_indices = np.array([4, 0, 1, 5, 2, 3])
    np.testing.assert_allclose(p_charge, charge[shell_indices], atol=1e-12, rtol=0)
    np.testing.assert_allclose(p_dipole, dipole[permutation], atol=1e-12, rtol=0)
    np.testing.assert_allclose(p_quad, quadrupole[permutation], atol=1e-12, rtol=0)


def test_local_equivariant_cutoff_isolates_distant_fragments() -> None:
    torch.manual_seed(5)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=8, radial_centers=6, num_layers=3, cutoff=6.0
    )
    water_xyz = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.3, 1.2, 0.0]])
    near_far_a = StructureInput(
        np.array([8, 1, 1, 6, 8]),
        np.vstack([water_xyz, [[25.0, 0.0, 0.0], [27.2, 0.0, 0.0]]]),
    )
    near_far_b = StructureInput(
        np.array([8, 1, 1, 6, 8]),
        np.vstack([water_xyz, [[45.0, 10.0, -5.0], [47.2, 10.0, -5.0]]]),
    )
    _, dip_a, quad_a = unpack(model.predict(near_far_a).values, near_far_a)
    _, dip_b, quad_b = unpack(model.predict(near_far_b).values, near_far_b)
    np.testing.assert_allclose(dip_a[:3], dip_b[:3], atol=1e-13, rtol=0)
    np.testing.assert_allclose(quad_a[:3], quad_b[:3], atol=1e-13, rtol=0)


def test_local_equivariant_gradients_are_finite_at_symmetric_geometry() -> None:
    torch.manual_seed(3)
    methane = StructureInput(
        np.array([6, 1, 1, 1, 1]),
        np.array([
            [0.0, 0.0, 0.0],
            [1.19, 1.19, 1.19],
            [1.19, -1.19, -1.19],
            [-1.19, 1.19, -1.19],
            [-1.19, -1.19, 1.19],
        ]),
    )
    model = make_initial_state_model(
        "local-equivariant-v1",
        hidden_dim=8,
        radial_centers=6,
        num_layers=3,
        cutoff=8.0,
    )
    output = model(methane)
    loss = output.values.square().mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
        assert param.grad.dtype == torch.float64


def test_local_equivariant_cpu_numpy_matches_torch_fp64() -> None:
    torch.manual_seed(29)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=8, radial_centers=6, num_layers=3, cutoff=6.0
    ).eval()
    # Includes bonded neighbours, a distant fragment beyond cutoff, and isolated
    # atoms (0 neighbours within cutoff) to exercise all sparse-edge branches.
    candidates = (
        water(),
        StructureInput(
            np.array([8, 1, 1, 6, 8, 8]),
            np.array([
                [0.0, 0.0, 0.0],
                [1.4, 0.0, 0.0],
                [-0.3, 1.2, 0.0],
                [20.0, 0.0, 0.0],
                [22.3, 0.0, 0.0],
                [50.0, 10.0, 0.0],
            ]),
        ),
        StructureInput(
            np.array([6, 8]),
            np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
        ),
    )
    for structure in candidates:
        reference = model.predict(structure)
        fast64 = model.predict_cpu_numpy(structure, precision="fp64")
        fast32 = model.predict_cpu_numpy(structure, precision="fp32")
        np.testing.assert_allclose(fast64.values, reference.values, atol=1e-10, rtol=0)
        np.testing.assert_allclose(fast32.values, reference.values, atol=1e-5, rtol=0)
        assert fast64.values.dtype == np.dtype(np.float64)
        assert fast32.values.dtype == np.dtype(np.float64)
        assert np.sum(fast32.values[: fast32.shell_count]) == pytest.approx(
            0.0, abs=1e-14
        )
        assert fast64.coordinate_sha256 == reference.coordinate_sha256
    with pytest.raises(ValueError, match="precision"):
        model.predict_cpu_numpy(water(), precision="fp16")
    model.train()
    with pytest.raises(ValueError, match="eval-mode CPU FP64"):
        model.predict_cpu_numpy(water())
