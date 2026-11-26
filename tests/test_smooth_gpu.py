"""Real-CUDA mathematical checks for the smooth active-AO representation.

These fixed-density checks do not certify native SCC or force-loss response.
The existing runtime fixture makes missing CUDA fail in required acceptance.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from deepxtb import (
    ChargeSpinCondition,
    DeepXTBDPA4Model,
    PDMDescriptorConfig,
    make_charge_spin_descriptor,
)

pytestmark = pytest.mark.native_cpu_cuda

_COUNTS = (1, 4, 4)
_ATOL = 1.0e-12
_RTOL = 1.0e-10


def _inputs():
    generator = torch.Generator().manual_seed(116)
    matrix = torch.randn(2, 9, 9, generator=generator, dtype=torch.float64)
    charge = matrix @ matrix.transpose(-1, -2) / 9.0
    matrix = torch.randn(2, 9, 9, generator=generator, dtype=torch.float64)
    spin = 0.05 * (matrix + matrix.transpose(-1, -2))
    overlap = 0.2 * torch.randn(9, 3, 4, generator=generator, dtype=torch.float64)
    # Inactive storage is deliberately nonzero: masking must own its semantics.
    overlap[:, 0, 1:] = 7.0
    geometry = torch.randn(2, 3, 2, generator=generator, dtype=torch.float64)
    atom_types = torch.tensor([[1, 6, 8], [1, 6, 8]])
    return charge, spin, overlap, geometry, atom_types


def _config():
    return PDMDescriptorConfig(
        mode="smooth_trace",
        projection_id="native-shell-active-ao-v2",
        scale=2.0,
        charge_orders=(1, 2, 3),
        spin_orders=(1, 2),
    )


def _model():
    torch.manual_seed(116)
    return DeepXTBDPA4Model(
        2, 5, hidden_dim=8, output_scale=0.1, descriptor_config=_config()
    ).double()


def _correction(model, inputs, *, create_graph=False):
    charge, spin, overlap, geometry, atom_types = inputs
    return model.correction_from_density(
        geometry,
        atom_types,
        ChargeSpinCondition(multiplicity=2),
        charge,
        [overlap],
        spin,
        active_ao_counts=_COUNTS,
        create_graph=create_graph,
    )


def _assert_close(actual, expected):
    torch.testing.assert_close(
        actual.detach().cpu(), expected.detach().cpu(), atol=_ATOL, rtol=_RTOL
    )


def test_cuda_smooth_v2_unpadded_spectral_oracle_and_padding(
    native_cuda_runtime: bool,
) -> None:
    assert native_cuda_runtime
    charge, spin, overlap, _, _ = _inputs()
    expected = []
    # Independent NumPy eigenspectra of each *unpadded* active block establish
    # normalization and the spin-even powers, not merely CPU/GPU consistency.
    for batch in range(charge.shape[0]):
        atoms = []
        for atom, count in enumerate(_COUNTS):
            block = overlap[:, atom, :count].numpy()
            charge_eigenvalues = np.linalg.eigvalsh(
                block.T @ charge[batch].numpy() @ block
            )
            spin_eigenvalues = np.linalg.eigvalsh(
                block.T @ spin[batch].numpy() @ block
            )
            atoms.append([
                *(np.mean((charge_eigenvalues / 2.0) ** k) for k in (1, 2, 3)),
                *(np.mean((spin_eigenvalues / 2.0) ** k) for k in (2, 4)),
            ])
        expected.append(atoms)
    descriptor = make_charge_spin_descriptor(
        charge.cuda(), [overlap.cuda()], spin.cuda(),
        config=_config(), active_ao_counts=_COUNTS,
    )
    assert descriptor.fused.is_cuda
    _assert_close(descriptor.fused, torch.from_numpy(np.array(expected)))
    assert descriptor.metadata["active_ao_counts"] == list(_COUNTS)
    assert descriptor.metadata["descriptor_id"] == "pdm-smooth-trace-v2"

    wider = torch.nn.functional.pad(overlap.cuda(), (0, 3), value=11.0)
    wider.requires_grad_()
    padded = make_charge_spin_descriptor(
        charge.cuda(), [wider], -spin.cuda(),
        config=_config(), active_ao_counts=_COUNTS,
    )
    _assert_close(padded.fused, descriptor.fused)
    (gradient,) = torch.autograd.grad(padded.fused.sum(), wider)
    assert gradient.is_cuda
    for atom, count in enumerate(_COUNTS):
        assert torch.count_nonzero(gradient[:, atom, count:]) == 0
        assert torch.count_nonzero(gradient[:, atom, :count]) > 0


def test_cuda_smooth_v2_matches_cpu_energy_potentials_and_parameter_derivatives(
    native_cuda_runtime: bool,
) -> None:
    assert native_cuda_runtime
    inputs = _inputs()
    cpu_model = _model()
    gpu_model = copy.deepcopy(cpu_model).cuda()
    # Deliberately pass host inputs to exercise differentiable device copies.
    cpu = _correction(cpu_model, inputs, create_graph=True)
    gpu = _correction(gpu_model, inputs, create_graph=True)
    assert gpu.energy.is_cuda
    assert gpu.potential_charge.is_cuda and gpu.potential_spin.is_cuda
    _assert_close(gpu.energy, cpu.energy)
    _assert_close(gpu.descriptor.fused, cpu.descriptor.fused)
    for name in (
        "potential_charge", "potential_spin", "potential_alpha", "potential_beta",
    ):
        _assert_close(getattr(gpu, name), getattr(cpu, name))

    for result, model in ((cpu, cpu_model), (gpu, gpu_model)):
        energy_gradients = torch.autograd.grad(
            result.energy.sum(), tuple(model.parameters()), retain_graph=True,
        )
        # This fixed-density potential derivative is a representation check;
        # it is not the full self-consistent force-loss derivative.
        potential_gradients = torch.autograd.grad(
            result.potential_charge.square().sum()
            + result.potential_spin.square().sum(),
            tuple(model.parameters()), allow_unused=True,
        )
        if model is cpu_model:
            reference_energy = energy_gradients
            reference_potential = potential_gradients
            continue
        for actual, expected in zip(energy_gradients, reference_energy, strict=True):
            assert actual.is_cuda and torch.isfinite(actual).all()
            _assert_close(actual, expected)
        for actual, expected in zip(
            potential_gradients, reference_potential, strict=True,
        ):
            assert (actual is None) == (expected is None)
            if actual is not None:
                assert actual.is_cuda and torch.isfinite(actual).all()
                _assert_close(actual, expected)


def test_cuda_smooth_v2_spin_exchange_atom_order_and_density_differences(
    native_cuda_runtime: bool,
) -> None:
    assert native_cuda_runtime
    inputs = tuple(value.cuda() for value in _inputs())
    charge, spin, overlap, geometry, atom_types = inputs
    model = _model().cuda()
    original = _correction(model, inputs)
    swapped = _correction(model, (charge, -spin, overlap, geometry, atom_types))
    _assert_close(swapped.energy, original.energy)
    _assert_close(swapped.potential_alpha, original.potential_beta)
    _assert_close(swapped.potential_beta, original.potential_alpha)
    for potential in (original.potential_charge, original.potential_spin):
        _assert_close(potential, potential.transpose(-1, -2))

    order = [2, 0, 1]
    reordered = model.correction_from_density(
        geometry[:, order], atom_types[:, order],
        ChargeSpinCondition(multiplicity=2), charge, [overlap[:, order]], spin,
        active_ao_counts=tuple(_COUNTS[index] for index in order),
    )
    _assert_close(reordered.energy, original.energy)
    _assert_close(reordered.descriptor.fused, original.descriptor.fused[:, order])
    _assert_close(reordered.potential_charge, original.potential_charge)
    _assert_close(reordered.potential_spin, original.potential_spin)

    charge_direction = torch.eye(9, device="cuda", dtype=torch.float64)[None]
    spin_direction = 0.1 * torch.ones_like(spin)
    analytic = (
        (original.potential_charge * charge_direction).sum()
        + (original.potential_spin * spin_direction).sum()
    )
    assert abs(float(analytic.detach())) > 1.0e-12
    errors = []
    # Same directional-density gate as the established CPU reference.
    for step in (1.0e-4, 3.0e-5, 1.0e-5):
        plus = _correction(model, (
            charge + step * charge_direction, spin + step * spin_direction,
            overlap, geometry, atom_types,
        ))
        minus = _correction(model, (
            charge - step * charge_direction, spin - step * spin_direction,
            overlap, geometry, atom_types,
        ))
        finite_difference = (plus.energy.sum() - minus.energy.sum()) / (2 * step)
        torch.testing.assert_close(
            finite_difference, analytic, atol=3.0e-7, rtol=3.0e-5,
        )
        errors.append(float((finite_difference - analytic).detach().abs()))
    assert errors[-1] <= max(errors[0], 5.0e-9)
