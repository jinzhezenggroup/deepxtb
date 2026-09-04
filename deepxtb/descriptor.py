"""Differentiable projected-density charge/spin descriptors.

The numerical tensor operations follow DeePaTB's projected-density idea while
remaining independent of PySCF.  The xTBloom bridge supplies overlap shells
``(nao, natom, shell_size)`` in its exact AO ordering.  Keeping this module
backend-neutral lets the same descriptor run on CPU or CUDA tensors once the
native density export is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

TensorLike = torch.Tensor


def _as_float_tensor(
    value: TensorLike, *, reference: TensorLike | None = None
) -> TensorLike:
    """Convert an input to a floating tensor without detaching autograd."""

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if reference is not None:
        return tensor.to(device=reference.device, dtype=reference.dtype)
    if not tensor.is_floating_point():
        return tensor.to(dtype=torch.float64)
    return tensor


def _validate_density(density: TensorLike, name: str) -> None:
    """Validate a batched or unbatched square density matrix."""

    if density.ndim < 2 or density.shape[-1] != density.shape[-2]:
        raise ValueError(
            f"{name} must end in a square matrix; got {tuple(density.shape)}"
        )


def projected_density(
    density: TensorLike,
    overlap_shells: Sequence[TensorLike],
) -> tuple[TensorLike, ...]:
    """Build per-atom projected density matrices shell by shell."""

    density = _as_float_tensor(density)
    _validate_density(density, "density")
    if not overlap_shells:
        raise ValueError("at least one overlap shell is required")

    projected: list[TensorLike] = []
    nao = density.shape[-1]
    atom_count: int | None = None
    for overlap in overlap_shells:
        overlap = _as_float_tensor(overlap, reference=density)
        if overlap.ndim != 3 or overlap.shape[0] != nao:
            raise ValueError(
                "overlap shell must have shape (nao, natom, shell_size); "
                f"got {tuple(overlap.shape)}"
            )
        if atom_count is None:
            atom_count = int(overlap.shape[1])
        elif int(overlap.shape[1]) != atom_count:
            raise ValueError("all overlap shells must contain the same atom count")
        matrix = torch.einsum("rap,...rs,saq->...apq", overlap, density, overlap)
        projected.append(0.5 * (matrix + matrix.transpose(-1, -2)))
    return tuple(projected)


def _shell_eigenvalues(projected: Sequence[TensorLike]) -> TensorLike:
    """Concatenate sorted symmetric eigenvalues from all projection shells."""

    return torch.cat([torch.linalg.eigvalsh(matrix) for matrix in projected], dim=-1)


@dataclass(frozen=True)
class PDMDescriptor:
    """Charge, spin, and fused invariant projected-density descriptors."""

    charge: TensorLike
    spin: TensorLike
    fused: TensorLike


def make_charge_spin_descriptor(
    density_charge: TensorLike,
    overlap_shells: Sequence[TensorLike],
    density_spin: TensorLike | None = None,
) -> PDMDescriptor:
    """Return differentiable charge/spin projected-density descriptors.

    ``density_charge`` is the spin-summed density ``D_alpha + D_beta``.  The
    optional ``density_spin`` is ``D_alpha - D_beta``.  The spin branch uses
    eigenvalues of ``P_spin @ P_spin`` so exchanging alpha and beta labels does
    not change the energy model's inputs.
    """

    density_charge = _as_float_tensor(density_charge)
    _validate_density(density_charge, "density_charge")
    if density_spin is None:
        density_spin = torch.zeros_like(density_charge)
    else:
        density_spin = _as_float_tensor(density_spin, reference=density_charge)
        _validate_density(density_spin, "density_spin")
        if density_spin.shape != density_charge.shape:
            raise ValueError("density_spin and density_charge shapes differ")

    projected_charge = projected_density(density_charge, overlap_shells)
    projected_spin = projected_density(density_spin, overlap_shells)
    charge = _shell_eigenvalues(projected_charge)

    spin_invariants = []
    for matrix in projected_spin:
        squared = torch.matmul(matrix, matrix)
        squared = 0.5 * (squared + squared.transpose(-1, -2))
        spin_invariants.append(torch.linalg.eigvalsh(squared))
    spin = torch.cat(spin_invariants, dim=-1)
    return PDMDescriptor(
        charge=charge, spin=spin, fused=torch.cat((charge, spin), dim=-1)
    )
