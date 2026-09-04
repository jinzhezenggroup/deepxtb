"""Small geometry features used by the standalone DeepXTB prototype.

The production model will consume a DeepMD-kit DPA4/SeZM representation.  A
deterministic radial descriptor is nevertheless useful while developing and
testing the electronic branch because it makes the Python package runnable
without a DeepMD-kit installation or a native xTBloom extension.  The helper
below is deliberately scalar and rotationally invariant; it is a reference
feature builder, not a replacement for the final equivariant backbone.
"""

from __future__ import annotations

import math

import torch


def radial_geometry_features(
    atomic_numbers: torch.Tensor,
    positions: torch.Tensor,
    *,
    cutoff: float = 6.0,
    n_radial: int = 16,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a compact DPA4-inspired local scalar representation.

    Parameters
    ----------
    atomic_numbers
        Atomic numbers with shape ``(natom,)`` or ``(batch, natom)``.
    positions
        Cartesian coordinates in bohr with shape ``(natom, 3)`` or
        ``(batch, natom, 3)``.
    cutoff
        Smooth neighbor cutoff in bohr.
    n_radial
        Number of Gaussian radial basis functions.  The output width is
        ``n_radial + 3`` (radial sums, weighted neighbor charge, inverse
        distance sum, and coordination).
    atom_mask
        Optional boolean mask for padded atoms.  Masked rows and their
        contributions are zeroed.

    Returns
    -------
    torch.Tensor
        Features with the same batching convention as the inputs: ``(natom,
        n_radial + 3)`` for unbatched input and ``(batch, natom, n_radial +
        3)`` otherwise.

    Notes
    -----
    A cosine cutoff and a Gaussian radial basis make the descriptor smooth at
    the cutoff.  The descriptor intentionally omits angular/equivariant terms;
    replacing this function with a SeZM implementation does not change the
    fitting head or SCC potential API.
    """

    numbers = torch.as_tensor(atomic_numbers)
    coords = torch.as_tensor(positions)
    if numbers.ndim == 1:
        numbers = numbers.unsqueeze(0)
        squeeze = True
    elif numbers.ndim == 2:
        squeeze = False
    else:
        raise ValueError("atomic_numbers must have shape (natom,) or (batch, natom)")
    if coords.ndim == 2:
        coords = coords.unsqueeze(0)
    elif coords.ndim != 3:
        raise ValueError("positions must have shape (natom, 3) or (batch, natom, 3)")
    if coords.shape[0] != numbers.shape[0] or coords.shape[1:] != (numbers.shape[1], 3):
        raise ValueError(
            "atomic_numbers and positions must describe the same batch and atom count"
        )
    if not coords.is_floating_point():
        coords = coords.to(dtype=torch.get_default_dtype())
    if not torch.isfinite(coords).all():
        raise ValueError("positions must be finite")
    if not torch.isfinite(numbers.to(dtype=torch.float64)).all():
        raise ValueError("atomic_numbers must be finite")
    if not torch.equal(numbers, numbers.round()):
        raise ValueError("atomic_numbers must be exact integers")
    if (numbers < 1).any() or (numbers > 118).any():
        raise ValueError("atomic_numbers must lie between 1 and 118")
    if cutoff <= 0.0 or not math.isfinite(float(cutoff)):
        raise ValueError("cutoff must be finite and positive")
    if isinstance(n_radial, bool) or int(n_radial) != n_radial or int(n_radial) < 1:
        raise ValueError("n_radial must be a positive integer")
    n_radial = int(n_radial)

    batch, natom = numbers.shape
    device, dtype = coords.device, coords.dtype
    numbers = numbers.to(device=device, dtype=dtype)
    if atom_mask is None:
        mask = torch.ones((batch, natom), device=device, dtype=torch.bool)
    else:
        mask = torch.as_tensor(atom_mask, device=device, dtype=torch.bool)
        if mask.shape != (batch, natom):
            raise ValueError("atom_mask must have shape (batch, natom)")

    delta = coords[:, :, None, :] - coords[:, None, :, :]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    off_diagonal = ~torch.eye(natom, device=device, dtype=torch.bool)[None, :, :]
    pair_mask = mask[:, :, None] & mask[:, None, :] & off_diagonal
    inside = distance < float(cutoff)
    scaled = distance / float(cutoff)
    envelope = 0.5 * (torch.cos(torch.pi * scaled) + 1.0)
    envelope = torch.where(inside, envelope, torch.zeros_like(envelope))
    weights = envelope * pair_mask.to(dtype=dtype)

    centers = torch.linspace(
        0.25 * float(cutoff),
        0.95 * float(cutoff),
        n_radial,
        device=device,
        dtype=dtype,
    )
    spacing = float(cutoff) / max(n_radial, 1)
    width = 1.0 / max(spacing * spacing, 1.0e-12)
    radial = torch.exp(-width * (distance[..., None] - centers) ** 2)
    # Neighbor nuclear charge is a light species conditioning signal; the
    # separate element embedding in the fitting head carries the central atom.
    neighbor_charge = numbers[:, None, :, None] / 118.0
    radial_sum = torch.sum(weights[..., None] * radial * neighbor_charge, dim=2)
    weighted_charge = torch.sum(weights * neighbor_charge[..., 0], dim=2, keepdim=True)
    inverse_distance = torch.sum(
        weights / torch.clamp(distance, min=1.0e-6), dim=2, keepdim=True
    )
    coordination = torch.sum(weights, dim=2, keepdim=True)
    features = torch.cat(
        (radial_sum, weighted_charge, inverse_distance, coordination), dim=-1
    )
    features = features * mask[..., None].to(dtype=dtype)
    return features[0] if squeeze else features


def radial_feature_dim(n_radial: int = 16) -> int:
    """Return the output width of :func:`radial_geometry_features`."""

    if isinstance(n_radial, bool) or int(n_radial) != n_radial or int(n_radial) < 1:
        raise ValueError("n_radial must be a positive integer")
    return int(n_radial) + 3
