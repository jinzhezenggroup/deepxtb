"""Force contractions for the frozen-density pretraining path."""

from __future__ import annotations

import torch

from .model import DeepXTBDPA4Model
from .state import ChargeSpinCondition


def compute_frozen_correction_force(
    model: DeepXTBDPA4Model,
    geometry_features: torch.Tensor,
    electronic_features: torch.Tensor,
    atom_types: torch.Tensor,
    condition: ChargeSpinCondition | torch.Tensor,
    grad_vx: torch.Tensor,
    *,
    create_graph: bool = False,
    descriptor_id: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return correction energy and fixed-density coordinate force.

    ``grad_vx`` follows the DeepATB/DeePKS layout
    ``(batch, derivative_atom, xyz, descriptor_atom, descriptor)``.
    When ``create_graph=True`` the contraction remains differentiable so a
    force loss can flow into the DPA4-inspired model parameters during
    pretraining; the default avoids the extra graph for inference/diagnostics.
    """

    try:
        parameter = next(model.parameters())
        device, dtype = parameter.device, parameter.dtype
    except (AttributeError, StopIteration):
        descriptor_reference = torch.as_tensor(electronic_features)
        device, dtype = descriptor_reference.device, descriptor_reference.dtype
    descriptor = torch.as_tensor(electronic_features, device=device, dtype=dtype)
    if descriptor.ndim != 3:
        raise ValueError("electronic_features must have shape (batch, atom, feature)")
    descriptor = descriptor.detach().requires_grad_(True)
    grad_vx = torch.as_tensor(grad_vx, device=device, dtype=dtype)
    expected = (descriptor.shape[0], None, 3, descriptor.shape[1], descriptor.shape[2])
    if (
        grad_vx.ndim != 5
        or grad_vx.shape[0] != expected[0]
        or grad_vx.shape[2] != expected[2]
        or grad_vx.shape[3] != expected[3]
        or grad_vx.shape[4] != expected[4]
    ):
        raise ValueError(
            "grad_vx must have shape (batch, derivative_atom, 3, atom, feature); "
            f"got {tuple(grad_vx.shape)}"
        )
    energy = model.forward_from_features(
        geometry_features,
        descriptor,
        atom_types,
        condition,
        descriptor_id=descriptor_id,
    )
    (d_energy_d_descriptor,) = torch.autograd.grad(
        energy,
        descriptor,
        grad_outputs=torch.ones_like(energy),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    force = -torch.einsum("...bxap,...ap->...bx", grad_vx, d_energy_d_descriptor)
    return energy, force
