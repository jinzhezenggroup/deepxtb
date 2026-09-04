"""Small implicit-adjoint utilities for differentiable SCC backends.

The native xTBloom CUDA loop is not yet exposing its device residual/Jacobian
to Python.  This module nevertheless implements the exact CP-SCF/implicit
adjoint algebra needed by that future seam, and is immediately useful for
testing differentiable fixed-point SCC implementations without unrolling
every iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch


@dataclass(frozen=True)
class ImplicitAdjointResult:
    """Adjoint state and parameter gradients for one converged fixed point."""

    adjoint: torch.Tensor
    residual: torch.Tensor
    residual_norm: torch.Tensor
    parameter_gradients: tuple[torch.Tensor | None, ...]


def implicit_adjoint_gradients(
    energy: torch.Tensor,
    state: torch.Tensor,
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    parameters: Sequence[torch.Tensor],
    *,
    damping: float = 0.0,
) -> ImplicitAdjointResult:
    """Compute CP-SCF-style parameter gradients without SCC unrolling.

    ``state`` is the converged density/fixed-point variable and
    ``residual_fn(state) == 0`` is the differentiable SCC residual.  For a
    scalar objective ``energy(state, theta)``, the method solves

    ``(d residual / d state).T @ lambda = d energy / d state``

    and returns ``dE/dtheta - lambda.T @ d residual/dtheta``.  The adjoint is
    deliberately detached before the parameter contraction: this is the
    standard first-order implicit derivative and avoids accidentally asking
    PyTorch for third-order derivatives through the linear solve.  A small
    positive ``damping`` may regularize an ill-conditioned CP-SCF Jacobian.

    The residual Jacobian must be square after flattening.  This helper does
    not call xTBloom itself; a CUDA/native bridge can supply its device-side
    residual function later without changing the training algebra.
    """

    if not isinstance(energy, torch.Tensor) or energy.numel() != 1:
        raise ValueError("energy must be a scalar torch.Tensor")
    if not isinstance(state, torch.Tensor) or not state.is_floating_point():
        raise TypeError("state must be a floating-point torch.Tensor")
    if not state.requires_grad:
        raise ValueError("state must require gradients")
    if damping < 0.0 or not torch.isfinite(torch.as_tensor(damping)):
        raise ValueError("damping must be finite and nonnegative")
    parameter_tuple = tuple(parameters)
    if any(not isinstance(parameter, torch.Tensor) for parameter in parameter_tuple):
        raise TypeError("parameters must contain torch.Tensor objects")

    residual_probe = residual_fn(state)
    if not isinstance(residual_probe, torch.Tensor):
        raise TypeError("residual_fn must return a torch.Tensor")
    if residual_probe.shape != state.shape:
        raise ValueError(
            "residual_fn must return a tensor with the same shape as state; "
            f"got {tuple(residual_probe.shape)} and {tuple(state.shape)}"
        )
    if not residual_probe.is_floating_point():
        raise TypeError("residual_fn must return a floating-point tensor")

    state_size = state.numel()
    jacobian = torch.autograd.functional.jacobian(
        residual_fn, state, create_graph=False, strict=False
    ).reshape(state_size, state_size)
    if not torch.isfinite(jacobian).all():
        raise ValueError("residual Jacobian contains non-finite values")
    matrix = jacobian.transpose(0, 1)
    if damping:
        matrix = matrix + float(damping) * torch.eye(
            state_size, device=state.device, dtype=state.dtype
        )
    (state_gradient,) = torch.autograd.grad(
        energy,
        state,
        retain_graph=True,
        allow_unused=False,
    )
    rhs = state_gradient.reshape(-1).detach()
    try:
        adjoint_flat = torch.linalg.solve(matrix.detach(), rhs)
    except RuntimeError as exc:
        raise RuntimeError(
            "implicit SCC adjoint linear solve failed; increase damping or "
            "provide a nonsingular residual Jacobian"
        ) from exc
    adjoint = adjoint_flat.reshape_as(state)

    # Re-evaluate the residual after jacobian construction so the parameter
    # contraction retains a live graph even when jacobian(create_graph=False)
    # has released its temporary derivative graph.
    residual = residual_fn(state)
    contraction = torch.sum(residual * adjoint.detach())
    direct = torch.autograd.grad(
        energy,
        parameter_tuple,
        retain_graph=True,
        allow_unused=True,
    )
    residual_parameter = torch.autograd.grad(
        contraction,
        parameter_tuple,
        retain_graph=False,
        allow_unused=True,
    )
    gradients = tuple(
        None
        if direct_gradient is None and residual_gradient is None
        else (
            torch.zeros_like(parameter)
            if direct_gradient is None
            else direct_gradient
        )
        - (
            torch.zeros_like(parameter)
            if residual_gradient is None
            else residual_gradient
        )
        for parameter, direct_gradient, residual_gradient in zip(
            parameter_tuple, direct, residual_parameter, strict=True
        )
    )
    return ImplicitAdjointResult(
        adjoint=adjoint,
        residual=residual.detach(),
        residual_norm=torch.linalg.vector_norm(residual.detach()),
        parameter_gradients=gradients,
    )
