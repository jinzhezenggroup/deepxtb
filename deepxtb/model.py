"""DPA4-inspired differentiable DeepXTB correction model.

This module deliberately implements the stable model boundary first.  The
production SeZM geometry backbone from DeepMD-kit can later replace
``geometry_features`` without changing the electronic branch or SCC potential
contract.  The electronic features remain ordinary differentiable tensors so
their density derivative is available for the strict SC callback.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from .descriptor import PDMDescriptor, PDMDescriptorConfig, make_charge_spin_descriptor
from .state import ChargeSpinCondition


class _MLP(nn.Module):
    """Small configurable MLP used by geometry/electronic/fitting branches."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1 or output_dim < 1:
            raise ValueError("MLP dimensions must be positive")
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the MLP on the final tensor dimension."""

        return self.layers(value)


@dataclass(frozen=True)
class CorrectionResult:
    """NN correction and density potentials for one batched evaluation."""

    energy: torch.Tensor
    descriptor: PDMDescriptor
    potential_charge: torch.Tensor
    potential_spin: torch.Tensor

    @property
    def potential_alpha(self) -> torch.Tensor:
        """Return the AO potential for the alpha density channel.

        The descriptor uses ``D_charge = D_alpha + D_beta`` and
        ``D_spin = D_alpha - D_beta``.  Applying the chain rule gives
        ``dE/dD_alpha = dE/dD_charge + dE/dD_spin``.  The property keeps this
        conversion next to the differentiable result so native SCC bridges do
        not have to duplicate (or accidentally invert) the convention.
        """

        return self.potential_charge + self.potential_spin

    @property
    def potential_beta(self) -> torch.Tensor:
        """Return the AO potential for the beta density channel."""

        return self.potential_charge - self.potential_spin


class DeepXTBDPA4Model(nn.Module):
    """DPA4-style scalar fitting head with a differentiable PDM branch.

    Parameters
    ----------
    geometry_dim
        Width of the scalar per-atom representation emitted by the future
        DPA4/SeZM geometry backbone.  The current implementation accepts those
        features directly, which keeps model tests independent of DeepMD-kit.
    electronic_dim
        Width of the fused charge+spin projected-density descriptor.
    hidden_dim
        Shared per-atom feature width.
    max_atomic_number
        Number of rows in the element embedding/table.  Atomic numbers are
        used directly as indices, so row zero is reserved and 118 is valid.

    Notes
    -----
    The energy is a sum of per-atom correction energies.  The charge/spin
    condition enters through a FiLM-like scale/shift before fitting.  In the
    strict SCC path the caller must use :meth:`correction_from_density`, not
    detached ``aparam`` tensors, so ``dE/dD`` remains available.
    """

    def __init__(
        self,
        geometry_dim: int,
        electronic_dim: int,
        *,
        hidden_dim: int = 128,
        max_atomic_number: int = 118,
        output_scale: float = 1.0,
        fit_element_constants: bool = True,
        descriptor_config: PDMDescriptorConfig | Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        if max_atomic_number < 1:
            raise ValueError("max_atomic_number must be positive")
        if not torch.isfinite(torch.tensor(float(output_scale))):
            raise ValueError("output_scale must be finite")
        self.geometry_dim = int(geometry_dim)
        self.electronic_dim = int(electronic_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_atomic_number = int(max_atomic_number)
        self.output_scale = float(output_scale)
        if descriptor_config is None:
            descriptor_config = PDMDescriptorConfig()
        elif isinstance(descriptor_config, Mapping):
            descriptor_config = PDMDescriptorConfig.from_dict(descriptor_config)
        elif not isinstance(descriptor_config, PDMDescriptorConfig):
            raise TypeError(type(descriptor_config).__name__)
        self.descriptor_config = descriptor_config

        self.geometry_encoder = _MLP(self.geometry_dim, hidden_dim, hidden_dim)
        self.electronic_encoder = _MLP(self.electronic_dim, hidden_dim, hidden_dim)
        self.type_embedding = nn.Embedding(self.max_atomic_number + 1, hidden_dim)
        self.condition_encoder = _MLP(3, hidden_dim, 2 * hidden_dim)
        self.fitting = _MLP(hidden_dim, hidden_dim, 1)
        self.element_constants = (
            nn.Parameter(torch.zeros(self.max_atomic_number + 1))
            if fit_element_constants
            else None
        )

    def checkpoint(self) -> dict[str, object]:
        """Return a self-describing checkpoint for reproducible training.

        The constructor arguments are stored alongside the state dictionary so
        a charge/spin model can be restored without relying on a separate YAML
        file.  The parameter dtype is retained because native force validation
        commonly uses double precision.
        """

        parameter = next(self.parameters())
        return {
            "format_version": 1,
            "class": type(self).__name__,
            "init_args": {
                "geometry_dim": self.geometry_dim,
                "electronic_dim": self.electronic_dim,
                "hidden_dim": self.hidden_dim,
                "max_atomic_number": self.max_atomic_number,
                "output_scale": self.output_scale,
                "fit_element_constants": self.element_constants is not None,
                "descriptor_config": self.descriptor_config.to_dict(),
            },
            "dtype": str(parameter.dtype).removeprefix("torch."),
            "state_dict": self.state_dict(),
        }

    def save(self, path: str | Path) -> None:
        """Save a self-describing model checkpoint to ``path``."""

        torch.save(self.checkpoint(), Path(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> "DeepXTBDPA4Model":
        """Load a checkpoint written by :meth:`save`."""

        load_kwargs: dict[str, object] = {"map_location": map_location}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_kwargs["weights_only"] = False
        payload = torch.load(Path(path), **load_kwargs)
        if not isinstance(payload, dict) or payload.get("format_version") != 1:
            raise ValueError("unsupported DeepXTBDPA4Model checkpoint format")
        if payload.get("class") != cls.__name__:
            raise ValueError(
                "checkpoint class does not match the requested model: "
                f"{payload.get('class')!r}"
            )
        init_args = payload.get("init_args")
        state_dict = payload.get("state_dict")
        if not isinstance(init_args, dict) or not isinstance(state_dict, dict):
            raise ValueError("checkpoint is missing init_args or state_dict")
        model = cls(**init_args)
        dtype_name = payload.get("dtype", "float32")
        if dtype_name == "float64":
            model = model.double()
        elif dtype_name != "float32":
            raise ValueError(f"unsupported model dtype in checkpoint: {dtype_name!r}")
        model.load_state_dict(state_dict)
        return model

    @staticmethod
    def _condition_tensor(
        condition: ChargeSpinCondition | torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Normalize one condition or a batch of ``[Q, uhf, channels]`` rows."""

        if isinstance(condition, ChargeSpinCondition):
            value = torch.as_tensor(condition.as_array(), device=device, dtype=dtype)
            return value.expand(batch_size, -1)
        value = torch.as_tensor(condition, device=device, dtype=dtype)
        if value.ndim == 1:
            if value.shape[0] != 3:
                raise ValueError("condition must have shape (3,) or (batch, 3)")
            value = value.expand(batch_size, -1)
        if value.shape != (batch_size, 3):
            raise ValueError(
                "condition must have shape (3,) or (batch, 3); "
                f"got {tuple(value.shape)}"
            )
        if not torch.isfinite(value).all():
            raise ValueError("condition must be finite")
        return value

    def forward_from_features(
        self,
        geometry_features: torch.Tensor,
        electronic_features: torch.Tensor,
        atom_types: torch.Tensor,
        condition: ChargeSpinCondition | torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
        descriptor_id: str | None = None,
        return_atomic: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the per-atom correction from precomputed scalar features.

        descriptor_id identifies the representation used to create
        electronic_features. Smooth-trace models require this metadata
        because a same-width legacy spectrum tensor cannot be distinguished
        from smooth-trace values by shape alone.
        """
        expected_descriptor_id = self.descriptor_config.descriptor_id
        if descriptor_id is not None and descriptor_id != expected_descriptor_id:
            raise ValueError(
                "electronic feature descriptor_id does not match the model: "
                f"expected {expected_descriptor_id!r}, got {descriptor_id!r}"
            )
        if self.descriptor_config.mode == "smooth_trace" and descriptor_id is None:
            raise ValueError(
                "smooth_trace models require descriptor_id metadata for "
                "precomputed electronic_features"
            )

        # Match caller tensors to the module's parameter device/dtype.  Using
        # ``Tensor.to`` (through ``as_tensor``) preserves autograd edges while
        # allowing a float32 data loader to evaluate a float64 model and vice
        # versa.  This is especially useful for finite-difference validation.
        parameter = next(self.parameters())
        geometry_features = torch.as_tensor(
            geometry_features, device=parameter.device, dtype=parameter.dtype
        )
        electronic_features = torch.as_tensor(
            electronic_features, device=parameter.device, dtype=parameter.dtype
        )
        atom_types = torch.as_tensor(
            atom_types, device=parameter.device, dtype=torch.long
        )
        if (
            geometry_features.ndim != 3
            or geometry_features.shape[-1] != self.geometry_dim
        ):
            raise ValueError(
                "geometry_features must have shape (batch, natom, geometry_dim); "
                f"got {tuple(geometry_features.shape)}"
            )
        if (
            electronic_features.shape[:2] != geometry_features.shape[:2]
            or electronic_features.shape[-1] != self.electronic_dim
        ):
            raise ValueError(
                "electronic_features must have shape (batch, natom, electronic_dim); "
                f"got {tuple(electronic_features.shape)}"
            )
        if atom_types.shape != geometry_features.shape[:2]:
            raise ValueError(
                "atom_types must have shape (batch, natom); "
                f"got {tuple(atom_types.shape)}"
            )
        if (atom_types < 0).any() or (atom_types > self.max_atomic_number).any():
            raise ValueError("atom_types contain an out-of-range atomic number")

        batch_size = geometry_features.shape[0]
        condition_tensor = self._condition_tensor(
            condition,
            batch_size=batch_size,
            device=geometry_features.device,
            dtype=geometry_features.dtype,
        )
        h_geo = self.geometry_encoder(geometry_features)
        h_elec = self.electronic_encoder(electronic_features)
        h = h_geo + h_elec + self.type_embedding(atom_types)
        film_scale, film_shift = self.condition_encoder(condition_tensor).chunk(
            2, dim=-1
        )
        h = h * (1.0 + film_scale[:, None, :]) + film_shift[:, None, :]
        atomic_energy = self.fitting(h).squeeze(-1) * self.output_scale
        if self.element_constants is not None:
            atomic_energy = atomic_energy + self.element_constants[atom_types]
        if atom_mask is not None:
            mask = torch.as_tensor(
                atom_mask, device=atomic_energy.device, dtype=torch.bool
            )
            if mask.shape != atomic_energy.shape:
                raise ValueError("atom_mask must have shape (batch, natom)")
            atomic_energy = atomic_energy * mask.to(dtype=atomic_energy.dtype)
        energy = atomic_energy.sum(dim=1)
        return (energy, atomic_energy) if return_atomic else energy

    def forward(
        self,
        geometry_features: torch.Tensor,
        atom_types: torch.Tensor,
        condition: ChargeSpinCondition | torch.Tensor,
        *,
        electronic_features: torch.Tensor | None = None,
        density_charge: torch.Tensor | None = None,
        density_spin: torch.Tensor | None = None,
        overlap_shells: Sequence[torch.Tensor] | None = None,
        active_ao_counts: Sequence[int] | None = None,
        atom_mask: torch.Tensor | None = None,
        descriptor_id: str | None = None,
    ) -> torch.Tensor:
        """Evaluate correction energy from features or projected density."""

        if electronic_features is None:
            if density_charge is None or overlap_shells is None:
                raise ValueError(
                    "provide electronic_features or both density_charge and "
                    "overlap_shells"
                )
            descriptor = make_charge_spin_descriptor(
                density_charge,
                overlap_shells,
                density_spin,
                config=self.descriptor_config,
                active_ao_counts=active_ao_counts,
            )
            electronic_features = descriptor.fused
            if (
                descriptor_id is not None
                and descriptor_id != descriptor.config.descriptor_id
            ):
                raise ValueError(
                    "descriptor_id does not match the generated density descriptor"
                )
            descriptor_id = descriptor.config.descriptor_id
        elif active_ao_counts is not None:
            raise ValueError("active_ao_counts applies only to density inputs")
        return self.forward_from_features(
            geometry_features,
            electronic_features,
            atom_types,
            condition,
            atom_mask=atom_mask,
            descriptor_id=descriptor_id,
        )

    def correction_from_density(
        self,
        geometry_features: torch.Tensor,
        atom_types: torch.Tensor,
        condition: ChargeSpinCondition | torch.Tensor,
        density_charge: torch.Tensor,
        overlap_shells: Sequence[torch.Tensor],
        density_spin: torch.Tensor | None = None,
        *,
        active_ao_counts: Sequence[int] | None = None,
        atom_mask: torch.Tensor | None = None,
        create_graph: bool = False,
        detach_density: bool = True,
    ) -> CorrectionResult:
        """Return correction energy and charge/spin density potentials.

        The gradients are symmetrized because xTBloom varies Hermitian density
        matrices.  ``create_graph=True`` is required when a caller will use
        the returned force/potential in a parameter-gradient training loss.
        ``detach_density=False`` preserves an upstream density graph for an
        implicit-adjoint backend; the default keeps the callback potential
        calculation independent of native storage.
        """

        parameter = next(self.parameters())
        charge_density = torch.as_tensor(
            density_charge, device=parameter.device, dtype=parameter.dtype
        )
        if not charge_density.is_floating_point():
            charge_density = charge_density.to(dtype=torch.float64)
        if detach_density:
            charge_density = charge_density.detach().requires_grad_(True)
        elif not charge_density.requires_grad:
            charge_density = charge_density.requires_grad_(True)
        if density_spin is None:
            spin_density = torch.zeros_like(charge_density, requires_grad=True)
        else:
            spin_density = torch.as_tensor(
                density_spin,
                device=charge_density.device,
                dtype=charge_density.dtype,
            )
            if detach_density:
                spin_density = spin_density.detach().requires_grad_(True)
            elif not spin_density.requires_grad:
                spin_density = spin_density.requires_grad_(True)
        descriptor = make_charge_spin_descriptor(
            charge_density,
            overlap_shells,
            spin_density,
            config=self.descriptor_config,
            active_ao_counts=active_ao_counts,
        )
        energy = self.forward(
            geometry_features,
            atom_types,
            condition,
            electronic_features=descriptor.fused,
            atom_mask=atom_mask,
            descriptor_id=descriptor.config.descriptor_id,
        )
        grad_charge, grad_spin = torch.autograd.grad(
            energy.sum(),
            (charge_density, spin_density),
            create_graph=create_graph,
            retain_graph=create_graph,
        )
        grad_charge = 0.5 * (grad_charge + grad_charge.transpose(-1, -2))
        grad_spin = 0.5 * (grad_spin + grad_spin.transpose(-1, -2))
        return CorrectionResult(
            energy=energy,
            descriptor=descriptor,
            potential_charge=grad_charge,
            potential_spin=grad_spin,
        )
