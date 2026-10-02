"""Differentiable projected-density charge/spin descriptors.

The numerical tensor operations follow the projected-density idea while
remaining independent of PySCF. The xTBloom bridge supplies overlap shells
with shape (nao, natom, shell_size) in its exact AO ordering. Keeping this
module backend-neutral lets the same descriptor run on CPU or CUDA tensors
once the native density export is available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import torch

TensorLike = torch.Tensor
DescriptorMode = Literal["spectrum", "smooth_trace"]


@dataclass(frozen=True)
class PDMDescriptorConfig:
    """Explicit projected-density representation settings.

    spectrum preserves the legacy sorted-eigenvalue descriptor. The
    smooth_trace reference mode replaces eigenvalue sorting with normalized
    traces of integer matrix powers. The latter is smooth at repeated
    eigenvalues and uses even spin powers so exchanging alpha and beta labels
    leaves the representation unchanged.

    projection_id identifies the AO/projection convention independently of
    descriptor_id. The native callback currently supports the native-shell-v1
    projection for this smooth reference mode.
    """

    mode: DescriptorMode = "spectrum"
    projection_id: str = "native-shell-v1"
    descriptor_id: str | None = None
    scale: float = 1.0
    charge_orders: tuple[int, ...] = (1, 2, 3, 4)
    spin_orders: tuple[int, ...] = (1, 2, 3, 4)

    def __post_init__(self) -> None:
        if self.mode not in {"spectrum", "smooth_trace"}:
            raise ValueError(
                "descriptor mode must be 'spectrum' or 'smooth_trace'; "
                f"got {self.mode!r}"
            )
        if not isinstance(self.projection_id, str) or not self.projection_id:
            raise ValueError("projection_id must be a non-empty string")
        canonical_descriptor_id = {
            "spectrum": "pdm-spectrum-v1",
            "smooth_trace": "pdm-smooth-trace-v1",
        }[self.mode]
        descriptor_id = self.descriptor_id
        if descriptor_id is None:
            descriptor_id = canonical_descriptor_id
            object.__setattr__(self, "descriptor_id", descriptor_id)
        elif not isinstance(descriptor_id, str) or not descriptor_id:
            raise ValueError("descriptor_id must be a non-empty string")
        elif descriptor_id != canonical_descriptor_id:
            raise ValueError(
                f"descriptor_id for mode {self.mode!r} must be "
                f"{canonical_descriptor_id!r}; got {descriptor_id!r}"
            )
        if not torch.isfinite(torch.tensor(float(self.scale))) or self.scale <= 0.0:
            raise ValueError("descriptor scale must be finite and positive")
        for name in ("charge_orders", "spin_orders"):
            raw_orders = tuple(getattr(self, name))
            if not raw_orders:
                raise ValueError(f"{name} must contain at least one order")
            normalized: list[int] = []
            for order in raw_orders:
                if isinstance(order, bool) or int(order) != order or int(order) < 1:
                    raise ValueError(f"{name} must contain positive integers")
                normalized.append(int(order))
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"{name} must not contain duplicate orders")
            object.__setattr__(self, name, tuple(normalized))

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "PDMDescriptorConfig":
        """Reconstruct a config from a JSON/checkpoint-compatible mapping."""

        if not isinstance(payload, Mapping):
            raise TypeError("descriptor config must be a mapping")
        return cls(
            mode=payload.get("mode", "spectrum"),  # type: ignore[arg-type]
            projection_id=payload.get("projection_id", "native-shell-v1"),  # type: ignore[arg-type]
            descriptor_id=payload.get("descriptor_id"),  # type: ignore[arg-type]
            scale=payload.get("scale", 1.0),  # type: ignore[arg-type]
            charge_orders=tuple(payload.get("charge_orders", (1, 2, 3, 4))),  # type: ignore[arg-type]
            spin_orders=tuple(payload.get("spin_orders", (1, 2, 3, 4))),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON/checkpoint-compatible representation."""

        return {
            "mode": self.mode,
            "projection_id": self.projection_id,
            "descriptor_id": self.descriptor_id,
            "scale": self.scale,
            "charge_orders": list(self.charge_orders),
            "spin_orders": list(self.spin_orders),
        }

    def expected_width(self, shell_sizes: Sequence[int]) -> int:
        """Return the fused feature width for the declared shell matrices."""

        sizes = tuple(int(size) for size in shell_sizes)
        if not sizes or any(size < 1 for size in sizes):
            raise ValueError("shell_sizes must contain positive integers")
        if self.mode == "smooth_trace":
            per_shell = len(self.charge_orders) + len(self.spin_orders)
            return len(sizes) * per_shell
        return 2 * sum(sizes)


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


def _normalized_trace_powers(
    matrix: TensorLike,
    orders: Sequence[int],
    *,
    scale: float,
    even: bool = False,
) -> TensorLike:
    """Return normalized traces of selected integer powers without eigensolves."""

    exponents = tuple(2 * int(order) if even else int(order) for order in orders)
    max_exponent = max(exponents)
    normalized = matrix / scale
    power = normalized
    traces: dict[int, TensorLike] = {}
    for exponent in range(1, max_exponent + 1):
        if exponent in exponents:
            traces[exponent] = torch.diagonal(
                power, dim1=-2, dim2=-1
            ).sum(dim=-1) / matrix.shape[-1]
        if exponent != max_exponent:
            power = torch.matmul(power, normalized)
    return torch.stack([traces[exponent] for exponent in exponents], dim=-1)


def _smooth_trace_features(
    projected_charge: Sequence[TensorLike],
    projected_spin: Sequence[TensorLike],
    config: PDMDescriptorConfig,
) -> tuple[TensorLike, TensorLike]:
    """Build the smooth trace charge and even-power spin branches."""

    charge = [
        _normalized_trace_powers(
            matrix, config.charge_orders, scale=config.scale
        )
        for matrix in projected_charge
    ]
    spin = [
        _normalized_trace_powers(
            matrix, config.spin_orders, scale=config.scale, even=True
        )
        for matrix in projected_spin
    ]
    return torch.cat(charge, dim=-1), torch.cat(spin, dim=-1)


@dataclass(frozen=True)
class PDMDescriptor:
    """Charge, spin, and fused invariant projected-density descriptors."""

    charge: TensorLike
    spin: TensorLike
    fused: TensorLike
    config: PDMDescriptorConfig = field(default_factory=PDMDescriptorConfig)
    shell_sizes: tuple[int, ...] = ()

    @property
    def metadata(self) -> dict[str, object]:
        """Return explicit representation metadata for callbacks and reports."""

        return {
            **self.config.to_dict(),
            "shell_sizes": list(self.shell_sizes),
            "output_width": int(self.fused.shape[-1]),
        }


def make_charge_spin_descriptor(
    density_charge: TensorLike,
    overlap_shells: Sequence[TensorLike],
    density_spin: TensorLike | None = None,
    *,
    config: PDMDescriptorConfig | None = None,
) -> PDMDescriptor:
    """Return differentiable charge/spin projected-density descriptors.

    density_charge is the spin-summed density D_alpha + D_beta. The optional
    density_spin is D_alpha - D_beta. The spin branch uses eigenvalues of
    P_spin @ P_spin so exchanging alpha and beta labels does not change the
    energy model's inputs. config.mode="smooth_trace" instead uses normalized
    traces of integer powers and never calls an eigensolver.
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

    config = PDMDescriptorConfig() if config is None else config
    if not isinstance(config, PDMDescriptorConfig):
        raise TypeError("config must be a PDMDescriptorConfig or None")
    projected_charge = projected_density(density_charge, overlap_shells)
    projected_spin = projected_density(density_spin, overlap_shells)
    shell_sizes = tuple(int(matrix.shape[-1]) for matrix in projected_charge)
    if config.mode == "smooth_trace":
        charge, spin = _smooth_trace_features(
            projected_charge, projected_spin, config
        )
    else:
        charge = _shell_eigenvalues(projected_charge)
        spin_invariants = []
        for matrix in projected_spin:
            squared = torch.matmul(matrix, matrix)
            squared = 0.5 * (squared + squared.transpose(-1, -2))
            spin_invariants.append(torch.linalg.eigvalsh(squared))
        spin = torch.cat(spin_invariants, dim=-1)
    fused = torch.cat((charge, spin), dim=-1)
    expected_width = config.expected_width(shell_sizes)
    if fused.shape[-1] != expected_width:
        raise RuntimeError(
            "descriptor implementation produced an unexpected width: "
            f"got {fused.shape[-1]}, expected {expected_width}"
        )
    return PDMDescriptor(
        charge=charge,
        spin=spin,
        fused=fused,
        config=config,
        shell_sizes=shell_sizes,
    )
