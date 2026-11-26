"""Training contracts for the DeepXTB correction model.

The native SCC bridge evaluates one geometry at a time, while training data
are commonly stored as padded batches.  This module keeps that boundary
explicit: a :class:`TrainingFrame` contains one precomputed frame and
:func:`collate_training_frames` pads only the atom axis.  Force labels are
correction forces (reference minus xTBloom), and the optional feature
Jacobians describe their fixed-density/precomputed coordinate derivatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np
import torch

from .backend import SCCValidationError, _require_strict_scc_metadata
from .implicit import implicit_adjoint_gradients
from .model import DeepXTBDPA4Model
from .state import ChargeSpinCondition, validate_electronic_state

if TYPE_CHECKING:
    from .backend import StructureInput, XTBloomBackend
    from .native_bridge import NativeSCCBridge


def _finite_array(value: object, *, dtype: np.dtype, name: str) -> np.ndarray:
    """Convert an array and reject non-finite values with a useful message."""

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _require_strict_scc_result(result: object) -> None:
    """Reject diagnostic-only SCC results at every training boundary."""

    metadata = getattr(result, "metadata", None)
    if isinstance(metadata, dict):
        entries = [(None, metadata)]
    elif isinstance(metadata, list):
        entries = []
        for index, item in enumerate(metadata):
            if not isinstance(item, dict):
                raise SCCValidationError(
                    "strict SCC training cannot consume malformed metadata "
                    f"for batch member {index}",
                    member=f"batch member {index}",
                )
            entries.append((index, item))
    else:
        return
    for index, entry in entries:
        if index is None:
            member = str(entry.get("member", "member 0"))
        else:
            member = f"batch member {index}"
            if entry.get("member") is not None:
                member = f"{member} ({entry['member']})"
        _require_strict_scc_metadata(
            entry, member=member, consumer="strict SCC training"
        )


def _validate_objective_weights(
    energy_weight: float,
    force_weight: float | None = None,
) -> tuple[float, float | None]:
    """Validate nonnegative weights and reject an empty objective."""

    normalized: dict[str, float] = {}
    for name, value in (
        ("energy_weight", energy_weight),
        ("force_weight", force_weight),
    ):
        if value is None:
            if name == "force_weight":
                continue
            raise ValueError(f"{name} must be finite and nonnegative")
        try:
            current = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite and nonnegative") from exc
        if not np.isfinite(current) or current < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
        normalized[name] = current
    energy = normalized["energy_weight"]
    force = normalized.get("force_weight")
    if energy == 0.0 and (force is None or force == 0.0):
        raise ValueError("at least one objective weight must be positive")
    return energy, force


def _clear_training_gradients(
    model: DeepXTBDPA4Model, optimizer: torch.optim.Optimizer
) -> None:
    """Clear stale gradients on optimizer and model-owned parameters."""

    optimizer.zero_grad(set_to_none=True)
    for parameter in model.parameters():
        parameter.grad = None


def _finite_tensor(value: torch.Tensor) -> bool:
    """Return whether all entries are finite, including sparse gradients."""

    if value.is_sparse:
        value = value.coalesce().values()
    return bool(torch.isfinite(value.detach()).all().item())


def _validate_training_loss(loss: torch.Tensor, *, context: str) -> None:
    """Reject malformed or non-finite objectives before autograd."""

    if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
        raise ValueError(f"{context}: loss must be a scalar tensor")
    if not loss.is_floating_point():
        raise TypeError(f"{context}: loss must be floating-point")
    if not _finite_tensor(loss):
        value = loss.detach().cpu().reshape(-1)[0].item()
        raise FloatingPointError(f"{context}: non-finite loss ({value!r})")


def _checked_optimizer_step(
    model: DeepXTBDPA4Model,
    optimizer: torch.optim.Optimizer,
    loss: torch.Tensor,
    *,
    context: str,
    parameter_gradients: Sequence[torch.Tensor | None] | None = None,
) -> None:
    """Backpropagate, validate active gradients, and then update parameters.

    Frozen parameters and trainable parameters unused by the active objective
    are allowed.  At least one trainable parameter must receive a gradient.
    """

    _validate_training_loss(loss, context=context)
    named_parameters = tuple(model.named_parameters())
    if parameter_gradients is None:
        if not loss.requires_grad:
            raise RuntimeError(
                f"{context}: loss has no autograd path to trainable parameters"
            )
        loss.backward()
    else:
        supplied = tuple(parameter_gradients)
        if len(supplied) != len(named_parameters):
            raise RuntimeError(
                f"{context}: implicit gradient count does not match model "
                f"({len(supplied)} != {len(named_parameters)})"
            )
        for (name, parameter), gradient in zip(
            named_parameters, supplied, strict=True
        ):
            if parameter.requires_grad and gradient is not None:
                if not isinstance(gradient, torch.Tensor):
                    raise TypeError(
                        f"{context}: gradient for parameter {name!r} must be a tensor"
                    )
                if gradient.shape != parameter.shape:
                    raise RuntimeError(
                        f"{context}: gradient shape for parameter {name!r} does "
                        "not match parameter shape "
                        f"({tuple(gradient.shape)} != {tuple(parameter.shape)})"
                    )
                parameter.grad = gradient.detach().clone()

    active = 0
    unused: list[str] = []
    frozen: list[str] = []
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            frozen.append(name)
            continue
        if parameter.grad is None:
            unused.append(name)
            continue
        active += 1
        if not _finite_tensor(parameter.grad):
            value = loss.detach().cpu().reshape(-1)[0].item()
            raise FloatingPointError(
                f"{context}: non-finite gradient for parameter {name!r}; "
                f"loss={value!r}"
            )
    if active == 0:
        raise RuntimeError(
            f"{context}: no active trainable parameter gradients "
            f"(unused={', '.join(unused) or 'none'}; "
            f"frozen={', '.join(frozen) or 'none'})"
        )
    optimizer.step()


def _require_effective_objective(
    energy_weight: float,
    force_weight: float,
    *,
    has_force_labels: bool,
) -> None:
    """Reject a positive force weight when no force labels are available."""

    if energy_weight == 0.0 and force_weight > 0.0 and not has_force_labels:
        raise ValueError(
            "force_weight > 0 requires force labels when energy_weight is zero"
        )


def _scc_context(structure: "StructureInput", *, prefix: str) -> str:
    """Render frame metadata for SCC training failure diagnostics."""

    return (
        f"{prefix} (natom={structure.atomic_numbers.size}, "
        f"charge={structure.charge:g}, multiplicity={structure.multiplicity})"
    )


def _scc_batch_context(structures: Sequence["StructureInput"]) -> str:
    """Render ragged-batch metadata for SCC training failure diagnostics."""

    members = ", ".join(
        f"natom={item.atomic_numbers.size},Q={item.charge:g},M={item.multiplicity}"
        for item in structures
    )
    return f"SCC training batch (batch_size={len(structures)}; {members})"


@dataclass(frozen=True)
class TrainingFrame:
    """One supervised DeepXTB correction frame.

    ``energy`` and ``forces`` are expected to be correction labels, normally
    ``reference - xTBloom``.  A feature Jacobian has layout
    ``(derivative_atom, xyz, feature_atom, feature)`` and is optional for each
    branch.  ``descriptor_id`` records the representation used for
    ``electronic_features``; smooth-trace models require the canonical identity
    when consuming a precomputed frame. Supplying only the electronic Jacobian
    reproduces the frozen projected-density force contraction used by the
    DeepATB data workflow.
    """

    atomic_numbers: np.ndarray
    geometry_features: np.ndarray
    electronic_features: np.ndarray
    condition: ChargeSpinCondition
    energy: float
    forces: np.ndarray | None = None
    geometry_jacobian: np.ndarray | None = None
    electronic_jacobian: np.ndarray | None = None
    descriptor_id: str | None = None

    def __post_init__(self) -> None:
        """Validate one frame without changing its public array contract."""

        if not isinstance(self.condition, ChargeSpinCondition):
            raise TypeError("condition must be a ChargeSpinCondition")
        numbers = np.asarray(self.atomic_numbers)
        validate_electronic_state(
            numbers,
            charge=self.condition.charge,
            multiplicity=self.condition.multiplicity,
        )
        if numbers.ndim != 1:
            raise ValueError("atomic_numbers must have shape (natom,)")
        numbers = np.ascontiguousarray(numbers, dtype=np.int64)
        geometry = _finite_array(
            self.geometry_features, dtype=np.float64, name="geometry_features"
        )
        electronic = _finite_array(
            self.electronic_features, dtype=np.float64, name="electronic_features"
        )
        natom = numbers.size
        if geometry.ndim != 2 or geometry.shape[0] != natom:
            raise ValueError("geometry_features must have shape (natom, geometry_dim)")
        if electronic.ndim != 2 or electronic.shape[0] != natom:
            raise ValueError(
                "electronic_features must have shape (natom, electronic_dim)"
            )
        energy = float(self.energy)
        if not np.isfinite(energy):
            raise ValueError("energy must be finite")
        descriptor_id = self.descriptor_id
        if descriptor_id is not None and (
            not isinstance(descriptor_id, str) or not descriptor_id
        ):
            raise ValueError("descriptor_id must be a non-empty string or None")

        forces = None
        if self.forces is not None:
            forces = _finite_array(self.forces, dtype=np.float64, name="forces")
            if forces.shape != (natom, 3):
                raise ValueError("forces must have shape (natom, 3)")

        def validate_jacobian(
            value: np.ndarray | None, feature_dim: int, name: str
        ) -> np.ndarray | None:
            if value is None:
                return None
            jacobian = _finite_array(value, dtype=np.float64, name=name)
            expected = (natom, 3, natom, feature_dim)
            if jacobian.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
            return jacobian

        geometry_jacobian = validate_jacobian(
            self.geometry_jacobian, geometry.shape[1], "geometry_jacobian"
        )
        electronic_jacobian = validate_jacobian(
            self.electronic_jacobian, electronic.shape[1], "electronic_jacobian"
        )
        object.__setattr__(self, "atomic_numbers", numbers)
        object.__setattr__(self, "geometry_features", geometry)
        object.__setattr__(self, "electronic_features", electronic)
        object.__setattr__(self, "energy", energy)
        object.__setattr__(self, "descriptor_id", descriptor_id)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "geometry_jacobian", geometry_jacobian)
        object.__setattr__(self, "electronic_jacobian", electronic_jacobian)


@dataclass
class TrainingBatch:
    """Padded tensors produced by :func:`collate_training_frames`."""

    geometry_features: torch.Tensor
    electronic_features: torch.Tensor
    atom_types: torch.Tensor
    condition: torch.Tensor
    atom_mask: torch.Tensor
    energies: torch.Tensor
    forces: torch.Tensor | None = None
    geometry_jacobian: torch.Tensor | None = None
    electronic_jacobian: torch.Tensor | None = None
    descriptor_id: str | None = None

    def to(
        self, device: torch.device | str, *, dtype: torch.dtype | None = None
    ) -> "TrainingBatch":
        """Move floating tensors to ``device`` while preserving masks/types."""

        floating = {"dtype": dtype} if dtype is not None else {}
        return TrainingBatch(
            geometry_features=self.geometry_features.to(device=device, **floating),
            electronic_features=self.electronic_features.to(device=device, **floating),
            atom_types=self.atom_types.to(device=device),
            condition=self.condition.to(device=device, **floating),
            atom_mask=self.atom_mask.to(device=device),
            energies=self.energies.to(device=device, **floating),
            forces=None
            if self.forces is None
            else self.forces.to(device=device, **floating),
            geometry_jacobian=None
            if self.geometry_jacobian is None
            else self.geometry_jacobian.to(device=device, **floating),
            electronic_jacobian=None
            if self.electronic_jacobian is None
            else self.electronic_jacobian.to(device=device, **floating),
            descriptor_id=self.descriptor_id,
        )


def collate_training_frames(frames: Sequence[TrainingFrame]) -> TrainingBatch:
    """Pad variable-size frames into one atom-masked training batch."""

    if not frames:
        raise ValueError("frames must contain at least one TrainingFrame")
    geometry_dim = frames[0].geometry_features.shape[1]
    electronic_dim = frames[0].electronic_features.shape[1]
    if any(frame.geometry_features.shape[1] != geometry_dim for frame in frames):
        raise ValueError("all frames must share geometry_dim")
    if any(frame.electronic_features.shape[1] != electronic_dim for frame in frames):
        raise ValueError("all frames must share electronic_dim")
    descriptor_ids = {frame.descriptor_id for frame in frames}
    if len(descriptor_ids) != 1:
        raise ValueError("all frames must share one descriptor_id or all be untagged")
    descriptor_id = next(iter(descriptor_ids))
    has_forces = frames[0].forces is not None
    if any((frame.forces is not None) != has_forces for frame in frames):
        raise ValueError("either all frames or no frames must provide force labels")
    has_geometry_jacobian = any(
        frame.geometry_jacobian is not None for frame in frames
    )
    has_electronic_jacobian = any(
        frame.electronic_jacobian is not None for frame in frames
    )

    batch_size = len(frames)
    max_atoms = max(frame.atomic_numbers.size for frame in frames)
    geometry = np.zeros((batch_size, max_atoms, geometry_dim), dtype=np.float64)
    electronic = np.zeros((batch_size, max_atoms, electronic_dim), dtype=np.float64)
    atom_types = np.zeros((batch_size, max_atoms), dtype=np.int64)
    condition = np.zeros((batch_size, 3), dtype=np.float64)
    atom_mask = np.zeros((batch_size, max_atoms), dtype=bool)
    energies = np.empty(batch_size, dtype=np.float64)
    forces = (
        np.zeros((batch_size, max_atoms, 3), dtype=np.float64)
        if has_forces
        else None
    )
    geometry_jacobian = (
        np.zeros((batch_size, max_atoms, 3, max_atoms, geometry_dim), dtype=np.float64)
        if has_forces and has_geometry_jacobian
        else None
    )
    electronic_jacobian = (
        np.zeros(
            (batch_size, max_atoms, 3, max_atoms, electronic_dim), dtype=np.float64
        )
        if has_forces and has_electronic_jacobian
        else None
    )

    for index, frame in enumerate(frames):
        atoms = frame.atomic_numbers.size
        geometry[index, :atoms] = frame.geometry_features
        electronic[index, :atoms] = frame.electronic_features
        atom_types[index, :atoms] = frame.atomic_numbers
        condition[index] = frame.condition.as_array()
        atom_mask[index, :atoms] = True
        energies[index] = frame.energy
        if has_forces:
            assert forces is not None
            forces[index, :atoms] = frame.forces
            if frame.geometry_jacobian is not None:
                assert geometry_jacobian is not None
                geometry_jacobian[index, :atoms, :, :atoms] = frame.geometry_jacobian
            if frame.electronic_jacobian is not None:
                assert electronic_jacobian is not None
                electronic_jacobian[index, :atoms, :, :atoms] = (
                    frame.electronic_jacobian
                )

    return TrainingBatch(
        geometry_features=torch.from_numpy(geometry),
        electronic_features=torch.from_numpy(electronic),
        atom_types=torch.from_numpy(atom_types),
        condition=torch.from_numpy(condition),
        atom_mask=torch.from_numpy(atom_mask),
        energies=torch.from_numpy(energies),
        forces=None if forces is None else torch.from_numpy(forces),
        geometry_jacobian=None
        if geometry_jacobian is None
        else torch.from_numpy(geometry_jacobian),
        electronic_jacobian=None
        if electronic_jacobian is None
        else torch.from_numpy(electronic_jacobian),
        descriptor_id=descriptor_id,
    )


def save_training_frame(frame: TrainingFrame, path: str | Path) -> None:
    """Write one validated frame using a non-pickle compressed ``.npz`` file."""

    target = Path(path)
    payload: dict[str, np.ndarray] = {
        "atomic_numbers": frame.atomic_numbers,
        "geometry_features": frame.geometry_features,
        "electronic_features": frame.electronic_features,
        "charge": np.asarray(frame.condition.charge, dtype=np.float64),
        "multiplicity": np.asarray(frame.condition.multiplicity, dtype=np.int64),
        "energy": np.asarray(frame.energy, dtype=np.float64),
    }
    for name in ("forces", "geometry_jacobian", "electronic_jacobian"):
        value = getattr(frame, name)
        if value is not None:
            payload[name] = value
    if frame.descriptor_id is not None:
        payload["descriptor_id"] = np.asarray(frame.descriptor_id)
    np.savez_compressed(target, **payload)


def load_training_frame(path: str | Path) -> TrainingFrame:
    """Load and validate one frame written by :func:`save_training_frame`.

    ``allow_pickle=False`` is intentional: training data should contain only
    numeric arrays and must not execute arbitrary serialized Python objects.
    """

    source = Path(path)
    with np.load(source, allow_pickle=False) as data:
        required = {
            "atomic_numbers",
            "geometry_features",
            "electronic_features",
            "charge",
            "multiplicity",
            "energy",
        }
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"training frame is missing fields: {', '.join(missing)}")
        optional = {
            name: data[name]
            for name in ("forces", "geometry_jacobian", "electronic_jacobian")
            if name in data.files
        }
        descriptor_id = None
        if "descriptor_id" in data.files:
            value = data["descriptor_id"]
            if value.ndim != 0:
                raise ValueError("descriptor_id must be a scalar string")
            descriptor_id = str(value.item())
        return TrainingFrame(
            atomic_numbers=data["atomic_numbers"],
            geometry_features=data["geometry_features"],
            electronic_features=data["electronic_features"],
            condition=ChargeSpinCondition(
                charge=float(data["charge"]),
                multiplicity=int(data["multiplicity"]),
            ),
            energy=float(data["energy"]),
            descriptor_id=descriptor_id,
            **optional,
        )


def load_training_frames(paths: Sequence[str | Path]) -> list[TrainingFrame]:
    """Load a nonempty sequence of numeric ``.npz`` training frames."""

    if not paths:
        raise ValueError("paths must contain at least one frame")
    return [load_training_frame(path) for path in paths]


def predict_energy_force(
    model: DeepXTBDPA4Model,
    batch: TrainingBatch,
    *,
    create_graph: bool = False,
    compute_force: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Predict correction energy and, when requested, force from features."""

    parameter = next(model.parameters())
    data = batch.to(parameter.device, dtype=parameter.dtype)
    geometry = data.geometry_features.detach()
    electronic = data.electronic_features.detach()
    needs_force = compute_force and (
        data.geometry_jacobian is not None or data.electronic_jacobian is not None
    )
    if needs_force:
        geometry = geometry.detach().requires_grad_(True)
        electronic = electronic.detach().requires_grad_(True)
    energy = model.forward_from_features(
        geometry,
        electronic,
        data.atom_types,
        data.condition,
        atom_mask=data.atom_mask,
        descriptor_id=data.descriptor_id,
    )
    if not needs_force:
        return energy, None
    grad_geometry, grad_electronic = torch.autograd.grad(
        energy.sum(),
        (geometry, electronic),
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    force = torch.zeros(
        (*energy.shape, data.geometry_features.shape[1], 3),
        device=energy.device,
        dtype=energy.dtype,
    )
    if data.geometry_jacobian is not None and grad_geometry is not None:
        force = force - torch.einsum(
            "bdxag,bag->bdx", data.geometry_jacobian, grad_geometry
        )
    if data.electronic_jacobian is not None and grad_electronic is not None:
        force = force - torch.einsum(
            "bdxap,bap->bdx", data.electronic_jacobian, grad_electronic
        )
    force = force * data.atom_mask[..., None].to(dtype=force.dtype)
    return energy, force


def correction_loss(
    model: DeepXTBDPA4Model,
    batch: TrainingBatch,
    *,
    energy_weight: float = 1.0,
    force_weight: float = 0.1,
    create_graph: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return weighted energy/force MSE and detached diagnostic components."""

    energy_weight, force_weight = _validate_objective_weights(
        energy_weight, force_weight
    )
    assert force_weight is not None
    parameter = next(model.parameters())
    data = batch.to(parameter.device, dtype=parameter.dtype)
    force_active = data.forces is not None and force_weight > 0.0
    _require_effective_objective(
        energy_weight,
        force_weight,
        has_force_labels=data.forces is not None,
    )
    energy, predicted_force = predict_energy_force(
        model,
        batch,
        create_graph=create_graph and force_active,
        compute_force=force_active,
    )
    if energy_weight > 0.0:
        energy_loss = torch.mean((energy - data.energies) ** 2)
        total = energy_weight * energy_loss
    else:
        energy_loss = torch.mean((energy.detach() - data.energies) ** 2)
        total = energy.new_zeros(())
    force_loss = energy.new_zeros(())
    if force_active:
        assert data.forces is not None
        if predicted_force is None:
            raise ValueError("force labels require at least one feature Jacobian")
        mask = data.atom_mask[..., None].to(dtype=energy.dtype)
        squared = (predicted_force - data.forces) ** 2 * mask
        force_loss = squared.sum() / torch.clamp(mask.sum() * 3.0, min=1.0)
        total = total + force_weight * force_loss
    diagnostics = {
        "energy_loss": energy_loss.detach(),
        "force_loss": force_loss.detach(),
        "total_loss": total.detach(),
    }
    return total, diagnostics


def train_step(
    model: DeepXTBDPA4Model,
    batch: TrainingBatch,
    optimizer: torch.optim.Optimizer,
    *,
    energy_weight: float = 1.0,
    force_weight: float = 0.1,
) -> dict[str, float]:
    """Run one checked optimizer step and return scalar diagnostics."""

    _clear_training_gradients(model, optimizer)
    energy_weight, force_weight = _validate_objective_weights(
        energy_weight, force_weight
    )
    assert force_weight is not None
    loss, diagnostics = correction_loss(
        model,
        batch,
        energy_weight=energy_weight,
        force_weight=force_weight,
        create_graph=batch.forces is not None and force_weight > 0.0,
    )
    _checked_optimizer_step(
        model,
        optimizer,
        loss,
        context=f"feature training batch (batch_size={batch.energies.shape[0]})",
    )
    return {name: float(value.cpu()) for name, value in diagnostics.items()}


def scc_train_step(
    model: DeepXTBDPA4Model,
    bridge: "NativeSCCBridge",
    structure: "StructureInput",
    target_energy: float,
    optimizer: torch.optim.Optimizer,
    *,
    target_forces: np.ndarray | None = None,
    energy_weight: float = 1.0,
    force_weight: float = 0.1,
    backend: "XTBloomBackend | None" = None,
) -> dict[str, float]:
    """Train on one complete, real-time self-consistent SCC calculation.

    Unlike :func:`train_step`, this routine does not consume precomputed
    descriptors.  The native xTBloom SCC loop calls the NN for every density
    iterate, injects ``dE_NN/dD`` into the alpha/beta Hamiltonians, and returns
    a differentiable energy surrogate for the converged corrected energy.
    ``target_energy`` and ``target_forces`` are high-level *total* reference
    values, not ``xTBloom`` correction labels. CPU force training differentiates
    complete-SCC central differences in both forward modes. Selecting
    ``force_mode="native"`` preserves the native analytic forward force while
    using the difference graph for its parameter derivative.

    Parameters
    ----------
    model, bridge, structure
        The model used to construct ``bridge`` and one validated structure.
    target_energy
        Reference total energy in the same atomic-unit convention as the
        native backend.
    optimizer
        PyTorch optimizer whose parameter set contains ``model``.
    target_forces
        Optional reference total forces with shape ``(natom, 3)``.  A force
        request is made only when ``force_weight`` is positive.
    backend
        Optional :class:`XTBloomBackend` carrying caller configuration.  When
        omitted, a minimal adapter pointing at ``bridge`` is created.
    """

    from .backend import StructureInput

    if not isinstance(model, DeepXTBDPA4Model):
        raise TypeError("model must be a DeepXTBDPA4Model")
    if not isinstance(structure, StructureInput):
        raise TypeError("structure must be a StructureInput")
    _clear_training_gradients(model, optimizer)
    energy_weight, force_weight = _validate_objective_weights(
        energy_weight, force_weight
    )
    assert force_weight is not None
    if not np.isfinite(float(target_energy)):
        raise ValueError("target_energy must be finite")
    target_force_array: np.ndarray | None = None
    if target_forces is not None:
        target_force_array = _finite_array(
            target_forces, dtype=np.float64, name="target_forces"
        )
        if target_force_array.shape != (structure.atomic_numbers.size, 3):
            raise ValueError(
                "target_forces must have shape "
                f"({structure.atomic_numbers.size}, 3)"
            )
    force_active = target_force_array is not None and force_weight > 0.0
    _require_effective_objective(
        energy_weight,
        force_weight,
        has_force_labels=target_force_array is not None,
    )

    if backend is None:
        from .backend import XTBloomBackend

        backend = XTBloomBackend(sc_bridge=bridge)

    result = bridge.self_consistent_torch(
        structure,
        correction_model=model,
        backend=backend,
        request_forces=force_active,
    )
    _require_strict_scc_result(result)
    target_energy_tensor = torch.as_tensor(
        float(target_energy), device=result.energy.device, dtype=result.energy.dtype
    )
    if energy_weight > 0.0:
        energy_loss = (result.energy - target_energy_tensor).square().mean()
        total_loss = energy_weight * energy_loss
    else:
        energy_loss = (
            result.energy.detach() - target_energy_tensor
        ).square().mean()
        total_loss = result.energy.new_zeros(())
    force_loss = result.energy.new_zeros(())
    if force_active:
        if result.forces is None:
            raise RuntimeError("bridge did not return requested SCC forces")
        assert target_force_array is not None
        target_force_tensor = torch.as_tensor(
            target_force_array,
            device=result.forces.device,
            dtype=result.forces.dtype,
        )
        force_loss = (result.forces - target_force_tensor).square().mean()
        total_loss = total_loss + force_weight * force_loss

    _checked_optimizer_step(
        model,
        optimizer,
        total_loss,
        context=_scc_context(structure, prefix="SCC training frame"),
    )
    return {
        "energy_loss": float(energy_loss.detach().cpu()),
        "force_loss": float(force_loss.detach().cpu()),
        "total_loss": float(total_loss.detach().cpu()),
        "energy": float(result.energy.detach().cpu()),
    }


def scc_train_batch_step(
    model: DeepXTBDPA4Model,
    bridge: "NativeSCCBridge",
    structures: Sequence["StructureInput"],
    target_energies: Sequence[float] | np.ndarray | torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    target_forces: Sequence[np.ndarray] | None = None,
    energy_weight: float = 1.0,
    force_weight: float = 0.1,
    backend: "XTBloomBackend | None" = None,
) -> dict[str, float]:
    """Run one checked optimizer step over a ragged real-time SCC batch."""

    from .backend import StructureInput

    if not isinstance(model, DeepXTBDPA4Model):
        raise TypeError("model must be a DeepXTBDPA4Model")
    if not structures:
        raise ValueError("structures must contain at least one member")
    if any(not isinstance(item, StructureInput) for item in structures):
        raise TypeError("all batch members must be StructureInput instances")
    _clear_training_gradients(model, optimizer)
    energy_weight, force_weight = _validate_objective_weights(
        energy_weight, force_weight
    )
    assert force_weight is not None

    target_energy_tensor = torch.as_tensor(target_energies, dtype=torch.float64)
    if (
        target_energy_tensor.ndim != 1
        or target_energy_tensor.shape[0] != len(structures)
    ):
        raise ValueError("target_energies must have shape (batch,)")
    if not torch.isfinite(target_energy_tensor).all():
        raise ValueError("target_energies must be finite")

    target_force_arrays: list[np.ndarray] | None = None
    if target_forces is not None:
        if len(target_forces) != len(structures):
            raise ValueError("target_forces must contain one array per structure")
        target_force_arrays = []
        for structure, value in zip(structures, target_forces, strict=True):
            array = _finite_array(value, dtype=np.float64, name="target_forces")
            if array.shape != (structure.atomic_numbers.size, 3):
                raise ValueError(
                    "each target force array must have shape "
                    f"({structure.atomic_numbers.size}, 3)"
                )
            target_force_arrays.append(array)
    force_active = target_force_arrays is not None and force_weight > 0.0
    _require_effective_objective(
        energy_weight,
        force_weight,
        has_force_labels=target_force_arrays is not None,
    )

    if backend is None:
        from .backend import XTBloomBackend

        backend = XTBloomBackend(sc_bridge=bridge)

    result = bridge.self_consistent_torch_batch(
        structures,
        correction_model=model,
        backend=backend,
        request_forces=force_active,
    )
    _require_strict_scc_result(result)
    target_energy = target_energy_tensor.to(
        device=result.energies.device, dtype=result.energies.dtype
    )
    if energy_weight > 0.0:
        energy_loss = (result.energies - target_energy).square().mean()
        total_loss = energy_weight * energy_loss
    else:
        energy_loss = (
            result.energies.detach() - target_energy
        ).square().mean()
        total_loss = result.energies.new_zeros(())
    force_loss = result.energies.new_zeros(())
    if force_active:
        if result.forces is None or result.atom_mask is None:
            raise RuntimeError("bridge did not return requested SCC batch forces")
        assert target_force_arrays is not None
        max_atoms = result.forces.shape[1]
        padded_target = np.zeros((len(structures), max_atoms, 3), dtype=np.float64)
        for index, array in enumerate(target_force_arrays):
            padded_target[index, : array.shape[0]] = array
        target_force = torch.as_tensor(
            padded_target, device=result.forces.device, dtype=result.forces.dtype
        )
        mask = result.atom_mask[..., None].to(dtype=result.forces.dtype)
        squared = (result.forces - target_force).square() * mask
        force_loss = squared.sum() / torch.clamp(mask.sum() * 3.0, min=1.0)
        total_loss = total_loss + force_weight * force_loss

    _checked_optimizer_step(
        model,
        optimizer,
        total_loss,
        context=_scc_batch_context(structures),
    )
    return {
        "energy_loss": float(energy_loss.detach().cpu()),
        "force_loss": float(force_loss.detach().cpu()),
        "total_loss": float(total_loss.detach().cpu()),
        "energy_mean": float(result.energies.detach().mean().cpu()),
        "batch_size": float(len(structures)),
    }


def scc_train_step_implicit(
    model: DeepXTBDPA4Model,
    bridge: "NativeSCCBridge",
    structure: "StructureInput",
    target_energy: float,
    optimizer: torch.optim.Optimizer,
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    damping: float = 0.0,
    energy_weight: float = 1.0,
    backend: "XTBloomBackend | None" = None,
    state_objective_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    """Train one SCC frame with a checked CP-SCF/implicit-adjoint update.

    The caller must supply a differentiable residual for the converged state;
    a missing native residual/Jacobian provider remains unsupported, with no
    frozen-density fallback. This helper supports an energy objective only;
    analytic force adjoints require a separate force Lagrangian.
    """

    from .backend import StructureInput, XTBloomBackend

    if not isinstance(model, DeepXTBDPA4Model):
        raise TypeError("model must be a DeepXTBDPA4Model")
    if not isinstance(structure, StructureInput):
        raise TypeError("structure must be a StructureInput")
    if not callable(residual_fn):
        raise TypeError("residual_fn must be callable")
    if state_objective_fn is None:
        raise ValueError(
            "implicit training cannot use a parameter-gradient surrogate as "
            "a state objective; supply a genuine state_objective_fn"
        )
    if not callable(state_objective_fn):
        raise TypeError("state_objective_fn must be callable")
    _clear_training_gradients(model, optimizer)
    energy_weight, force_weight = _validate_objective_weights(energy_weight, None)
    assert force_weight is None
    if not np.isfinite(float(target_energy)):
        raise ValueError("target_energy must be finite")
    if backend is None:
        backend = XTBloomBackend(sc_bridge=bridge)

    result = bridge.self_consistent_torch(
        structure,
        correction_model=model,
        backend=backend,
        request_forces=False,
    )
    _require_strict_scc_result(result)
    if result.state is None:
        raise RuntimeError(
            "the SCC bridge did not expose a differentiable converged state; "
            "implicit training requires a residual/Jacobian provider"
        )
    target = torch.as_tensor(
        float(target_energy), device=result.energy.device, dtype=result.energy.dtype
    )
    state_energy = state_objective_fn(result.state)
    if not isinstance(state_energy, torch.Tensor) or state_energy.numel() != 1:
        raise ValueError("state_objective_fn must return a scalar torch.Tensor")
    if state_energy is result.energy:
        raise ValueError("state_objective_fn returned the parameter-gradient surrogate")
    objective = energy_weight * (state_energy - target).square().mean()
    context = _scc_context(structure, prefix="implicit SCC training frame")
    _validate_training_loss(objective, context=context)
    parameters = tuple(model.parameters())
    trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not trainable:
        raise RuntimeError(f"{context}: model has no trainable parameters")
    adjoint_result = implicit_adjoint_gradients(
        objective,
        result.state,
        residual_fn,
        trainable,
        damping=damping,
    )
    trainable_gradients = iter(adjoint_result.parameter_gradients)
    all_gradients = tuple(
        next(trainable_gradients) if parameter.requires_grad else None
        for parameter in parameters
    )
    _checked_optimizer_step(
        model,
        optimizer,
        objective,
        context=context,
        parameter_gradients=all_gradients,
    )
    return {
        "energy_loss": float(((state_energy - target).square()).detach().cpu()),
        "total_loss": float(objective.detach().cpu()),
        "energy": float(state_energy.detach().cpu()),
        "residual_norm": float(adjoint_result.residual_norm.cpu()),
    }
