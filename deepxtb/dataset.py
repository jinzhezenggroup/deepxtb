"""Dataset construction from baseline and reference electronic backends.

The builder deliberately does not assume a particular high-level reference
program.  A caller supplies a ``feature_builder`` that converts one structure
and its baseline result into the precomputed geometry/electronic features used
by :mod:`deepxtb.training`.  This keeps data generation independent from the
private xTBloom hook while making the correction-label convention explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .backend import (
    BackendResult,
    ElectronicBackend,
    StructureInput,
    _contextualize_scc_error,
    _require_strict_scc_metadata,
)
from .state import ChargeSpinCondition
from .training import TrainingFrame, save_training_frame


def _finite_array(value: object, *, name: str) -> np.ndarray:
    """Convert a feature array to contiguous float64 storage."""

    array = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class FeatureSet:
    """Precomputed model inputs returned by a dataset feature builder."""

    geometry_features: np.ndarray
    electronic_features: np.ndarray
    geometry_jacobian: np.ndarray | None = None
    electronic_jacobian: np.ndarray | None = None
    descriptor_id: str | None = None

    def __post_init__(self) -> None:
        """Validate feature and optional coordinate-Jacobian dimensions."""

        geometry = _finite_array(self.geometry_features, name="geometry_features")
        electronic = _finite_array(
            self.electronic_features, name="electronic_features"
        )
        if geometry.ndim != 2 or electronic.ndim != 2:
            raise ValueError("features must have shape (natom, feature_dim)")
        if geometry.shape[0] != electronic.shape[0] or geometry.shape[0] == 0:
            raise ValueError(
                "geometry and electronic features must share a nonzero natom"
            )

        def validate_jacobian(
            value: np.ndarray | None, feature_dim: int, name: str
        ) -> np.ndarray | None:
            if value is None:
                return None
            jacobian = _finite_array(value, name=name)
            expected = (geometry.shape[0], 3, geometry.shape[0], feature_dim)
            if jacobian.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
            return jacobian

        geometry_jacobian = validate_jacobian(
            self.geometry_jacobian, geometry.shape[1], "geometry_jacobian"
        )
        electronic_jacobian = validate_jacobian(
            self.electronic_jacobian, electronic.shape[1], "electronic_jacobian"
        )
        descriptor_id = self.descriptor_id
        if descriptor_id is not None and (
            not isinstance(descriptor_id, str) or not descriptor_id
        ):
            raise ValueError("descriptor_id must be a non-empty string or None")
        object.__setattr__(self, "geometry_features", geometry)
        object.__setattr__(self, "electronic_features", electronic)
        object.__setattr__(self, "geometry_jacobian", geometry_jacobian)
        object.__setattr__(self, "electronic_jacobian", electronic_jacobian)
        object.__setattr__(self, "descriptor_id", descriptor_id)


FeatureBuilder = Callable[[StructureInput, BackendResult], FeatureSet]


@dataclass(frozen=True)
class AtomicEnergyOffsetFit:
    """Least-squares elemental energy offsets for reference corrections.

    The fitted model is ``delta_energy ~= A @ offsets`` where ``A`` contains
    per-frame elemental atom counts and ``delta_energy`` is
    ``reference_energy - baseline_energy``.  ``offsets`` are ordered by
    :attr:`atomic_numbers`; this makes the result safe to apply to models with
    sparse atomic-number tables (for example rows 1, 6, and 8 only).
    """

    atomic_numbers: np.ndarray
    offsets: np.ndarray
    fitted_correction: np.ndarray
    residual: np.ndarray
    rms_before: float
    rms_after: float
    rank: int

    def __post_init__(self) -> None:
        """Validate and normalize arrays returned by ``lstsq``."""

        numbers = np.ascontiguousarray(self.atomic_numbers, dtype=np.int64)
        offsets = np.ascontiguousarray(self.offsets, dtype=np.float64)
        fitted = np.ascontiguousarray(self.fitted_correction, dtype=np.float64)
        residual = np.ascontiguousarray(self.residual, dtype=np.float64)
        if numbers.ndim != 1 or offsets.shape != numbers.shape:
            raise ValueError(
                "atomic_numbers and offsets must share shape (n_elements,)"
            )
        if fitted.ndim != 1 or residual.shape != fitted.shape:
            raise ValueError(
                "fitted_correction and residual must share shape (n_frames,)"
            )
        if numbers.size == 0 or fitted.size == 0:
            raise ValueError("an offset fit must contain elements and frames")
        if np.any(numbers <= 0) or np.any(np.diff(numbers) <= 0):
            raise ValueError(
                "atomic_numbers must be strictly increasing positive integers"
            )
        for name, value in (
            ("offsets", offsets),
            ("fitted_correction", fitted),
            ("residual", residual),
        ):
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
        if not np.isfinite(self.rms_before) or not np.isfinite(self.rms_after):
            raise ValueError("RMS diagnostics must be finite")
        if int(self.rank) < 0 or int(self.rank) > numbers.size:
            raise ValueError("rank is outside the fitted matrix dimensions")
        object.__setattr__(self, "atomic_numbers", numbers)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "fitted_correction", fitted)
        object.__setattr__(self, "residual", residual)
        object.__setattr__(self, "rms_before", float(self.rms_before))
        object.__setattr__(self, "rms_after", float(self.rms_after))
        object.__setattr__(self, "rank", int(self.rank))

    def as_dict(self) -> dict[int, float]:
        """Return a convenient ``atomic number -> offset`` mapping."""

        return {
            int(atomic_number): float(offset)
            for atomic_number, offset in zip(
                self.atomic_numbers, self.offsets, strict=True
            )
        }


def fit_atomic_energy_offsets(
    atomic_numbers_per_frame: Sequence[Sequence[int] | np.ndarray],
    reference_energies: Sequence[float] | np.ndarray,
    baseline_energies: Sequence[float] | np.ndarray,
    *,
    elements: Sequence[int] | np.ndarray | None = None,
) -> AtomicEnergyOffsetFit:
    """Fit elemental energy zeroes by ordinary linear least squares.

    Parameters
    ----------
    atomic_numbers_per_frame
        Ragged atomic-number arrays, one array per molecular frame.
    reference_energies, baseline_energies
        Total energies in one common unit.  The fitted target is their
        difference, so the helper is independent of eV/Hartree choice.
    elements
        Optional strictly increasing element list.  By default all elements
        present in the frames are included in sorted order.

    Notes
    -----
    No intercept is added: an intercept would be indistinguishable from a
    composition-independent model constant and would make the zero-point
    convention ambiguous.  ``numpy.linalg.lstsq`` returns the minimum-norm
    solution for rank-deficient composition sets, while ``rank`` exposes that
    identifiability diagnostic to callers.
    """

    frames = list(atomic_numbers_per_frame)
    if not frames:
        raise ValueError("atomic_numbers_per_frame must contain at least one frame")
    reference = np.asarray(reference_energies, dtype=np.float64)
    baseline = np.asarray(baseline_energies, dtype=np.float64)
    if reference.ndim != 1 or baseline.shape != reference.shape:
        raise ValueError(
            "reference_energies and baseline_energies must have shape (n_frames,)"
        )
    if reference.shape[0] != len(frames):
        raise ValueError(
            "energy arrays must contain one value per atomic-number frame"
        )
    if not np.isfinite(reference).all() or not np.isfinite(baseline).all():
        raise ValueError("reference_energies and baseline_energies must be finite")

    normalized_frames: list[np.ndarray] = []
    present: set[int] = set()
    for index, value in enumerate(frames):
        numbers = np.asarray(value)
        if numbers.ndim != 1 or numbers.size == 0:
            raise ValueError(
                f"atomic-number frame {index} must be a nonempty 1-D array"
            )
        if not np.issubdtype(numbers.dtype, np.integer):
            if not np.equal(numbers, np.rint(numbers)).all():
                raise ValueError(f"atomic-number frame {index} must contain integers")
        numbers = np.ascontiguousarray(numbers, dtype=np.int64)
        if np.any(numbers <= 0):
            raise ValueError(
                f"atomic-number frame {index} contains a non-positive value"
            )
        normalized_frames.append(numbers)
        present.update(int(number) for number in numbers)

    if elements is None:
        fitted_elements = np.asarray(sorted(present), dtype=np.int64)
    else:
        fitted_elements = np.asarray(elements)
        if fitted_elements.ndim != 1 or fitted_elements.size == 0:
            raise ValueError("elements must be a nonempty 1-D sequence")
        if not np.issubdtype(fitted_elements.dtype, np.integer):
            if not np.equal(fitted_elements, np.rint(fitted_elements)).all():
                raise ValueError("elements must contain integers")
        fitted_elements = np.ascontiguousarray(fitted_elements, dtype=np.int64)
        if np.any(fitted_elements <= 0) or np.any(np.diff(fitted_elements) <= 0):
            raise ValueError("elements must be strictly increasing positive integers")
        missing = sorted(present.difference(int(value) for value in fitted_elements))
        if missing:
            raise ValueError(
                "elements do not cover atomic numbers present in frames: "
                f"{missing}"
            )

    design = np.zeros((len(normalized_frames), fitted_elements.size), dtype=np.float64)
    for row, numbers in enumerate(normalized_frames):
        design[row] = np.count_nonzero(
            numbers[:, None] == fitted_elements[None, :], axis=0
        )
    delta = np.ascontiguousarray(reference - baseline, dtype=np.float64)
    offsets, _, rank, _ = np.linalg.lstsq(design, delta, rcond=None)
    fitted = design @ offsets
    residual = delta - fitted
    return AtomicEnergyOffsetFit(
        atomic_numbers=fitted_elements,
        offsets=offsets,
        fitted_correction=fitted,
        residual=residual,
        rms_before=float(np.sqrt(np.mean(delta * delta))),
        rms_after=float(np.sqrt(np.mean(residual * residual))),
        rank=int(rank),
    )


def build_training_frame(
    structure: StructureInput,
    *,
    baseline_backend: ElectronicBackend,
    reference_backend: ElectronicBackend,
    feature_builder: FeatureBuilder,
) -> TrainingFrame:
    """Run two backends and construct one ``reference - baseline`` frame.

    The baseline result is passed to ``feature_builder`` because projected
    density descriptors and their Jacobians are normally generated from the
    converged baseline wavefunction.  Reference and baseline force arrays must
    have identical ``(natom, 3)`` shapes; no implicit unit conversion is
    attempted here.
    """

    if not isinstance(structure, StructureInput):
        raise TypeError("structure must be a StructureInput")
    if not callable(feature_builder):
        raise TypeError("feature_builder must be callable")
    baseline = baseline_backend.singlepoint(structure)
    _require_strict_scc_metadata(
        baseline.metadata,
        member="baseline",
        consumer="strict SCC dataset construction",
    )
    reference = reference_backend.singlepoint(structure)
    _require_strict_scc_metadata(
        reference.metadata,
        member="reference",
        consumer="strict SCC dataset construction",
    )
    if baseline.forces.shape != reference.forces.shape:
        raise ValueError(
            "baseline and reference forces must have identical shapes; "
            f"got {baseline.forces.shape} and {reference.forces.shape}"
        )
    features = feature_builder(structure, baseline)
    if not isinstance(features, FeatureSet):
        raise TypeError("feature_builder must return a FeatureSet")
    return TrainingFrame(
        atomic_numbers=structure.atomic_numbers,
        geometry_features=features.geometry_features,
        electronic_features=features.electronic_features,
        condition=ChargeSpinCondition(
            charge=structure.charge, multiplicity=structure.multiplicity
        ),
        energy=reference.energy - baseline.energy,
        forces=reference.forces - baseline.forces,
        geometry_jacobian=features.geometry_jacobian,
        electronic_jacobian=features.electronic_jacobian,
        descriptor_id=features.descriptor_id,
    )


def build_training_frames(
    structures: Sequence[StructureInput],
    *,
    baseline_backend: ElectronicBackend,
    reference_backend: ElectronicBackend,
    feature_builder: FeatureBuilder,
) -> list[TrainingFrame]:
    """Build correction frames while preserving input order and states."""

    if not structures:
        raise ValueError("structures must contain at least one member")
    frames: list[TrainingFrame] = []
    for index, structure in enumerate(structures):
        try:
            frame = build_training_frame(
                structure,
                baseline_backend=baseline_backend,
                reference_backend=reference_backend,
                feature_builder=feature_builder,
            )
        except Exception as error:
            raise _contextualize_scc_error(
                error, f"batch member {index}"
            ) from error
        frames.append(frame)
    return frames


def write_training_frames(
    frames: Sequence[TrainingFrame],
    output_dir: str | Path,
    *,
    prefix: str = "frame",
    overwrite: bool = False,
) -> list[Path]:
    """Write frames as numbered safe ``.npz`` files and return their paths."""

    if not frames:
        raise ValueError("frames must contain at least one member")
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("prefix must be a nonempty filename component")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, frame in enumerate(frames):
        path = directory / f"{prefix}-{index:06d}.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"refusing to overwrite existing training frame: {path}"
            )
        save_training_frame(frame, path)
        paths.append(path)
    return paths


def build_and_write_dataset(
    structures: Sequence[StructureInput],
    *,
    baseline_backend: ElectronicBackend,
    reference_backend: ElectronicBackend,
    feature_builder: FeatureBuilder,
    output_dir: str | Path,
    prefix: str = "frame",
    overwrite: bool = False,
) -> list[Path]:
    """Build correction frames and write them to a numbered directory."""

    frames = build_training_frames(
        structures,
        baseline_backend=baseline_backend,
        reference_backend=reference_backend,
        feature_builder=feature_builder,
    )
    return write_training_frames(
        frames, output_dir, prefix=prefix, overwrite=overwrite
    )
