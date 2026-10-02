"""Versioned structure and total-reference data interchange.

The DATA01 format keeps molecular structures and physical reference labels
separate from the legacy feature/delta training-frame format. JSON stores
provenance and scalar metadata; one numeric NPZ file stores each frame's
arrays. Loaded frames use bohr, Hartree, and Hartree/bohr internally.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .state import validate_electronic_state

REFERENCE_SCHEMA_VERSION = 1
BOHR_PER_ANGSTROM = 1.8897261254578281
HARTREE_PER_EV = 1.0 / 27.211386245988

_POSITION_UNIT_ALIASES = {
    "bohr": "bohr",
    "a.u.": "bohr",
    "au": "bohr",
    "angstrom": "angstrom",
    "ångström": "angstrom",
    "a": "angstrom",
    "å": "angstrom",
}
_ENERGY_UNIT_ALIASES = {
    "hartree": "hartree",
    "ha": "hartree",
    "au": "hartree",
    "ev": "ev",
    "electronvolt": "ev",
}
_FORCE_UNIT_ALIASES = {
    "hartree/bohr": "hartree/bohr",
    "ha/bohr": "hartree/bohr",
    "ev/angstrom": "ev/angstrom",
    "ev/a": "ev/angstrom",
    "ev/å": "ev/angstrom",
    "electronvolt/angstrom": "ev/angstrom",
}
_ALLOWED_FORCE_CONVENTIONS = {"force", "gradient"}
_TEMPERATURE_UNIT_ALIASES = {
    "kelvin": "kelvin",
    "k": "kelvin",
}


def _unit_key(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip().lower()


def _position_unit(value: object) -> str:
    key = _unit_key(value, name="position_unit")
    try:
        return _POSITION_UNIT_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            "position_unit must be one of bohr or angstrom"
        ) from exc


def _energy_unit(value: object) -> str:
    key = _unit_key(value, name="energy_unit")
    try:
        return _ENERGY_UNIT_ALIASES[key]
    except KeyError as exc:
        raise ValueError("energy_unit must be one of hartree or eV") from exc


def _force_unit(value: object) -> str:
    key = _unit_key(value, name="force_unit")
    try:
        return _FORCE_UNIT_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            "force_unit must be one of hartree/bohr or eV/angstrom"
        ) from exc


def _text(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _exact_int(value: object, *, name: str, positive: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an exact integer")
    array = np.asarray(value)
    if (
        array.ndim != 0
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be an exact integer")
    if np.issubdtype(array.dtype, np.integer):
        integer = int(array.item())
    else:
        number = array.item()
        if not np.isfinite(number) or number != np.floor(number):
            raise ValueError(f"{name} must be an exact integer")
        integer = int(number)
    if positive and integer < 1:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _json_mapping(value: Mapping[str, Any] | None, *, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    try:
        encoded = json.dumps(dict(value), allow_nan=False)
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain JSON-compatible values") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{name} must be a JSON object")
    return decoded


def _atomic_numbers(value: object) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("atomic_numbers must have shape (natom,) and be nonempty")
    if np.issubdtype(array.dtype, np.bool_) or not np.issubdtype(
        array.dtype, np.integer
    ):
        raise ValueError("atomic_numbers must contain integer values")
    numbers = np.array(array, dtype=np.int64, copy=True, order="C")
    if np.any(numbers < 1) or np.any(numbers > 118):
        raise ValueError("atomic_numbers must lie between 1 and 118")
    numbers.setflags(write=False)
    return numbers


def _real_array(value: object, *, name: str) -> np.ndarray:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be real numeric values") from exc
    if (
        not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be real numeric values")
    try:
        return np.array(raw, dtype=np.float64, copy=True, order="C")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be real numeric values") from exc


def _positions(value: object, natom: int) -> np.ndarray:
    array = _real_array(value, name="positions")
    if array.shape != (natom, 3):
        raise ValueError(f"positions must have shape ({natom}, 3)")
    if not np.isfinite(array).all():
        raise ValueError("positions must be finite")
    array.setflags(write=False)
    return array


def _scalar_float(value: object, *, name: str) -> float:
    array = np.asarray(value)
    if (
        array.ndim != 0
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        result = float(array.item())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _temperature(value: object) -> float:
    result = _scalar_float(value, name="electronic_temperature")
    if result < 0.0:
        raise ValueError("electronic_temperature must be nonnegative")
    return result


def _temperature_unit(value: object) -> str:
    key = _unit_key(value, name="electronic_temperature_unit")
    try:
        return _TEMPERATURE_UNIT_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            "electronic_temperature_unit must be kelvin"
        ) from exc


def _energy(value: object | None) -> float | None:
    if value is None:
        return None
    return _scalar_float(value, name="energy")


def _forces(value: object | None, natom: int) -> np.ndarray | None:
    if value is None:
        return None
    array = _real_array(value, name="forces")
    if array.shape != (natom, 3):
        raise ValueError(f"forces must have shape ({natom}, 3)")
    if not np.isfinite(array).all():
        raise ValueError("forces must be finite")
    array.setflags(write=False)
    return array


def _convert_positions(values: np.ndarray, unit: str) -> np.ndarray:
    if unit == "angstrom":
        return np.ascontiguousarray(values * BOHR_PER_ANGSTROM)
    return np.ascontiguousarray(values)


def _convert_energy(value: float | None, unit: str) -> float | None:
    if value is None:
        return None
    if unit == "ev":
        return value * HARTREE_PER_EV
    return value


def _convert_forces(
    values: np.ndarray | None,
    unit: str | None,
    convention: str | None,
) -> np.ndarray | None:
    if values is None:
        if unit is not None or convention is not None:
            raise ValueError(
                "force_unit and force_convention require force labels"
            )
        return None
    if unit is None:
        raise ValueError("force_unit is required when forces are present")
    if convention not in _ALLOWED_FORCE_CONVENTIONS:
        raise ValueError("force_convention must be force or gradient")
    scale = HARTREE_PER_EV / BOHR_PER_ANGSTROM if unit == "ev/angstrom" else 1.0
    result = np.ascontiguousarray(values * scale)
    if convention == "gradient":
        result = np.ascontiguousarray(-result)
    return result


@dataclass(frozen=True)
class ReferenceFrame:
    """One structure and optional total reference labels in canonical units.

    positions are bohr, energy is Hartree, and forces are Hartree/bohr.
    The source_units mapping records the units and sign convention supplied by
    the source before normalization.
    """

    frame_id: str
    group_id: str
    atomic_numbers: np.ndarray
    positions: np.ndarray
    charge: int
    multiplicity: int
    energy: float | None
    forces: np.ndarray | None
    method: str
    source: str
    source_version: str
    energy_kind: str
    electronic_temperature: float
    electronic_temperature_unit: str = "kelvin"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source_units: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frame_id = _text(self.frame_id, name="frame_id")
        group_id = _text(self.group_id, name="group_id")
        numbers = _atomic_numbers(self.atomic_numbers)
        positions = _positions(self.positions, numbers.size)
        charge = _exact_int(self.charge, name="charge")
        multiplicity = _exact_int(
            self.multiplicity, name="multiplicity", positive=True
        )
        validate_electronic_state(
            numbers, charge=charge, multiplicity=multiplicity
        )
        energy = _energy(self.energy)
        forces = _forces(self.forces, numbers.size)
        method = _text(self.method, name="method")
        source = _text(self.source, name="source")
        source_version = _text(self.source_version, name="source_version")
        energy_kind = _text(self.energy_kind, name="energy_kind").lower()
        if energy_kind != "total":
            raise ValueError(
                "DATA01 accepts total reference energies; delta/correction "
                "labels belong to the legacy training-frame format"
            )
        temperature = _temperature(self.electronic_temperature)
        temperature_unit = _temperature_unit(self.electronic_temperature_unit)
        metadata = _json_mapping(self.metadata, name="metadata")
        source_units = _json_mapping(self.source_units, name="source_units")
        if not source_units:
            source_units = {
                "positions": "bohr",
                "energy": "hartree",
                "forces": "hartree/bohr" if forces is not None else None,
                "force_convention": "force" if forces is not None else None,
                "electronic_temperature": temperature_unit,
            }
        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "group_id", group_id)
        object.__setattr__(self, "atomic_numbers", numbers)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "multiplicity", multiplicity)
        object.__setattr__(self, "energy", energy)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "source_version", source_version)
        object.__setattr__(self, "energy_kind", energy_kind)
        object.__setattr__(self, "electronic_temperature", temperature)
        object.__setattr__(self, "electronic_temperature_unit", temperature_unit)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "source_units", source_units)

    @classmethod
    def from_arrays(
        cls,
        frame_id: str,
        group_id: str,
        atomic_numbers: object,
        positions: object,
        *,
        charge: object,
        multiplicity: object,
        method: str,
        source: str,
        source_version: str,
        position_unit: str,
        electronic_temperature: object,
        electronic_temperature_unit: str = "kelvin",
        energy: object | None = None,
        energy_unit: str = "hartree",
        forces: object | None = None,
        force_unit: str | None = None,
        force_convention: str | None = None,
        energy_kind: str = "total",
        metadata: Mapping[str, Any] | None = None,
    ) -> "ReferenceFrame":
        """Normalize source arrays and construct a canonical reference frame."""

        numbers = _atomic_numbers(atomic_numbers)
        position_values = _positions(positions, numbers.size)
        normalized_position_unit = _position_unit(position_unit)
        normalized_energy_unit = _energy_unit(energy_unit)
        normalized_force_unit = (
            None if force_unit is None else _force_unit(force_unit)
        )
        normalized_convention = (
            None
            if force_convention is None
            else _text(force_convention, name="force_convention").lower()
        )
        normalized_temperature_unit = _temperature_unit(
            electronic_temperature_unit
        )
        charge_value = _exact_int(charge, name="charge")
        multiplicity_value = _exact_int(
            multiplicity, name="multiplicity", positive=True
        )
        validate_electronic_state(
            numbers, charge=charge_value, multiplicity=multiplicity_value
        )
        energy_value = _energy(energy)
        force_values = _forces(forces, numbers.size)
        canonical_forces = _convert_forces(
            force_values, normalized_force_unit, normalized_convention
        )
        source_units = {
            "positions": normalized_position_unit,
            "energy": normalized_energy_unit,
            "forces": normalized_force_unit,
            "force_convention": normalized_convention,
            "electronic_temperature": normalized_temperature_unit,
        }
        return cls(
            frame_id=frame_id,
            group_id=group_id,
            atomic_numbers=numbers,
            positions=_convert_positions(
                position_values, normalized_position_unit
            ),
            charge=charge_value,
            multiplicity=multiplicity_value,
            energy=_convert_energy(energy_value, normalized_energy_unit),
            forces=canonical_forces,
            method=method,
            source=source,
            source_version=source_version,
            energy_kind=energy_kind,
            electronic_temperature=electronic_temperature,
            electronic_temperature_unit=normalized_temperature_unit,
            metadata=metadata,
            source_units=source_units,
        )

    @property
    def has_energy(self) -> bool:
        """Whether a total reference energy label is present."""

        return self.energy is not None

    @property
    def has_forces(self) -> bool:
        """Whether force labels are present."""

        return self.forces is not None

    def as_structure_input(self):
        """Return the validated public structure object for backend dispatch."""

        from .backend import StructureInput

        return StructureInput(
            self.atomic_numbers,
            self.positions,
            charge=self.charge,
            multiplicity=self.multiplicity,
        )


@dataclass(frozen=True)
class ReferenceDataset(Sequence[ReferenceFrame]):
    """Loaded manifest and frames, retaining top-level provenance metadata."""

    frames: tuple[ReferenceFrame, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = REFERENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        frames = tuple(self.frames)
        if not frames:
            raise ValueError("reference dataset must contain at least one frame")
        if any(not isinstance(frame, ReferenceFrame) for frame in frames):
            raise TypeError("frames must contain ReferenceFrame objects")
        frame_ids = [frame.frame_id for frame in frames]
        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError("frame IDs must be unique")
        metadata = _json_mapping(self.metadata, name="metadata")
        schema_version = _exact_int(
            self.schema_version,
            name="schema_version",
            positive=True,
        )
        if schema_version != REFERENCE_SCHEMA_VERSION:
            raise ValueError("unsupported reference dataset schema version")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "schema_version", schema_version)

    def __iter__(self) -> Iterator[ReferenceFrame]:
        return iter(self.frames)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index):
        return self.frames[index]


def _manifest_units(record: Mapping[str, Any], has_forces: bool) -> tuple[
    str, str, str | None, str | None
]:
    units = record.get("units")
    if not isinstance(units, Mapping):
        raise ValueError("each record requires a units object")
    positions = _position_unit(units.get("positions"))
    energy = _energy_unit(units.get("energy"))
    force = units.get("forces")
    if has_forces:
        normalized_force = _force_unit(force)
        convention = record.get("force_convention")
        convention = _text(convention, name="force_convention").lower()
        if convention not in _ALLOWED_FORCE_CONVENTIONS:
            raise ValueError("force_convention must be force or gradient")
    else:
        normalized_force = None
        convention = None
        if force is not None or record.get("force_convention") is not None:
            raise ValueError(
                "force units/convention are present but the NPZ has no forces"
            )
    return positions, energy, normalized_force, convention


def _safe_array_path(root: Path, value: object) -> Path:
    name = _text(value, name="arrays")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("arrays must be a relative path inside the manifest directory")
    root = root.resolve()
    candidate = root / relative
    try:
        path = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"reference array file does not exist: {candidate}"
        ) from exc
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "arrays must resolve to a file inside the manifest directory"
        ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"reference array file does not exist: {path}")
    return path


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    legacy = {
        "geometry_features",
        "electronic_features",
        "geometry_jacobian",
        "electronic_jacobian",
        "condition",
        "delta_energy",
    }
    allowed = {"atomic_numbers", "positions", "energy", "forces"}
    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        if names & legacy:
            raise ValueError(
                f"{path} is a legacy feature/delta frame; use "
                "load_training_frame instead"
            )
        unknown = names - allowed
        if unknown:
            raise ValueError(
                f"{path} contains unsupported non-schema arrays: "
                f"{sorted(unknown)}"
            )
        if not {"atomic_numbers", "positions"} <= names:
            raise ValueError(
                f"{path} must contain numeric atomic_numbers and positions arrays"
            )
        return {name: np.array(data[name], copy=True) for name in data.files}


def save_reference_dataset(
    frames: Sequence[ReferenceFrame] | ReferenceDataset,
    output: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write canonical frames and a versioned JSON manifest.

    output may be a directory, in which case manifest.json is created, or an
    explicit JSON manifest path. Existing files are never overwritten unless
    overwrite=True.
    """

    inherited_metadata = (
        frames.metadata if isinstance(frames, ReferenceDataset) else None
    )
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("frames must contain at least one member")
    if any(not isinstance(frame, ReferenceFrame) for frame in frame_list):
        raise TypeError("frames must contain ReferenceFrame objects")
    ids = [frame.frame_id for frame in frame_list]
    if len(set(ids)) != len(ids):
        raise ValueError("frame IDs must be unique")
    manifest_metadata = _json_mapping(
        inherited_metadata if metadata is None else metadata,
        name="metadata",
    )
    validated_frame_mappings: list[
        tuple[dict[str, Any], dict[str, Any]]
    ] = []
    for frame in frame_list:
        validated_frame_mappings.append(
            (
                _json_mapping(
                    frame.metadata,
                    name=f"metadata for frame {frame.frame_id}",
                ),
                _json_mapping(
                    frame.source_units,
                    name=f"source_units for frame {frame.frame_id}",
                ),
            )
        )
    target = Path(output)
    manifest_path = (
        target if target.suffix.lower() == ".json" else target / "manifest.json"
    )
    directory = manifest_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite manifest: {manifest_path}")
    entries: list[dict[str, Any]] = []
    for index, frame in enumerate(frame_list):
        frame_metadata, frame_source_units = validated_frame_mappings[index]
        array_name = f"frame-{index:06d}.npz"
        array_path = directory / array_name
        if array_path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite frame: {array_path}")
        arrays: dict[str, np.ndarray] = {
            "atomic_numbers": frame.atomic_numbers,
            "positions": frame.positions,
        }
        if frame.energy is not None:
            arrays["energy"] = np.asarray(frame.energy, dtype=np.float64)
        if frame.forces is not None:
            arrays["forces"] = frame.forces
        np.savez_compressed(array_path, **arrays)
        units: dict[str, str] = {
            "positions": "bohr",
            "energy": "hartree",
        }
        if frame.forces is not None:
            units["forces"] = "hartree/bohr"
        entries.append(
            {
                "frame_id": frame.frame_id,
                "group_id": frame.group_id,
                "arrays": array_name,
                "charge": frame.charge,
                "multiplicity": frame.multiplicity,
                "method": frame.method,
                "source": frame.source,
                "source_version": frame.source_version,
                "units": units,
                "force_convention": (
                    "force" if frame.forces is not None else None
                ),
                "energy_kind": frame.energy_kind,
                "electronic_temperature": frame.electronic_temperature,
                "electronic_temperature_unit": frame.electronic_temperature_unit,
                "metadata": frame_metadata,
                "source_units": frame_source_units,
            }
        )
    manifest = {
        "format": "deepxtb-reference",
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "metadata": manifest_metadata,
        "records": entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def load_reference_dataset(
    manifest: str | Path,
    *,
    require_energy: bool = False,
    require_forces: bool = False,
    expected_energy_kind: str = "total",
) -> ReferenceDataset:
    """Load and validate a DATA01 JSON manifest and numeric NPZ frames."""

    path = Path(manifest)
    if path.suffix.lower() == ".npz":
        raise ValueError(
            "DATA01 expects a JSON manifest; legacy feature/delta NPZ files "
            "must be loaded with load_training_frame"
        )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid reference manifest: {path}") from exc
    if not isinstance(document, Mapping):
        raise ValueError("reference manifest must be a JSON object")
    if document.get("format") != "deepxtb-reference":
        raise ValueError("unsupported reference manifest format")
    version = _exact_int(
        document.get("schema_version"), name="schema_version", positive=True
    )
    if version != REFERENCE_SCHEMA_VERSION:
        raise ValueError(f"unsupported reference schema version: {version}")
    records = document.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("reference manifest records must be a nonempty list")
    root = path.parent.resolve()
    seen_ids: set[str] = set()
    seen_arrays: set[str] = set()
    frames: list[ReferenceFrame] = []
    requested_kind = _text(expected_energy_kind, name="expected_energy_kind").lower()
    if requested_kind != "total":
        raise ValueError("expected_energy_kind must be total for DATA01")
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("each reference record must be a JSON object")
        frame_id = _text(record.get("frame_id"), name="frame_id")
        if frame_id in seen_ids:
            raise ValueError(f"duplicate frame_id: {frame_id}")
        seen_ids.add(frame_id)
        array_name = _text(record.get("arrays"), name="arrays")
        array_path = _safe_array_path(root, array_name)
        array_key = array_path.as_posix()
        if array_key in seen_arrays:
            raise ValueError(f"duplicate arrays entry: {array_name}")
        seen_arrays.add(array_key)
        arrays = _load_npz(array_path)
        has_forces = "forces" in arrays
        positions_unit, energy_unit, force_unit, convention = _manifest_units(
            record, has_forces
        )
        energy_kind = _text(record.get("energy_kind"), name="energy_kind").lower()
        if energy_kind != requested_kind:
            raise ValueError(
                "DATA01 requires total labels; correction/delta energy kinds "
                "are not accepted"
            )
        energy = arrays.get("energy")
        if require_energy and energy is None:
            raise ValueError(f"frame {frame_id} is missing its energy label")
        if require_forces and not has_forces:
            raise ValueError(f"frame {frame_id} is missing its force labels")
        frame = ReferenceFrame.from_arrays(
            frame_id=frame_id,
            group_id=_text(record.get("group_id"), name="group_id"),
            atomic_numbers=arrays["atomic_numbers"],
            positions=arrays["positions"],
            charge=record.get("charge"),
            multiplicity=record.get("multiplicity"),
            method=_text(record.get("method"), name="method"),
            source=_text(record.get("source"), name="source"),
            source_version=_text(
                record.get("source_version"), name="source_version"
            ),
            position_unit=positions_unit,
            electronic_temperature=record.get("electronic_temperature"),
            electronic_temperature_unit=_temperature_unit(
                record.get("electronic_temperature_unit")
            ),
            energy=None if energy is None else energy,
            energy_unit=energy_unit,
            forces=arrays.get("forces"),
            force_unit=force_unit,
            force_convention=convention,
            energy_kind=energy_kind,
            metadata=record.get("metadata"),
        )
        object.__setattr__(
            frame,
            "source_units",
            _json_mapping(record.get("source_units"), name="source_units")
            or dict(frame.source_units),
        )
        frames.append(frame)
    return ReferenceDataset(
        frames=tuple(frames),
        metadata=document.get("metadata"),
        schema_version=version,
    )


def load_reference_frames(
    manifest: str | Path,
    *,
    require_energy: bool = False,
    require_forces: bool = False,
    expected_energy_kind: str = "total",
) -> list[ReferenceFrame]:
    """Convenience list-returning wrapper around load_reference_dataset."""

    return list(
        load_reference_dataset(
            manifest,
            require_energy=require_energy,
            require_forces=require_forces,
            expected_energy_kind=expected_energy_kind,
        )
    )
