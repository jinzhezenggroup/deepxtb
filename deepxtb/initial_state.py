"""Reduced GFN2 SCC state exchanged with the xTBloom state I/O API."""

from __future__ import annotations

import hashlib
import math
from dataclasses import InitVar, dataclass, field

import numpy as np

from .backend import BackendResult, StructureInput

GFN2_SCC_STATE_VERSION = 1
_SHELLS_PER_ELEMENT = {1: 1, 6: 2, 7: 2, 8: 2}


def _shell_count(structure: StructureInput) -> int:
    if not isinstance(structure, StructureInput):
        raise TypeError("structure must be a StructureInput")
    if structure.charge != 0 or structure.multiplicity != 1:
        raise ValueError("GFN2 SCC state I/O requires a neutral singlet")
    try:
        return sum(_SHELLS_PER_ELEMENT[number] for number in structure.atomic_numbers)
    except KeyError as error:
        raise ValueError("GFN2 SCC state I/O supports only H/C/N/O") from error


def _coordinate_hash(structure: StructureInput) -> str:
    return hashlib.sha256(
        structure.positions.astype("<f8", copy=False).tobytes()
    ).hexdigest()


@dataclass(frozen=True, eq=False)
class GFN2SCCState:
    """The packed v1 shell charges, dipoles and quadrupoles for one geometry."""

    structure: InitVar[StructureInput]
    values: np.ndarray
    state_version: int = GFN2_SCC_STATE_VERSION
    atomic_numbers: np.ndarray = field(init=False, repr=False)
    coordinate_sha256: str = field(init=False)
    shell_count: int = field(init=False)

    def __post_init__(self, structure: StructureInput) -> None:
        if (
            type(self.state_version) is not int
            or self.state_version != GFN2_SCC_STATE_VERSION
        ):
            raise ValueError("unsupported reduced GFN2 state version")
        shell_count = _shell_count(structure)
        expected = shell_count + 9 * structure.atomic_numbers.size
        values = np.asarray(self.values)
        if values.shape != (expected,):
            raise ValueError(f"state values must have shape ({expected},)")
        if values.dtype.kind not in "fiu":
            raise ValueError("state values must be finite real numbers")
        with np.errstate(over="ignore", invalid="ignore"):
            values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("state values must be finite real numbers")
        try:
            charge = math.fsum(values[:shell_count])
        except OverflowError as error:
            raise ValueError("state shell charge sum overflowed") from error
        if abs(charge) > 1e-8:
            raise ValueError("state shell charges must sum to zero within 1e-8 e")

        # Immutable buffers also protect against later changes to caller arrays.
        numbers = np.frombuffer(structure.atomic_numbers.tobytes(), dtype=np.int32)
        object.__setattr__(self, "atomic_numbers", numbers)
        packed = np.frombuffer(values.tobytes(), dtype=np.float64)
        object.__setattr__(self, "values", packed)
        object.__setattr__(self, "coordinate_sha256", _coordinate_hash(structure))
        object.__setattr__(self, "shell_count", shell_count)

    def _require_geometry(self, structure: StructureInput) -> None:
        if not np.array_equal(self.atomic_numbers, structure.atomic_numbers):
            raise ValueError("initial_state atomic order differs from structure")
        if self.coordinate_sha256 != _coordinate_hash(structure):
            raise ValueError(
                "initial_state coordinates differ from the ordered structure"
            )

    @property
    def state_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.atomic_numbers.astype("<i4", copy=False).tobytes())
        digest.update(self.values.astype("<f8", copy=False).tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class GFN2SCCIOResult:
    """Strict native result, converged reduced state, and first mixer residual."""

    result: BackendResult
    state: GFN2SCCState
    first_residual_rms: float
