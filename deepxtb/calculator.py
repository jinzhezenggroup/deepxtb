"""High-level DeepXTB calculation boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .backend import BackendResult, ElectronicBackend, StructureInput, XTBloomBackend
from .model import DeepXTBDPA4Model


@dataclass
class DeepXTBResult:
    """Combined base/correction result returned by a future SC backend."""

    energy: float
    forces: np.ndarray
    base_energy: float | None = None
    correction_energy: float | None = None
    charges: np.ndarray | None = None
    spin_populations: np.ndarray | None = None
    metadata: dict[str, Any] | None = None


class DeepXTBCalculator:
    """DeepXTB-SC calculator facade with explicit strict-mode semantics.

    ``mode="sc"`` is the intended production path and delegates to the local
    xTBloom AO callback extension.  ``base_singlepoint`` is useful while that
    extension is developed and never adds an unvalidated correction silently.
    """

    def __init__(
        self,
        model: DeepXTBDPA4Model,
        *,
        backend: ElectronicBackend | None = None,
        mode: str = "sc",
    ) -> None:
        mode = str(mode).lower()
        if mode not in {"sc", "base"}:
            raise ValueError("mode must be 'sc' or 'base'")
        self.model = model
        self.backend = backend if backend is not None else XTBloomBackend()
        self.mode = mode

    @staticmethod
    def _structure(
        atomic_numbers: np.ndarray,
        positions: np.ndarray,
        *,
        charge: float,
        multiplicity: int,
    ) -> StructureInput:
        """Build and validate one structure input."""

        return StructureInput(
            atomic_numbers=atomic_numbers,
            positions=positions,
            charge=charge,
            multiplicity=multiplicity,
        )

    def base_singlepoint(
        self,
        atomic_numbers: np.ndarray,
        positions: np.ndarray,
        *,
        charge: float = 0.0,
        multiplicity: int = 1,
    ) -> BackendResult:
        """Run xTBloom alone for baseline and data-generation workflows."""

        structure = self._structure(
            atomic_numbers,
            positions,
            charge=charge,
            multiplicity=multiplicity,
        )
        return self.backend.singlepoint(structure)

    def singlepoint(
        self,
        atomic_numbers: np.ndarray,
        positions: np.ndarray,
        *,
        charge: float = 0.0,
        multiplicity: int = 1,
    ) -> DeepXTBResult:
        """Run the selected DeepXTB mode.

        Strict mode delegates to the configured ``SCCBridge``. Without one it
        still fails explicitly; with the research native bridge it returns the
        corrected SCC energy and the bridge's declared force mode.
        """

        structure = self._structure(
            atomic_numbers,
            positions,
            charge=charge,
            multiplicity=multiplicity,
        )
        if self.mode == "sc":
            result = self.backend.self_consistent(
                structure,
                correction_model=self.model,
            )
        else:
            result = self.backend.singlepoint(structure)
        return self._result_from_backend(result)

    @staticmethod
    def _result_from_backend(result: BackendResult) -> DeepXTBResult:
        """Preserve bridge-reported base/correction energy decomposition."""

        metadata = result.metadata
        base_energy = float(metadata.get("base_energy", result.energy))
        correction_energy = float(
            metadata.get("correction_energy", result.energy - base_energy)
        )
        return DeepXTBResult(
            energy=result.energy,
            forces=result.forces,
            base_energy=base_energy,
            correction_energy=correction_energy,
            charges=result.charges,
            spin_populations=result.spin_populations,
            metadata=metadata,
        )

    def batch_singlepoint(
        self,
        structures: Sequence[StructureInput],
    ) -> list[DeepXTBResult]:
        """Evaluate validated structures while preserving per-frame states.

        This reference implementation deliberately dispatches one structure
        at a time, so members may carry different total charges and spin
        multiplicities without padding or silently sharing state.  A future
        native bridge can override the same contract with xTBloom's ragged
        ``BatchCalculator`` for throughput.
        """

        if not structures:
            raise ValueError("structures must contain at least one member")
        outputs: list[DeepXTBResult] = []
        for structure in structures:
            if not isinstance(structure, StructureInput):
                raise TypeError("batch members must be StructureInput instances")
            if self.mode == "sc":
                result = self.backend.self_consistent(
                    structure,
                    correction_model=self.model,
                )
            else:
                result = self.backend.singlepoint(structure)
            outputs.append(self._result_from_backend(result))
        return outputs
