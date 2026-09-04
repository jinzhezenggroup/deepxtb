"""Backend contracts and the private xTBloom bridge boundary.

The released xTBloom Python API does not expose the private AO callback used by
the research bridge. Ordinary single-point calls therefore use the public API,
while strict DeepXTB-SC requests require an explicit local ``SCCBridge`` (for
example :class:`deepxtb.native_bridge.NativeSCCBridge`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .state import ChargeSpinCondition, validate_electronic_state


@dataclass(frozen=True)
class StructureInput:
    """One molecular input in xTBloom's atomic-unit convention."""

    atomic_numbers: np.ndarray
    positions: np.ndarray
    charge: float = 0.0
    multiplicity: int = 1

    def __post_init__(self) -> None:
        """Normalize arrays and validate geometry/electronic-state metadata."""

        numbers = np.asarray(self.atomic_numbers)
        positions = np.asarray(self.positions, dtype=np.float64)
        condition = validate_electronic_state(
            numbers,
            charge=self.charge,
            multiplicity=self.multiplicity,
        )
        if numbers.ndim != 1:
            raise ValueError("atomic_numbers must be one-dimensional")
        if positions.ndim != 2 or positions.shape != (numbers.size, 3):
            raise ValueError(
                "positions must have shape (natom, 3); "
                f"got {tuple(positions.shape)} for {numbers.size} atoms"
            )
        if not np.isfinite(positions).all():
            raise ValueError("positions must be finite")
        object.__setattr__(
            self, "atomic_numbers", np.ascontiguousarray(numbers, dtype=np.int32)
        )
        object.__setattr__(self, "positions", np.ascontiguousarray(positions))
        object.__setattr__(self, "charge", condition.charge)
        object.__setattr__(self, "multiplicity", condition.multiplicity)

    @property
    def condition(self) -> ChargeSpinCondition:
        """Return validated charge/multiplicity metadata."""

        return ChargeSpinCondition(self.charge, self.multiplicity)


@dataclass
class BackendResult:
    """Native result plus optional wavefunction data for DeepXTB-SC."""

    energy: float
    forces: np.ndarray
    charges: np.ndarray | None = None
    spin_populations: np.ndarray | None = None
    density_charge: np.ndarray | None = None
    density_spin: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize result arrays while retaining optional backend fields."""

        self.energy = float(self.energy)
        if not np.isfinite(self.energy):
            raise ValueError("energy must be finite")
        self.forces = np.ascontiguousarray(np.asarray(self.forces, dtype=np.float64))
        if self.forces.ndim != 2 or self.forces.shape[1] != 3:
            raise ValueError("forces must have shape (natom, 3)")
        if not np.isfinite(self.forces).all():
            raise ValueError("forces must be finite")
        if self.charges is not None:
            self.charges = np.ascontiguousarray(
                np.asarray(self.charges, dtype=np.float64)
            )
            if self.charges.ndim != 1 or self.charges.shape[0] != self.forces.shape[0]:
                raise ValueError("charges must have shape (natom,)")
            if not np.isfinite(self.charges).all():
                raise ValueError("charges must be finite")
        if self.spin_populations is not None:
            self.spin_populations = np.ascontiguousarray(
                np.asarray(self.spin_populations, dtype=np.float64)
            )
            if (
                self.spin_populations.ndim != 1
                or self.spin_populations.shape[0] != self.forces.shape[0]
            ):
                raise ValueError("spin_populations must have shape (natom,)")
            if not np.isfinite(self.spin_populations).all():
                raise ValueError("spin_populations must be finite")
        for name in ("density_charge", "density_spin"):
            density = getattr(self, name)
            if density is None:
                continue
            density = np.ascontiguousarray(np.asarray(density, dtype=np.float64))
            if density.ndim != 2 or density.shape[0] != density.shape[1]:
                raise ValueError(f"{name} must have shape (nao, nao)")
            if not np.isfinite(density).all():
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, density)


class ElectronicBackend(Protocol):
    """Protocol implemented by xTBloom and test backends."""

    def singlepoint(self, structure: StructureInput) -> BackendResult: ...

    def self_consistent(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
    ) -> BackendResult: ...


class SCCBridge(Protocol):
    """Private local bridge used to inject NN AO potentials into xTBloom.

    The bridge is intentionally defined in DeepXTB rather than added to the
    public xTBloom package.  A local research build may implement this
    protocol using a patched native extension while released xTBloom wheels
    remain untouched.
    """

    def self_consistent(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
        backend: "XTBloomBackend",
    ) -> BackendResult: ...

    def self_consistent_torch(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
        backend: "XTBloomBackend",
        request_forces: bool = False,
    ) -> Any: ...

    def self_consistent_torch_batch(
        self,
        structures: list[StructureInput],
        *,
        correction_model: object,
        backend: "XTBloomBackend",
        request_forces: bool = False,
    ) -> Any: ...


class XTBloomBackend:
    """Adapter for xTBloom's public single-point API.

    Density export and AO-level NN-potential injection are intentionally not
    guessed here.  They will be provided by a local DeepXTB extension to the
    xTBloom source tree; until then :meth:`self_consistent` raises a clear
    ``NotImplementedError``.
    """

    def __init__(
        self,
        method: str = "GFN2-xTB",
        *,
        backend: str = "auto",
        cpu_threads: int = 1,
        electronic_temperature: float = 0.0,
        max_scc_iterations: int = 250,
        charge_tolerance: float = 1.0e-6,
        energy_tolerance: float = 1.0e-8,
        warm_start: bool = False,
        sc_bridge: SCCBridge | None = None,
    ) -> None:
        self.method = str(method)
        self.backend = backend
        self.cpu_threads = int(cpu_threads)
        self.electronic_temperature = float(electronic_temperature)
        self.max_scc_iterations = int(max_scc_iterations)
        self.charge_tolerance = float(charge_tolerance)
        self.energy_tolerance = float(energy_tolerance)
        self.warm_start = bool(warm_start)
        self.sc_bridge = sc_bridge

    def _import_xtbloom(self):
        """Import xTBloom lazily so descriptor/model tests need no native wheel."""

        try:
            from xtbloom import Calculator
        except (ImportError, OSError) as exc:  # pragma: no cover - local native wheel
            raise RuntimeError(
                "DeepXTB requires an importable local xTBloom Python package and "
                "native library for backend calls"
            ) from exc
        return Calculator

    def singlepoint(self, structure: StructureInput) -> BackendResult:
        """Run a base xTBloom energy/force/charge calculation."""

        Calculator = self._import_xtbloom()
        condition = structure.condition
        with Calculator(
            self.method,
            structure.atomic_numbers,
            structure.positions,
            charge=condition.charge,
            multiplicity=condition.multiplicity,
            backend=self.backend,
            cpu_threads=self.cpu_threads,
            electronic_temperature=self.electronic_temperature,
            max_scc_iterations=self.max_scc_iterations,
            charge_tolerance=self.charge_tolerance,
            energy_tolerance=self.energy_tolerance,
            warm_start=self.warm_start,
        ) as calculator:
            result = calculator.singlepoint()
        return BackendResult(
            energy=result.energy,
            forces=result.forces,
            charges=result.charges,
            metadata={
                "method": self.method,
                "backend": self.backend,
                "electronic_temperature": self.electronic_temperature,
                "charge": condition.charge,
                "multiplicity": condition.multiplicity,
                "scc_iterations": result.scc_iterations,
                "scc_converged": result.scc_converged,
                "scc_status": result.scc_status,
            },
        )

    def self_consistent(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
    ) -> BackendResult:
        """Run strict DeepXTB-SC once the local xTBloom hook is available."""

        if self.sc_bridge is not None:
            return self.sc_bridge.self_consistent(
                structure,
                correction_model=correction_model,
                backend=self,
            )
        raise NotImplementedError(
            "AO-level DeepXTB-SC is not enabled yet: provide a local SCCBridge "
            "with xTBloom density export and alpha/beta Hamiltonian callbacks"
        )
