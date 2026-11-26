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

from .scc_settings import KELVIN_TO_HARTREE, temperature_in_hartree
from .state import ChargeSpinCondition, validate_electronic_state


class SCCValidationError(RuntimeError):
    """Raised when a strict SCC result is not valid for consumption."""

    def __init__(
        self,
        message: str,
        *,
        member: str | None = None,
        iterations: Any = None,
        max_scc_iterations: int | None = None,
        charge_tolerance: float | None = None,
        energy_tolerance: float | None = None,
    ) -> None:
        super().__init__(message)
        self.member = member
        self.iterations = iterations
        self.max_scc_iterations = max_scc_iterations
        self.charge_tolerance = charge_tolerance
        self.energy_tolerance = energy_tolerance


def _contextualize_scc_error(error: Exception, context: str) -> Exception:
    """Add solve context while preserving structured SCC diagnostics."""

    if isinstance(error, SCCValidationError):
        member = (
            f"{context} ({error.member})"
            if error.member is not None
            else context
        )
        return SCCValidationError(
            f"{context}: {error}",
            member=member,
            iterations=error.iterations,
            max_scc_iterations=error.max_scc_iterations,
            charge_tolerance=error.charge_tolerance,
            energy_tolerance=error.energy_tolerance,
        )
    return RuntimeError(f"{context}: {error}")


def _scc_value_text(value: Any) -> str:
    """Render native metadata without masking malformed buffers."""

    try:
        array = np.asarray(value)
        if array.size == 1:
            item = array.reshape(-1)[0]
            return repr(item.item() if hasattr(item, "item") else item)
        return repr(array.tolist())
    except Exception:
        return "<unavailable>"


def _scc_integer(value: Any) -> int | None:
    """Return an integral scalar or ``None`` for malformed metadata."""

    try:
        array = np.asarray(value)
        if array.size != 1:
            return None
        scalar = array.reshape(-1)[0]
        scalar = scalar.item() if hasattr(scalar, "item") else scalar
        scalar = scalar.value if hasattr(scalar, "value") else scalar
    except Exception:
        return None
    if isinstance(scalar, (bool, np.bool_)):
        return int(scalar)
    if isinstance(scalar, (int, np.integer)):
        return int(scalar)
    if isinstance(scalar, (float, np.floating)):
        if not np.isfinite(scalar) or not float(scalar).is_integer():
            return None
        return int(scalar)
    return None


def _require_strict_scc_metadata(
    metadata: Any,
    *,
    member: str,
    consumer: str = "strict SCC consumer",
) -> None:
    """Reject invalid SCC metadata at downstream consumer boundaries."""

    if not isinstance(metadata, dict):
        return
    validation = metadata.get("scc_validation")
    valid = metadata.get("scc_valid")
    status = metadata.get("scc_status")
    converged = metadata.get("scc_converged")
    valid_value = _scc_integer(valid) if valid is not None else None
    status_value = _scc_integer(status) if status is not None else None
    converged_value = (
        _scc_integer(converged) if converged is not None else None
    )
    invalid = (
        (validation is not None and validation != "strict")
        or (valid is not None and valid_value != 1)
        or (status is not None and status_value != 0)
        or (converged is not None and converged_value != 1)
    )
    if not invalid:
        return
    reason = metadata.get("scc_validation_error")
    if not reason:
        reasons: list[str] = []
        if validation == "diagnostic-only":
            reasons.append("scc_validation=diagnostic-only")
        elif validation is not None and validation != "strict":
            reasons.append(f"scc_validation={validation!r}")
        if valid is not None and valid_value != 1:
            reasons.append(f"scc_valid={valid!r}")
        if status is not None and status_value != 0:
            reasons.append(f"scc_status={status!r}")
        if converged is not None and converged_value != 1:
            reasons.append(f"scc_converged={converged!r}")
        reason = "; ".join(reasons) or "invalid SCC metadata"
    raise SCCValidationError(
        f"{consumer} cannot consume diagnostic-only or invalid "
        f"result for {member}: {reason}",
        member=str(member),
        iterations=metadata.get("scc_iterations"),
        max_scc_iterations=metadata.get("scc_max_iterations"),
        charge_tolerance=metadata.get("charge_tolerance"),
        energy_tolerance=metadata.get("energy_tolerance"),
    )


def _validate_scc_result(
    *,
    overall_status: Any | None,
    per_system_status: Any,
    scc_converged: Any,
    scc_iterations: Any,
    energies: Any,
    forces: Any | None,
    charges: Any | None,
    expected_atom_count: int,
    request_forces: bool,
    member: str,
    max_scc_iterations: int,
    charge_tolerance: float,
    energy_tolerance: float,
    diagnostic_only: bool = False,
    additional_values: dict[str, Any] | None = None,
) -> str | None:
    """Validate one native SCC result before exposing it to callers.

    ``None`` means the result is valid.  In diagnostic-only mode the first
    validation failure is returned as a message instead of being raised; the
    caller must mark that result as non-strict and never route it into
    training.
    """

    member = str(member)
    iterations_text = _scc_value_text(scc_iterations)

    def invalid(reason: str) -> str | None:
        message = (
            f"invalid SCC result for {member}: {reason}; "
            f"iterations={iterations_text}; "
            f"max_scc_iterations={int(max_scc_iterations)}; "
            f"charge_tolerance={float(charge_tolerance)!r}; "
            f"energy_tolerance={float(energy_tolerance)!r}"
        )
        if diagnostic_only:
            return message
        raise SCCValidationError(
            message,
            member=member,
            iterations=scc_iterations,
            max_scc_iterations=int(max_scc_iterations),
            charge_tolerance=float(charge_tolerance),
            energy_tolerance=float(energy_tolerance),
        )

    if overall_status is not None:
        native_status = _scc_integer(overall_status)
        if native_status is None:
            return invalid(f"malformed overall native status={overall_status!r}")
        if native_status != 0:
            return invalid(f"overall native status={native_status}")

    try:
        status_array = np.asarray(per_system_status)
    except Exception:
        return invalid("per-system status is not an array")
    if status_array.ndim != 1 or status_array.size != 1:
        return invalid(
            "per-system status must contain exactly one member; "
            f"got shape {status_array.shape}"
        )
    member_status = _scc_integer(status_array[0])
    if member_status is None:
        return invalid(f"malformed per-system status={status_array[0]!r}")
    if member_status != 0:
        return invalid(f"per-system status={member_status}")

    try:
        converged_array = np.asarray(scc_converged)
    except Exception:
        return invalid("scc_converged is not an array")
    if converged_array.ndim != 1 or converged_array.size != 1:
        return invalid(
            "scc_converged must contain exactly one member; "
            f"got shape {converged_array.shape}"
        )
    converged = _scc_integer(converged_array[0])
    if converged not in (0, 1):
        return invalid(f"malformed scc_converged={converged_array[0]!r}")
    if not converged:
        return invalid("scc_converged=False")

    try:
        iteration_array = np.asarray(scc_iterations)
    except Exception:
        return invalid("scc_iterations is not an array")
    if iteration_array.ndim != 1 or iteration_array.size != 1:
        return invalid(
            "scc_iterations must contain exactly one member; "
            f"got shape {iteration_array.shape}"
        )
    iteration_value = _scc_integer(iteration_array[0])
    if iteration_value is None or iteration_value < 0:
        return invalid(f"invalid scc_iterations={iteration_array[0]!r}")

    try:
        energy_array = np.asarray(energies, dtype=np.float64)
    except Exception:
        return invalid("energies are not numeric")
    if energy_array.ndim != 1 or energy_array.size != 1:
        return invalid(
            "energies must contain exactly one member; "
            f"got shape {energy_array.shape}"
        )
    if not np.isfinite(energy_array).all():
        return invalid("energy contains non-finite values")

    try:
        charge_array = np.asarray(charges, dtype=np.float64)
    except Exception:
        return invalid("atomic charges are not numeric")
    if charge_array.shape != (expected_atom_count,):
        return invalid(
            "atomic charges have the wrong shape; "
            f"got {charge_array.shape}, expected ({expected_atom_count},)"
        )
    if not np.isfinite(charge_array).all():
        return invalid("atomic charges contain non-finite values")

    if request_forces:
        if forces is None:
            return invalid("requested forces are missing")
        try:
            force_array = np.asarray(forces, dtype=np.float64)
        except Exception:
            return invalid("requested forces are not numeric")
        expected_force_shape = (expected_atom_count, 3)
        if force_array.shape != expected_force_shape:
            return invalid(
                "requested forces have the wrong shape; "
                f"got {force_array.shape}, expected {expected_force_shape}"
            )
        if not np.isfinite(force_array).all():
            return invalid("requested forces contain non-finite values")

    if additional_values:
        for name, value in additional_values.items():
            if value is None:
                return invalid(f"{name} is missing")
            try:
                extra_array = np.asarray(value, dtype=np.float64)
            except Exception:
                return invalid(f"{name} is not numeric")
            if not np.isfinite(extra_array).all():
                return invalid(f"{name} contains non-finite values")
    return None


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
        cpu_threads: int | None = None,
        electronic_temperature: float | None = None,
        electronic_temperature_unit: str = "kelvin",
        energy_kind: str | None = None,
        max_scc_iterations: int | None = None,
        charge_tolerance: float | None = None,
        energy_tolerance: float | None = None,
        warm_start: bool = False,
        sc_bridge: SCCBridge | None = None,
    ) -> None:
        self.method = str(method)
        self.backend = backend
        def resolve(name, value, default):
            return getattr(sc_bridge, name, default) if value is None else value

        self.cpu_threads = resolve("cpu_threads", cpu_threads, 1)
        self.electronic_temperature = (
            resolve("electronic_temperature", None, 0.0)
            if electronic_temperature is None else temperature_in_hartree(
                electronic_temperature, electronic_temperature_unit,
            )
        )
        self.energy_kind = energy_kind if energy_kind is not None else (
            "internal_energy" if self.electronic_temperature == 0
            else "helmholtz_free_energy"
        )
        self.max_scc_iterations = resolve("max_scc_iterations", max_scc_iterations, 250)
        self.charge_tolerance = resolve("charge_tolerance", charge_tolerance, 1e-6)
        self.energy_tolerance = resolve("energy_tolerance", energy_tolerance, 1e-8)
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

        # The public Python API accepts Kelvin, whereas the private C bridge
        # and our resolved internal setting use k_B T in Hartree.
        native_temperature = temperature_in_hartree(
            self.electronic_temperature, "hartree",
        )
        temperature_kelvin = native_temperature / KELVIN_TO_HARTREE
        actual_energy_kind = (
            "internal_energy" if native_temperature == 0
            else "helmholtz_free_energy"
        )
        if self.energy_kind != actual_energy_kind:
            raise ValueError(
                f"public xTBloom energy_kind is {actual_energy_kind!r} at the "
                "requested temperature"
            )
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
            electronic_temperature=temperature_kelvin,
            max_scc_iterations=self.max_scc_iterations,
            charge_tolerance=self.charge_tolerance,
            energy_tolerance=self.energy_tolerance,
            warm_start=self.warm_start,
        ) as calculator:
            result = calculator.singlepoint()
        overall_status = getattr(result, "status", None)
        if overall_status is None:
            overall_status = getattr(result, "overall_status", None)
        _validate_scc_result(
            overall_status=overall_status,
            per_system_status=np.atleast_1d(result.scc_status),
            scc_converged=np.atleast_1d(result.scc_converged),
            scc_iterations=np.atleast_1d(result.scc_iterations),
            energies=np.atleast_1d(result.energy),
            forces=result.forces,
            charges=result.charges,
            expected_atom_count=structure.atomic_numbers.size,
            request_forces=True,
            member="member 0",
            max_scc_iterations=self.max_scc_iterations,
            charge_tolerance=self.charge_tolerance,
            energy_tolerance=self.energy_tolerance,
        )

        return BackendResult(
            energy=result.energy,
            forces=result.forces,
            charges=result.charges,
            metadata={
                "method": self.method,
                "backend": self.backend,
                "electronic_temperature": temperature_kelvin,
                "electronic_temperature_unit": "kelvin",
                "native_electronic_temperature": native_temperature,
                "native_electronic_temperature_unit": "hartree",
                "energy_kind": actual_energy_kind,
                "energy_unit": "hartree",
                "position_unit": "bohr",
                "force_unit": "hartree/bohr",
                "charge": condition.charge,
                "multiplicity": condition.multiplicity,
                "scc_iterations": result.scc_iterations,
                "scc_converged": result.scc_converged,
                "scc_status": result.scc_status,
                "scc_max_iterations": self.max_scc_iterations,
                "charge_tolerance": self.charge_tolerance,
                "energy_tolerance": self.energy_tolerance,
                "scc_validation": "strict",
                "scc_valid": True,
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
            result = self.sc_bridge.self_consistent(
                structure,
                correction_model=correction_model,
                backend=self,
            )
            _require_strict_scc_metadata(
                result.metadata,
                member="member 0",
                consumer="strict public SCC",
            )
            return result
        raise NotImplementedError(
            "AO-level DeepXTB-SC is not enabled yet: provide a local SCCBridge "
            "with xTBloom density export and alpha/beta Hamiltonian callbacks"
        )
