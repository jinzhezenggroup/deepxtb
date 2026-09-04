"""Charge and spin-state validation shared by Python and native adapters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _exact_positive_int(name: str, value: object) -> int:
    """Convert an integer-like value without silently truncating floats."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        integer = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    try:
        exact = float(value) == float(integer)
    except (TypeError, ValueError, OverflowError):
        exact = False
    if not exact or integer < 1:
        raise ValueError(f"{name} must be a positive integer")
    return integer


@dataclass(frozen=True)
class ChargeSpinCondition:
    """One molecule's total charge and selectable spin multiplicity.

    Parameters
    ----------
    charge
        Total molecular charge in elementary-charge units.  Fractional values
        are accepted because xTBloom's public API accepts fractional charges;
        integer-electron parity checks are applied only when the implied
        electron count is numerically integral.
    multiplicity
        Spin multiplicity ``2S+1``.  xTBloom receives ``uhf = multiplicity - 1``
        and two spin channels for every non-singlet state.
    """

    charge: float = 0.0
    multiplicity: int = 1

    def __post_init__(self) -> None:
        """Validate finite charge and an exact positive multiplicity."""

        charge = float(self.charge)
        if not np.isfinite(charge):
            raise ValueError("charge must be finite")
        multiplicity = _exact_positive_int("multiplicity", self.multiplicity)
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "multiplicity", multiplicity)

    @property
    def uhf(self) -> int:
        """Return xTBloom's number of unpaired electrons."""

        return self.multiplicity - 1

    @property
    def spin_channels(self) -> int:
        """Return one restricted or two unrestricted orbital channels."""

        return 1 if self.multiplicity == 1 else 2

    @property
    def spin_quantum_number(self) -> float:
        """Return ``S`` in units of hbar."""

        return 0.5 * self.uhf

    def as_array(self, *, dtype=np.float64) -> np.ndarray:
        """Return the frame condition consumed by the correction model."""

        return np.asarray([self.charge, self.uhf, self.spin_channels], dtype=dtype)

    def validate_atomic_numbers(self, atomic_numbers: np.ndarray) -> None:
        """Validate spin multiplicity against an integral electron count.

        For fractional charge the electron count is not integral and the
        backend remains responsible for deciding whether the requested state is
        physically realizable.  This mirrors xTBloom's fractional-charge API
        without inventing a parity rule for an open system.
        """

        try:
            numbers = np.asarray(atomic_numbers, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("atomic_numbers must be numeric integers") from exc
        if numbers.ndim != 1 or numbers.size == 0:
            raise ValueError("atomic_numbers must be a nonempty one-dimensional array")
        if not np.isfinite(numbers).all():
            raise ValueError("atomic_numbers must be finite")
        if not np.equal(numbers, np.floor(numbers)).all():
            raise ValueError("atomic_numbers must be exact integers")
        if (numbers < 1).any() or (numbers > 118).any():
            raise ValueError("atomic_numbers must lie between 1 and 118")

        electron_count = float(np.sum(numbers, dtype=np.float64) - self.charge)
        rounded = round(electron_count)
        if not np.isclose(electron_count, rounded, atol=1.0e-8, rtol=0.0):
            return
        if rounded < 0 or self.uhf > rounded:
            raise ValueError(
                "multiplicity is incompatible with the available electron count"
            )
        if (rounded - self.uhf) % 2 != 0:
            raise ValueError(
                "electron-count parity is incompatible with the requested multiplicity"
            )


def validate_electronic_state(
    atomic_numbers: np.ndarray,
    *,
    charge: float = 0.0,
    multiplicity: int = 1,
) -> ChargeSpinCondition:
    """Validate and return a :class:`ChargeSpinCondition` for one structure."""

    condition = ChargeSpinCondition(charge=charge, multiplicity=multiplicity)
    condition.validate_atomic_numbers(atomic_numbers)
    return condition
