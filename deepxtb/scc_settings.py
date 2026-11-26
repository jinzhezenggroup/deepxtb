"""Resolved units and objective semantics for the published xTBloom C ABI."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# XTBLOOM_KELVIN_TO_HARTREE in the pinned public xTBloom header.
KELVIN_TO_HARTREE = 3.166808578545117e-6


def temperature_in_hartree(value: float, unit: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("electronic_temperature must be finite and nonnegative")
    if unit == "kelvin":
        return value * KELVIN_TO_HARTREE
    if unit == "hartree":
        return value
    raise ValueError("electronic_temperature_unit must be 'kelvin' or 'hartree'")


@dataclass(frozen=True)
class SCCSettings:
    """The actual native calculation; temperature is k_B T in Hartree."""

    cpu_threads: int = 1
    max_scc_iterations: int = 250
    charge_tolerance: float = 1e-6
    energy_tolerance: float = 1e-8
    electronic_temperature: float = 0.0
    method: str = "GFN2-xTB"

    def __post_init__(self) -> None:
        if self.method != "GFN2-xTB":
            raise ValueError("native SCC requires method='GFN2-xTB'")
        for name in ("cpu_threads", "max_scc_iterations"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("charge_tolerance", "energy_tolerance"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        temperature_in_hartree(self.electronic_temperature, "hartree")

    @property
    def energy_kind(self) -> str:
        return (
            "internal_energy" if self.electronic_temperature == 0
            else "helmholtz_free_energy"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            **asdict(self),
            "electronic_temperature": (
                self.electronic_temperature / KELVIN_TO_HARTREE
            ),
            "electronic_temperature_unit": "kelvin",
            "native_electronic_temperature": self.electronic_temperature,
            "native_electronic_temperature_unit": "hartree",
            "energy_kind": self.energy_kind,
            "energy_unit": "hartree",
            "position_unit": "bohr",
            "force_unit": "hartree/bohr",
        }
