"""Dependency-free toy backend for exercising the public calculator API.

This backend is intentionally a baseline fixture.  It provides a smooth
pairwise harmonic energy and analytic forces, which is enough to test charge /
spin plumbing and calculator result handling on machines without an xTBloom
wheel.  It does *not* implement the DeepXTB-SC density callback; its
``self_consistent`` method therefore fails explicitly like the real adapter.
"""

from __future__ import annotations

import numpy as np

from .backend import BackendResult, StructureInput


class ToyBackend:
    """Small pair-potential backend used by unit tests and examples.

    Parameters
    ----------
    equilibrium_distance
        Pair equilibrium distance in bohr.
    spring_constant
        Harmonic pair force constant in Hartree/bohr**2.
    """

    def __init__(
        self,
        *,
        equilibrium_distance: float = 2.0,
        spring_constant: float = 0.02,
    ) -> None:
        self.equilibrium_distance = float(equilibrium_distance)
        self.spring_constant = float(spring_constant)
        if (
            not np.isfinite(self.equilibrium_distance)
            or self.equilibrium_distance <= 0.0
        ):
            raise ValueError("equilibrium_distance must be finite and positive")
        if not np.isfinite(self.spring_constant) or self.spring_constant < 0.0:
            raise ValueError("spring_constant must be finite and nonnegative")

    def singlepoint(self, structure: StructureInput) -> BackendResult:
        """Evaluate the smooth pair baseline and simple charge observables."""

        positions = structure.positions
        natom = positions.shape[0]
        forces = np.zeros_like(positions)
        energy = 0.0
        for first in range(natom):
            for second in range(first + 1, natom):
                delta = positions[first] - positions[second]
                distance = float(np.linalg.norm(delta))
                if distance < 1.0e-12:
                    raise ValueError("toy backend does not support coincident atoms")
                extension = distance - self.equilibrium_distance
                energy += 0.5 * self.spring_constant * extension * extension
                pair_force = -self.spring_constant * extension * delta / distance
                forces[first] += pair_force
                forces[second] -= pair_force
        charges = np.full(natom, structure.charge / max(natom, 1), dtype=np.float64)
        spin = np.full(natom, structure.condition.uhf / max(natom, 1), dtype=np.float64)
        return BackendResult(
            energy=energy,
            forces=forces,
            charges=charges,
            spin_populations=spin,
            metadata={
                "backend": "toy",
                "charge": structure.charge,
                "multiplicity": structure.multiplicity,
            },
        )

    def self_consistent(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
    ) -> BackendResult:
        """Reject strict SCC calls instead of returning a fake result."""

        del structure, correction_model
        raise NotImplementedError(
            "ToyBackend only supplies a baseline singlepoint; use the native "
            "xTBloom bridge for DeepXTB-SC"
        )
