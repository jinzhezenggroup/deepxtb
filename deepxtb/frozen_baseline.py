"""Owned uncorrected CPU inputs for the bounded feedback experiment.

These snapshots are energy-only research inputs. They carry no native pointers
and do not approximate a self-consistent derivative or a coordinate derivative.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch

from .backend import StructureInput, _require_strict_scc_metadata
from .model import DeepXTBDPA4Model
from .state import ChargeSpinCondition

BASELINE_SOURCE = "uncorrected-native-cpu-zero-callback-v1"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _owned(value: object, dtype: object) -> np.ndarray:
    # A bytes-backed array cannot have WRITEABLE re-enabled by a consumer.
    array = np.asarray(value, dtype=dtype)
    if not np.isfinite(array).all():
        raise ValueError("baseline snapshot inputs must be finite")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class FrozenBaselineSnapshot:
    """Owned converged uncorrected density and its exact projection/geometry.

    ``correction_energy`` includes the model's element constants exactly once.
    They may hold a frozen training-only calibration table. It never adds a
    second calibration table or invokes native SCC. Parameters remain live in
    the graph; all native density/projection inputs remain fixed.
    """

    energy: float
    atomic_numbers: np.ndarray
    positions: np.ndarray
    charge: float
    multiplicity: int
    geometry_features: np.ndarray
    density_charge: np.ndarray
    density_spin: np.ndarray
    overlap_shells: tuple[np.ndarray, ...]
    active_ao_counts: tuple[int, ...]
    _identity_json: str = field(repr=False)
    _metadata_json: str = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "atomic_numbers", _owned(self.atomic_numbers, np.int64),
        )
        for name in (
            "positions", "geometry_features", "density_charge", "density_spin",
        ):
            object.__setattr__(self, name, _owned(getattr(self, name), np.float64))
        object.__setattr__(self, "overlap_shells", tuple(
            _owned(value, np.float64) for value in self.overlap_shells
        ))
        object.__setattr__(self, "active_ao_counts", tuple(self.active_ao_counts))
        if not np.isfinite(self.energy):
            raise ValueError("baseline snapshot energy must be finite")
        metadata = self.metadata
        _require_strict_scc_metadata(
            metadata, member="baseline snapshot", consumer="frozen correction",
        )
        if (
            metadata.get("source") != BASELINE_SOURCE
            or metadata.get("baseline_observer") is not True
            or metadata.get("learned_potential_injected") is not False
            or metadata.get("scc_validation") != "strict"
            or metadata.get("scc_valid") is not True
            or metadata.get("scc_converged") is not True
            or metadata.get("scc_status") != 0
            or metadata.get("native_electronic_temperature") != 0.0
            or metadata.get("energy_kind") != "internal_energy"
            or metadata.get("energy_unit") != "hartree"
        ):
            raise ValueError("snapshot must come from converged uncorrected CPU SCC")
        n = self.atomic_numbers.size
        if self.density_charge.ndim != 3:
            raise ValueError("baseline snapshot density must have three dimensions")
        nao = self.density_charge.shape[-1]
        if (
            self.atomic_numbers.shape != (n,)
            or self.positions.shape != (n, 3)
            or self.geometry_features.ndim != 3
            or self.geometry_features.shape[:2] != (1, n)
            or self.density_charge.shape != (1, nao, nao)
            or self.density_spin.shape != self.density_charge.shape
            or len(self.overlap_shells) != 1
            or self.overlap_shells[0].ndim != 3
            or self.overlap_shells[0].shape[:2] != (nao, n)
            or len(self.active_ao_counts) != n
            or any(
                type(count) is not int or count < 1 for count in self.active_ao_counts
            )
            or max(self.active_ao_counts) > self.overlap_shells[0].shape[-1]
        ):
            raise ValueError("baseline snapshot shapes or active AO counts are invalid")
        if (
            self.identity.get("model_dtype") != "torch.float64"
            or self.identity.get("descriptor", {}).get("descriptor_id")
            != "pdm-smooth-trace-v2"
            or self.identity.get("projection_mode") != "native-shell"
            or self.identity.get("geometry", {}).get("kind") != "radial"
            or not isinstance(self.identity.get("library_sha256"), str)
            or len(self.identity["library_sha256"]) != 64
        ):
            raise ValueError("unsupported frozen baseline identity")
        StructureInput(
            self.atomic_numbers, self.positions,
            charge=self.charge, multiplicity=self.multiplicity,
        )

    @classmethod
    def from_native_inputs(
        cls, *, energy: float, structure: StructureInput, inputs: Mapping[str, Any],
        identity: Mapping[str, Any], metadata: Mapping[str, Any],
    ) -> FrozenBaselineSnapshot:
        """Copy the checked observer's numeric inputs, never native pointers."""

        return cls(
            energy=float(energy), atomic_numbers=structure.atomic_numbers,
            positions=structure.positions, charge=structure.charge,
            multiplicity=structure.multiplicity, **inputs,
            _identity_json=_canonical(identity), _metadata_json=_canonical(metadata),
        )

    @property
    def identity(self) -> dict[str, Any]:
        return json.loads(self._identity_json)

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(self._metadata_json)

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(_canonical({
            "identity": self.identity, "metadata": self.metadata,
            "energy": self.energy, "charge": self.charge,
            "multiplicity": self.multiplicity,
            "active_ao_counts": self.active_ao_counts,
        }).encode())
        for value in (
            self.atomic_numbers, self.positions, self.geometry_features,
            self.density_charge, self.density_spin, *self.overlap_shells,
        ):
            digest.update(_canonical({
                "dtype": str(value.dtype), "shape": list(value.shape),
            }).encode())
            digest.update(value.tobytes())
        return digest.hexdigest()

    def correction_energy(
        self, model: DeepXTBDPA4Model, structure: StructureInput, *,
        expected_identity: Mapping[str, Any],
    ) -> torch.Tensor:
        """Evaluate a live parameter graph at this fixed uncorrected density."""

        if _canonical(expected_identity) != self._identity_json:
            raise ValueError(
                "baseline snapshot identity differs from requested context"
            )
        if (
            not np.array_equal(structure.atomic_numbers, self.atomic_numbers)
            or not np.array_equal(structure.positions, self.positions)
            or structure.charge != self.charge
            or structure.multiplicity != self.multiplicity
        ):
            raise ValueError("baseline snapshot structure/state differs from request")
        parameter = next(model.parameters())
        if parameter.device.type != "cpu" or parameter.dtype != torch.float64:
            raise ValueError("frozen baseline correction requires CPU FP64")
        if model.descriptor_config.to_dict() != self.identity["descriptor"]:
            raise ValueError("baseline snapshot representation differs from model")
        if model.geometry_dim != self.geometry_features.shape[-1]:
            raise ValueError("baseline snapshot geometry width differs from model")
        # torch.tensor deliberately copies readonly, owned NumPy arrays.
        correction = model(
            torch.tensor(self.geometry_features),
            torch.tensor(self.atomic_numbers)[None],
            ChargeSpinCondition(self.charge, self.multiplicity),
            density_charge=torch.tensor(self.density_charge),
            density_spin=torch.tensor(self.density_spin),
            overlap_shells=[torch.tensor(value) for value in self.overlap_shells],
            active_ao_counts=self.active_ao_counts,
        ).squeeze(0)
        if correction.ndim != 0 or not bool(torch.isfinite(correction)):
            raise ValueError("frozen correction must be a finite scalar")
        return correction

    def total_energy(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Uncorrected raw energy plus one correction, with no native solve."""

        return self.energy + self.correction_energy(*args, **kwargs)
