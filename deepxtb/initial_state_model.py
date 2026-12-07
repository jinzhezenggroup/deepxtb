"""Geometry-only, equivariant predictor for the reduced GFN2 SCC state.

This is a supervised model contract, not evidence of faster native SCC. Inputs
are available before the first SCC iteration. Coordinates and output multipoles
use bohr, e*bohr and e*bohr**2 respectively.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .backend import StructureInput
from .initial_state import GFN2SCCState
from .prediction import dataset_identity, file_hash
from .reference_data import ReferenceFrame, load_reference_dataset
from .state_labels import load_state_labels

_SHELLS = {1: 1, 6: 2, 7: 2, 8: 2}


def _geometry_digest(structure: StructureInput) -> str:
    digest = hashlib.sha256()
    digest.update(structure.atomic_numbers.astype("<i4", copy=False).tobytes())
    digest.update(structure.positions.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SupervisedStateFrame:
    """A strict converged label paired with its original geometry and split."""

    frame: ReferenceFrame
    state: GFN2SCCState
    partition: str


@dataclass(frozen=True)
class SupervisedStateDataset:
    """Successful examples plus complete planned-frame and failure provenance."""

    partitions: dict[str, tuple[SupervisedStateFrame, ...]]
    records: tuple[dict, ...]
    coverage: dict[str, dict[str, int]]
    splits: dict[str, list[str]]
    provenance: dict
    geometry_identity: dict[str, str]
    label_manifest_sha256: str


@dataclass(frozen=True)
class IndexedSupervisedStateFrame:
    """A verified manifest row whose state array is read only when requested."""

    frame: ReferenceFrame
    row: dict
    partition: str
    label_directory: Path

    @property
    def state(self) -> GFN2SCCState:
        source = (self.label_directory / self.row["state_file"]).resolve(strict=True)
        if source.parent != self.label_directory.resolve():
            raise ValueError("state label must remain inside its manifest directory")
        if file_hash(source) != self.row["file_sha256"]:
            raise ValueError("state-label file hash mismatch during training")
        with source.open("rb") as stream:
            values = np.load(stream, allow_pickle=False)
        if values.dtype != np.dtype("<f8") or values.ndim != 1:
            raise ValueError("state-label array must use packed binary64 values")
        state = GFN2SCCState(self.frame.as_structure_input(), values)
        if state.state_sha256 != self.row["state_sha256"]:
            raise ValueError("state-label packed identity changed during training")
        return state


def index_supervised_states(
    geometry_manifest: str | Path,
    label_manifest: str | Path,
    *,
    expected_library_sha256: str | None = None,
    expected_source_commit: str | None = None,
) -> SupervisedStateDataset:
    """Validate all labels once, then retain only paths and frozen geometry rows.

    The resident data contain geometry and manifest metadata, not label arrays.
    Every later label access rechecks its file and packed-state hashes.
    """

    before = dataset_identity(geometry_manifest)
    label_sha = file_hash(label_manifest)
    labels = load_state_labels(
        label_manifest, geometry_manifest,
        expected_library_sha256=expected_library_sha256,
        expected_source_commit=expected_source_commit,
        retain_states=False,
    )
    dataset = load_reference_dataset(geometry_manifest)
    if (
        dataset_identity(geometry_manifest) != before
        or file_hash(label_manifest) != label_sha
    ):
        raise ValueError("supervised-state inputs changed while indexing")
    frames = {frame.frame_id: frame for frame in dataset}
    passed = {row["frame_id"]: row for row in labels.records if row["status"] == "PASS"}
    partitions = {
        part: tuple(
            IndexedSupervisedStateFrame(
                frames[frame_id], passed[frame_id], part, Path(label_manifest).parent,
            )
            for frame_id in ids if frame_id in passed
        )
        for part, ids in labels.splits.items()
    }
    coverage = {
        part: {"planned": len(ids), "passed": len(partitions[part]),
               "failed": len(ids) - len(partitions[part])}
        for part, ids in labels.splits.items()
    }
    return SupervisedStateDataset(
        partitions=partitions, records=labels.records, coverage=coverage,
        splits=labels.splits, provenance=labels.provenance,
        geometry_identity=before, label_manifest_sha256=label_sha,
    )


def load_supervised_states(
    geometry_manifest: str | Path,
    label_manifest: str | Path,
    *,
    expected_library_sha256: str | None = None,
    expected_source_commit: str | None = None,
) -> SupervisedStateDataset:
    """Read only strictly verified PASS labels, retaining frozen molecule splits.

    ``partitions`` contains only PASS rows. ``records`` and ``coverage`` retain
    every planned frame and failure for reporting. The caller must fit any
    statistics on the training partition alone.
    """

    before = dataset_identity(geometry_manifest)
    label_sha = file_hash(label_manifest)
    labels = load_state_labels(
        label_manifest, geometry_manifest,
        expected_library_sha256=expected_library_sha256,
        expected_source_commit=expected_source_commit,
    )
    dataset = load_reference_dataset(geometry_manifest)
    if dataset_identity(geometry_manifest) != before:
        raise ValueError("geometry cohort changed during supervised-state loading")
    if file_hash(label_manifest) != label_sha:
        raise ValueError("label manifest changed during supervised-state loading")
    frames = {frame.frame_id: frame for frame in dataset}
    groups: dict[str, tuple[SupervisedStateFrame, ...]] = {}
    for partition, ids in labels.splits.items():
        rows = []
        for frame_id in ids:
            if frame_id in labels.states:
                frame, state = frames[frame_id], labels.states[frame_id]
                state._require_geometry(frame.as_structure_input())
                rows.append(SupervisedStateFrame(frame, state, partition))
        groups[partition] = tuple(rows)
    records = tuple(labels.records)
    coverage = {
        partition: {
            "planned": len(ids),
            "passed": len(groups[partition]),
            "failed": len(ids) - len(groups[partition]),
        }
        for partition, ids in labels.splits.items()
    }
    return SupervisedStateDataset(
        partitions=groups, records=records, coverage=coverage,
        splits=labels.splits, provenance=labels.provenance,
        geometry_identity=before, label_manifest_sha256=label_sha,
    )


@dataclass(frozen=True)
class PredictedState:
    """Differentiable packed v1 output; convert to native state after inference."""

    values: torch.Tensor
    shell_count: int
    geometry_sha256: str

    def to_native(self, structure: StructureInput) -> GFN2SCCState:
        if _geometry_digest(structure) != self.geometry_sha256:
            raise ValueError("predicted state geometry differs from structure")
        if self.values.requires_grad:
            raise ValueError("detach prediction before native state conversion")
        values = self.values.to(device="cpu", dtype=torch.float64).numpy()
        return GFN2SCCState(structure, values)


class GeometricInitialStateModel(nn.Module):
    """Small O(3)-equivariant all-pairs model for neutral H/C/N/O singlets.

    Pairwise scalar weights depend only on element embeddings and distances.
    Their vector and tensor contractions therefore rotate with the geometry.
    The model uses no SCC density, default guess, label, or native call.
    """

    architecture = "baseline-v1"

    def __init__(self, *, hidden_dim: int = 32, radial_centers: int = 16) -> None:
        super().__init__()
        if hidden_dim < 1 or radial_centers < 1:
            raise ValueError("hidden_dim and radial_centers must be positive")
        self.hidden_dim = hidden_dim
        self.radial_centers = radial_centers
        self.register_buffer("centers", torch.linspace(0.0, 12.0, radial_centers))
        self.embedding = nn.Embedding(9, hidden_dim)
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_dim + radial_centers, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + radial_centers, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, 2),
        )
        self.double()

    def forward(self, structure: StructureInput) -> PredictedState:
        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be StructureInput")
        if structure.charge != 0 or structure.multiplicity != 1:
            raise ValueError("initial-state predictor requires a neutral singlet")
        numbers = [int(z) for z in structure.atomic_numbers]
        if any(z not in _SHELLS for z in numbers):
            raise ValueError("initial-state predictor supports only H/C/N/O")
        parameter = next(self.parameters())
        z = torch.as_tensor(numbers, dtype=torch.long, device=parameter.device)
        xyz = torch.as_tensor(
            np.asarray(structure.positions).copy(), dtype=parameter.dtype,
            device=parameter.device,
        )
        # r_ij = R_j - R_i. Translation cancels before any learned operation.
        displacement = xyz[None, :, :] - xyz[:, None, :]
        distance2 = displacement.square().sum(dim=-1)
        distance = torch.sqrt(distance2 + 1e-24)
        radial = torch.exp(-((distance[..., None] - self.centers) / 1.5).square())
        h = self.embedding(z)
        pair = torch.cat((
            h[:, None, :].expand(-1, len(numbers), -1),
            h[None, :, :].expand(len(numbers), -1, -1), radial,
        ), dim=-1)
        mask = ~torch.eye(len(numbers), dtype=torch.bool, device=parameter.device)
        messages = self.message(pair) * mask[..., None]
        context = messages.sum(dim=1) / max(len(numbers) - 1, 1)
        atoms = self.atom_head(torch.cat((h, context), dim=-1))

        charges = torch.cat(tuple(
            atoms[i, :_SHELLS[number]] for i, number in enumerate(numbers)
        ))
        charges = charges - charges.mean()
        coefficients = self.pair_head(pair) * mask[..., None]
        dipoles = torch.einsum("ij,ijc->ic", coefficients[..., 0], displacement)
        # The six Cartesian components have no trace constraint in v1.
        dyad = displacement[..., :, None] * displacement[..., None, :]
        quadrupoles = torch.einsum("ij,ijcd->icd", coefficients[..., 1], dyad)
        quadrupoles = quadrupoles + atoms[:, 2, None, None] * torch.eye(
            3, dtype=parameter.dtype, device=parameter.device,
        )
        six = quadrupoles[:, (0, 0, 1, 0, 1, 2), (0, 1, 1, 2, 2, 2)]
        values = torch.cat((charges, dipoles.flatten(), six.flatten()))
        if not torch.isfinite(values).all():
            raise ValueError("initial-state prediction is non-finite")
        return PredictedState(values, int(charges.numel()), _geometry_digest(structure))

    @torch.no_grad()
    def predict(self, structure: StructureInput) -> GFN2SCCState:
        """Create a geometry-bound native state from a single new structure."""

        return self(structure).to_native(structure)


class GeometricInitialStateMultibodyModel(nn.Module):
    """A small multibody extension kept separate from the baseline model.

    The baseline GeometricInitialStateModel is intentionally left unchanged
    for comparison and replay. This experimental variant adds one residual
    scalar message-passing update and two local tensor summaries: an
    equivariant first moment and a traceless second moment of neighbour
    directions. Their squared norms are scalar angular-environment features;
    the final dipoles and quadrupoles are still assembled from vectors and
    rank-two tensors, so rigid rotations preserve the v1 output contract.

    The implementation remains O(natom**2) and does not enumerate explicit
    atom triples. It is a candidate architecture, not evidence of better
    labels or faster native SCC.
    """

    architecture = "multibody-v1"

    def __init__(self, *, hidden_dim: int = 32, radial_centers: int = 16) -> None:
        super().__init__()
        if hidden_dim < 1 or radial_centers < 1:
            raise ValueError("hidden_dim and radial_centers must be positive")
        self.hidden_dim = hidden_dim
        self.radial_centers = radial_centers
        self.register_buffer("centers", torch.linspace(0.0, 12.0, radial_centers))
        self.embedding = nn.Embedding(9, hidden_dim)
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_dim + radial_centers, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.angular = nn.Sequential(
            nn.Linear(2 * hidden_dim + radial_centers, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + radial_centers + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.double()

    @staticmethod
    def _validate_structure(structure: StructureInput) -> list[int]:
        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be StructureInput")
        if structure.charge != 0 or structure.multiplicity != 1:
            raise ValueError("initial-state predictor requires a neutral singlet")
        numbers = [int(z) for z in structure.atomic_numbers]
        if any(z not in _SHELLS for z in numbers):
            raise ValueError("initial-state predictor supports only H/C/N/O")
        return numbers

    def forward(self, structure: StructureInput) -> PredictedState:
        numbers = self._validate_structure(structure)
        parameter = next(self.parameters())
        z = torch.as_tensor(numbers, dtype=torch.long, device=parameter.device)
        xyz = torch.as_tensor(
            np.asarray(structure.positions).copy(), dtype=parameter.dtype,
            device=parameter.device,
        )
        displacement = xyz[None, :, :] - xyz[:, None, :]
        distance2 = displacement.square().sum(dim=-1)
        distance = torch.sqrt(distance2 + 1e-24)
        radial = torch.exp(-((distance[..., None] - self.centers) / 1.5).square())
        h = self.embedding(z)
        pair0 = torch.cat((
            h[:, None, :].expand(-1, len(numbers), -1),
            h[None, :, :].expand(len(numbers), -1, -1), radial,
        ), dim=-1)
        mask = ~torch.eye(len(numbers), dtype=torch.bool, device=parameter.device)
        messages = self.message(pair0) * mask[..., None]
        context = messages.sum(dim=1) / max(len(numbers) - 1, 1)
        h1 = h + self.update(torch.cat((h, context), dim=-1))

        # Directional environment summaries. The first moment is a vector;
        # the second is a traceless rank-two tensor. Their norms are invariant
        # scalar descriptors carrying local angular information.
        angular_coefficients = self.angular(pair0) * mask[..., None]
        local_vector = torch.einsum(
            "ij,ijc->ic", angular_coefficients[..., 0], displacement
        )
        identity = torch.eye(3, dtype=parameter.dtype, device=parameter.device)
        traceless_dyad = (
            displacement[..., :, None] * displacement[..., None, :]
            - distance2[..., None, None] * identity / 3.0
        )
        local_tensor = torch.einsum(
            "ij,ijcd->icd", angular_coefficients[..., 1], traceless_dyad
        )
        vector_norm2 = local_vector.square().sum(dim=-1, keepdim=True)
        tensor_norm2 = local_tensor.square().sum(
            dim=(-1, -2), keepdim=True
        ).squeeze(-1)
        scalar_environment = torch.cat((vector_norm2, tensor_norm2), dim=-1)

        atoms = self.atom_head(torch.cat((h1, scalar_environment), dim=-1))
        pair1 = torch.cat((
            h1[:, None, :].expand(-1, len(numbers), -1),
            h1[None, :, :].expand(len(numbers), -1, -1), radial,
            scalar_environment[:, None, :].expand(-1, len(numbers), -1),
            scalar_environment[None, :, :].expand(len(numbers), -1, -1),
        ), dim=-1)
        coefficients = self.pair_head(pair1) * mask[..., None]
        dipoles = torch.einsum("ij,ijc->ic", coefficients[..., 0], displacement)
        dyad = displacement[..., :, None] * displacement[..., None, :]
        quadrupoles = torch.einsum("ij,ijcd->icd", coefficients[..., 1], dyad)
        quadrupoles = quadrupoles + atoms[:, 2, None, None] * identity

        charges = torch.cat(tuple(
            atoms[i, :_SHELLS[number]] for i, number in enumerate(numbers)
        ))
        charges = charges - charges.mean()
        six = quadrupoles[:, (0, 0, 1, 0, 1, 2), (0, 1, 1, 2, 2, 2)]
        values = torch.cat((charges, dipoles.flatten(), six.flatten()))
        if not torch.isfinite(values).all():
            raise ValueError("initial-state prediction is non-finite")
        return PredictedState(
            values, int(charges.numel()), _geometry_digest(structure)
        )

    @torch.no_grad()
    def predict(self, structure: StructureInput) -> GFN2SCCState:
        """Create a geometry-bound native state from a single new structure."""

        return self(structure).to_native(structure)


InitialStateModel = GeometricInitialStateModel | GeometricInitialStateMultibodyModel


def make_initial_state_model(
    architecture: str = "baseline-v1",
    *,
    hidden_dim: int = 32,
    radial_centers: int = 16,
) -> InitialStateModel:
    """Construct one explicitly named initial-state architecture.

    The baseline remains the default and keeps its historical checkpoint
    layout. New architectures must opt in by name so comparison runs cannot
    silently change model semantics.
    """

    if architecture in {"baseline", "baseline-v1"}:
        return GeometricInitialStateModel(
            hidden_dim=hidden_dim, radial_centers=radial_centers
        )
    if architecture == "multibody-v1":
        return GeometricInitialStateMultibodyModel(
            hidden_dim=hidden_dim, radial_centers=radial_centers
        )
    raise ValueError(
        "unsupported initial-state architecture: "
        f"{architecture!r}; expected 'baseline-v1' or 'multibody-v1'"
    )
