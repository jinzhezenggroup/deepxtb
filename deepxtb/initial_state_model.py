"""Geometry-only, equivariant predictor for the reduced GFN2 SCC state.

This is a supervised model contract, not evidence of faster native SCC. Inputs
are available before the first SCC iteration. Coordinates and output multipoles
use bohr, e*bohr and e*bohr**2 respectively.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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


class _EquivariantInteractionBlock(nn.Module):
    """One local O(3)-equivariant L=0,1,2 message-passing and mixing layer."""

    def __init__(
        self,
        hidden_dim: int,
        radial_centers: int,
        *,
        propagate_tensors: bool,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.propagate_tensors = propagate_tensors
        edge_out = 5 * hidden_dim if propagate_tensors else 3 * hidden_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + radial_centers, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, edge_out),
        )
        self.mix_u = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mix_w = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mix_A = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mix_B = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update_mlp = nn.Sequential(
            nn.Linear(5 * hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, 5 * hidden_dim),
        )

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        radial: torch.Tensor,
        envelope: torch.Tensor,
        direction: torch.Tensor,
        traceless_dyad_flat: torch.Tensor,
        identity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        natom = s.shape[0]
        h = self.hidden_dim
        w0 = self.edge_mlp[0].weight
        b0 = self.edge_mlp[0].bias
        w_src, w_dst, w_rad = w0.split((h, h, radial.shape[-1]), dim=1)
        p_src = F.linear(s, w_src, b0)
        p_dst = F.linear(s, w_dst)
        p_rad = F.linear(radial, w_rad)
        hidden = F.silu(p_src[:, None, :] + p_dst[None, :, :] + p_rad)
        edge_out = self.edge_mlp[2](hidden) * (envelope[..., None] * 0.25)
        if self.propagate_tensors:
            m_s, g_v_dir, g_v_prop, g_t_dir, g_t_prop = edge_out.split(h, dim=-1)
            dv_dir = torch.matmul(direction.transpose(1, 2), g_v_dir)
            dv_prop = torch.matmul(
                g_v_prop.permute(2, 0, 1), v.permute(2, 0, 1)
            ).permute(1, 2, 0)
            dv_msg = dv_dir + dv_prop
            dt_dir = torch.matmul(
                traceless_dyad_flat.transpose(1, 2), g_t_dir
            ).reshape(natom, 3, 3, h)
            dt_prop = (
                torch.matmul(
                    g_t_prop.permute(2, 0, 1),
                    t.reshape(natom, 9, h).permute(2, 0, 1),
                )
                .permute(1, 2, 0)
                .reshape(natom, 3, 3, h)
            )
            dt_msg = dt_dir + dt_prop
        else:
            m_s, g_v_dir, g_t_dir = edge_out.split(h, dim=-1)
            dv_msg = torch.matmul(direction.transpose(1, 2), g_v_dir)
            dt_msg = torch.matmul(
                traceless_dyad_flat.transpose(1, 2), g_t_dir
            ).reshape(natom, 3, 3, h)

        s = s + m_s.sum(dim=1)
        v = v + dv_msg
        t = t + dt_msg

        u = self.mix_u(v)
        w = self.mix_w(v)
        a_mat = self.mix_A(t)
        b_mat = self.mix_B(t)

        u_sq = u.square().sum(dim=1)
        w_sq = w.square().sum(dim=1)
        a_sq = a_mat.square().sum(dim=(1, 2))
        b_sq = b_mat.square().sum(dim=(1, 2))

        v_norm = torch.sqrt(w_sq + 1e-12) - 1e-6
        t_norm = torch.sqrt(b_sq + 1e-12) - 1e-6
        uv_scale = torch.sqrt(u_sq + w_sq + 1.0)
        ab_scale = torch.sqrt(a_sq + b_sq + 1.0)
        uv_dot = (u * w).sum(dim=1) / uv_scale
        ab_dot = (a_mat * b_mat).sum(dim=(1, 2)) / ab_scale

        gates = self.update_mlp(
            torch.cat((s, v_norm, t_norm, uv_dot, ab_dot), dim=-1)
        )
        ds, a_vv, a_vt, a_tt, a_tv = gates.split(h, dim=-1)

        a_norm_scale = torch.sqrt(a_sq + 1.0)
        t_contract_v = (
            (a_mat * w[:, None, :, :]).sum(dim=2) / a_norm_scale[:, None, :]
        )
        uw = 0.5 * (
            u[:, :, None, :] * w[:, None, :, :]
            + w[:, :, None, :] * u[:, None, :, :]
        )
        uw_trace = uw[:, 0, 0, :] + uw[:, 1, 1, :] + uw[:, 2, 2, :]
        uw_traceless = (
            uw - (uw_trace[:, None, None, :] / 3.0) * identity[None, :, :, None]
        )
        v_outer_v = uw_traceless / uv_scale[:, None, None, :]

        s = s + ds
        v = v + a_vv[:, None, :] * u + a_vt[:, None, :] * t_contract_v
        t = t + a_tt[:, None, None, :] * a_mat + a_tv[:, None, None, :] * v_outer_v
        return s, v, t


class LocalEquivariantInitialStateModel(nn.Module):
    """Local cutoff O(3)-equivariant L=0,1,2 model for reduced GFN2 states.

    Fixes the unnormalized-displacement, missing-cutoff, 0-hop multipole, and
    1/(N-1) pooling limitations of baseline-v1 while keeping baseline-v1 intact
    for historical replay. Outputs conserve total shell charge and produce
    strictly symmetric, traceless atomic quadrupoles.
    """

    architecture = "local-equivariant-v1"

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        radial_centers: int = 16,
        num_layers: int = 3,
        cutoff: float = 10.0,
    ) -> None:
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if type(radial_centers) is not int or radial_centers < 1:
            raise ValueError("radial_centers must be a positive integer")
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if (
            not isinstance(cutoff, (int, float))
            or isinstance(cutoff, bool)
            or not math.isfinite(cutoff)
            or cutoff <= 0.5
        ):
            raise ValueError("cutoff must be a finite number greater than 0.5 bohr")
        self.hidden_dim = hidden_dim
        self.radial_centers = radial_centers
        self.num_layers = num_layers
        self.cutoff = float(cutoff)
        self.radial_width = (
            (self.cutoff - 0.5) / max(radial_centers - 1, 1)
            if radial_centers > 1
            else 1.5
        )
        self.register_buffer(
            "centers", torch.linspace(0.5, self.cutoff, radial_centers)
        )
        self.embedding = nn.Embedding(9, hidden_dim)
        self.layers = nn.ModuleList([
            _EquivariantInteractionBlock(
                hidden_dim,
                radial_centers,
                propagate_tensors=(layer_index > 0),
            )
            for layer_index in range(num_layers)
        ])
        self.atom_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.dipole_head = nn.Linear(hidden_dim, 1, bias=False)
        self.quadrupole_head = nn.Linear(hidden_dim, 1, bias=False)
        self._native_predictor_cache: tuple | None = None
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
        device, dtype = parameter.device, parameter.dtype
        natom = len(numbers)
        z = torch.as_tensor(numbers, dtype=torch.long, device=device)
        xyz = torch.as_tensor(
            np.asarray(structure.positions).copy(), dtype=dtype, device=device
        )
        displacement = xyz[None, :, :] - xyz[:, None, :]
        distance2 = displacement.square().sum(dim=-1)
        distance = torch.sqrt(distance2 + 1e-24)
        mask = ~torch.eye(natom, dtype=torch.bool, device=device)
        within = mask & (distance < self.cutoff)
        clamped = distance.clamp(max=self.cutoff)
        envelope = torch.where(
            within,
            0.5 * (1.0 + torch.cos(math.pi * clamped / self.cutoff)),
            torch.zeros_like(distance),
        )
        direction = (displacement / distance[..., None]) * mask[..., None]
        identity = torch.eye(3, dtype=dtype, device=device)
        traceless_dyad_flat = (
            (
                direction[..., :, None] * direction[..., None, :]
                - identity[None, None, :, :] / 3.0
            )
            * mask[..., None, None]
        ).reshape(natom, natom, 9)
        radial_arg = (distance[..., None] - self.centers) / self.radial_width
        radial = torch.exp(-radial_arg.square()) * envelope[..., None]

        s = self.embedding(z)
        v = torch.zeros((natom, 3, self.hidden_dim), dtype=dtype, device=device)
        t = torch.zeros((natom, 3, 3, self.hidden_dim), dtype=dtype, device=device)
        for layer in self.layers:
            s, v, t = layer(
                s, v, t, radial, envelope, direction, traceless_dyad_flat, identity
            )

        atoms = self.atom_head(s)
        charges = torch.cat(tuple(
            atoms[i, :_SHELLS[number]] for i, number in enumerate(numbers)
        ))
        charges = charges - charges.mean()
        dipoles = self.dipole_head(v).squeeze(-1)
        quadrupoles = self.quadrupole_head(t).squeeze(-1)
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

    def predict_cpu_numpy(
        self,
        structure: StructureInput,
        *,
        precision: str = "fp64",
    ) -> GFN2SCCState:
        """Evaluate the frozen CPU FP64 model with sparse-edge NumPy kernels.

        Reads current CPU weights on every call so weight updates cannot leave
        a stale cache behind. Only pairs within ``self.cutoff`` are evaluated
        and symmetric rank-2 tensors use packed 6-component storage. Setting
        ``precision="fp32"`` runs inner kernels in float32 and returns a strict
        float64 ``GFN2SCCState`` with exact float64 charge projection.
        """

        parameter = next(self.parameters())
        if (
            self.training
            or parameter.device.type != "cpu"
            or parameter.dtype != torch.float64
        ):
            raise ValueError("NumPy prediction requires an eval-mode CPU FP64 model")
        if precision not in {"fp64", "fp32"}:
            raise ValueError("precision must be 'fp64' or 'fp32'")
        dtype = np.float32 if precision == "fp32" else np.float64
        numbers = self._validate_structure(structure)
        natom = len(numbers)
        h = self.hidden_dim
        xyz = np.asarray(structure.positions, dtype=dtype)
        disp_all = xyz[None, :, :] - xyz[:, None, :]
        dist2_all = np.sum(disp_all * disp_all, axis=-1)
        cutoff = dtype(self.cutoff)
        within = dist2_all < (cutoff * cutoff)
        np.fill_diagonal(within, False)
        src, dst = np.nonzero(within)
        edge_count = int(src.size)
        counts = np.bincount(src, minlength=natom)
        active_atoms = np.flatnonzero(counts)
        if active_atoms.size:
            starts = np.cumsum(counts[active_atoms]) - counts[active_atoms]
        else:
            starts = np.empty(0, dtype=np.int64)

        id6 = np.array([1.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 0.0, 1.0 / 3.0], dtype=dtype)
        w6 = np.array([1.0, 2.0, 1.0, 2.0, 2.0, 1.0], dtype=dtype)[None, :, None]
        if edge_count:
            eps_d2 = dtype(1e-12 if precision == "fp32" else 1e-24)
            d_e = np.sqrt(dist2_all[src, dst] + eps_d2)
            env_e = dtype(0.5) * (
                dtype(1.0) + np.cos(dtype(math.pi / self.cutoff) * d_e)
            )
            env_quarter = env_e * dtype(0.25)
            dir_e = disp_all[src, dst] / d_e[:, None]
            dx, dy, dz = dir_e[:, 0], dir_e[:, 1], dir_e[:, 2]
            dyad6_e = (
                np.stack(
                    (dx * dx, dx * dy, dy * dy, dx * dz, dy * dz, dz * dz),
                    axis=-1,
                )
                - id6
            )
            centers = self.centers.detach().numpy().astype(dtype, copy=False)
            radial_arg = (d_e[:, None] - centers) * dtype(1.0 / self.radial_width)
            radial_e = np.exp(-(radial_arg * radial_arg)) * env_e[:, None]
        else:
            env_quarter = np.empty(0, dtype=dtype)
            dir_e = np.empty((0, 3), dtype=dtype)
            dyad6_e = np.empty((0, 6), dtype=dtype)
            radial_e = np.empty((0, self.radial_centers), dtype=dtype)

        def silu(values: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return values / (dtype(1.0) + np.exp(-values))

        def as_arr(tensor: torch.Tensor) -> np.ndarray:
            return tensor.detach().numpy().astype(dtype, copy=False)

        s = as_arr(self.embedding.weight)[numbers].copy()
        v = np.zeros((natom, 3, h), dtype=dtype)
        t6 = np.zeros((natom, 6, h), dtype=dtype)

        for layer in self.layers:
            if edge_count:
                w0 = as_arr(layer.edge_mlp[0].weight)
                b0 = as_arr(layer.edge_mlp[0].bias)
                w2 = as_arr(layer.edge_mlp[2].weight)
                b2 = as_arr(layer.edge_mlp[2].bias)
                p_src = s @ w0[:, :h].T + b0
                p_dst = s @ w0[:, h : 2 * h].T
                p_rad = radial_e @ w0[:, 2 * h :].T
                edge_hidden = silu(p_src[src] + p_dst[dst] + p_rad)
                edge_out = (edge_hidden @ w2.T + b2) * env_quarter[:, None]
                s[active_atoms] += np.add.reduceat(edge_out[:, :h], starts, axis=0)
                g_v_dir = edge_out[:, h : 2 * h]
                if layer.propagate_tensors:
                    g_v_prop = edge_out[:, 2 * h : 3 * h]
                    g_t_dir = edge_out[:, 3 * h : 4 * h]
                    g_t_prop = edge_out[:, 4 * h : 5 * h]
                    dv_e = (
                        g_v_dir[:, None, :] * dir_e[:, :, None]
                        + g_v_prop[:, None, :] * v[dst]
                    )
                    dt_e = (
                        g_t_dir[:, None, :] * dyad6_e[:, :, None]
                        + g_t_prop[:, None, :] * t6[dst]
                    )
                else:
                    g_t_dir = edge_out[:, 2 * h : 3 * h]
                    dv_e = g_v_dir[:, None, :] * dir_e[:, :, None]
                    dt_e = g_t_dir[:, None, :] * dyad6_e[:, :, None]
                v[active_atoms] += np.add.reduceat(dv_e, starts, axis=0)
                t6[active_atoms] += np.add.reduceat(dt_e, starts, axis=0)

            w_uw = np.vstack((
                as_arr(layer.mix_u.weight), as_arr(layer.mix_w.weight)
            ))
            uw_mixed = (v.reshape(natom * 3, h) @ w_uw.T).reshape(natom, 3, 2 * h)
            u, w = uw_mixed[:, :, :h], uw_mixed[:, :, h:]

            w_ab = np.vstack((
                as_arr(layer.mix_A.weight), as_arr(layer.mix_B.weight)
            ))
            ab_mixed = (t6.reshape(natom * 6, h) @ w_ab.T).reshape(natom, 6, 2 * h)
            a6, b6 = ab_mixed[:, :, :h], ab_mixed[:, :, h:]

            u_sq = np.sum(u * u, axis=1)
            w_sq = np.sum(w * w, axis=1)
            a_sq = np.sum(a6 * a6 * w6, axis=1)
            b_sq = np.sum(b6 * b6 * w6, axis=1)

            v_norm = np.sqrt(w_sq + dtype(1e-12)) - dtype(1e-6)
            t_norm = np.sqrt(b_sq + dtype(1e-12)) - dtype(1e-6)
            uv_scale = np.sqrt(u_sq + w_sq + dtype(1.0))
            ab_scale = np.sqrt(a_sq + b_sq + dtype(1.0))
            uv_dot = np.sum(u * w, axis=1) / uv_scale
            ab_dot = np.sum(a6 * b6 * w6, axis=1) / ab_scale

            u_w0 = as_arr(layer.update_mlp[0].weight)
            u_b0 = as_arr(layer.update_mlp[0].bias)
            u_w2 = as_arr(layer.update_mlp[2].weight)
            u_b2 = as_arr(layer.update_mlp[2].bias)
            gate_in = np.concatenate((s, v_norm, t_norm, uv_dot, ab_dot), axis=-1)
            gates = silu(gate_in @ u_w0.T + u_b0) @ u_w2.T + u_b2
            ds = gates[:, :h]
            a_vv = gates[:, h : 2 * h]
            a_vt = gates[:, 2 * h : 3 * h]
            a_tt = gates[:, 3 * h : 4 * h]
            a_tv = gates[:, 4 * h : 5 * h]

            a_norm_scale = np.sqrt(a_sq + dtype(1.0))
            wx, wy, wz = w[:, 0, :], w[:, 1, :], w[:, 2, :]
            cx = a6[:, 0, :] * wx + a6[:, 1, :] * wy + a6[:, 3, :] * wz
            cy = a6[:, 1, :] * wx + a6[:, 2, :] * wy + a6[:, 4, :] * wz
            cz = a6[:, 3, :] * wx + a6[:, 4, :] * wy + a6[:, 5, :] * wz
            t_contract_v = (
                np.stack((cx, cy, cz), axis=1) / a_norm_scale[:, None, :]
            )
            ux, uy, uz = u[:, 0, :], u[:, 1, :], u[:, 2, :]
            oxx, oyy, ozz = ux * wx, uy * wy, uz * wz
            tr3 = (oxx + oyy + ozz) * dtype(1.0 / 3.0)
            v_outer_v = (
                np.stack((
                    oxx - tr3,
                    dtype(0.5) * (ux * wy + uy * wx),
                    oyy - tr3,
                    dtype(0.5) * (ux * wz + uz * wx),
                    dtype(0.5) * (uy * wz + uz * wy),
                    ozz - tr3,
                ), axis=1)
                / uv_scale[:, None, :]
            )

            s = s + ds
            v = v + a_vv[:, None, :] * u + a_vt[:, None, :] * t_contract_v
            t6 = t6 + a_tt[:, None, :] * a6 + a_tv[:, None, :] * v_outer_v

        ah_w0 = as_arr(self.atom_head[0].weight)
        ah_b0 = as_arr(self.atom_head[0].bias)
        ah_w2 = as_arr(self.atom_head[2].weight)
        ah_b2 = as_arr(self.atom_head[2].bias)
        atoms = (silu(s @ ah_w0.T + ah_b0) @ ah_w2.T + ah_b2).astype(np.float64)
        charges = np.concatenate(tuple(
            atoms[i, :_SHELLS[number]] for i, number in enumerate(numbers)
        ))
        charges = charges - np.mean(charges)
        w_dip = as_arr(self.dipole_head.weight)
        w_quad = as_arr(self.quadrupole_head.weight)
        dipoles = (v.reshape(natom * 3, h) @ w_dip.T).reshape(natom, 3)
        six = (t6.reshape(natom * 6, h) @ w_quad.T).reshape(natom, 6)
        values = np.concatenate((
            charges,
            dipoles.astype(np.float64, copy=False).ravel(),
            six.astype(np.float64, copy=False).ravel(),
        ))
        if not np.isfinite(values).all():
            raise ValueError("initial-state prediction is non-finite")
        return GFN2SCCState(structure, values)

    def _native_weight_stamp(self) -> tuple[tuple[int, int, int], ...]:
        tensors = [
            self.centers,
            self.embedding.weight,
            self.atom_head[0].weight,
            self.atom_head[0].bias,
            self.atom_head[2].weight,
            self.atom_head[2].bias,
            self.dipole_head.weight,
            self.quadrupole_head.weight,
        ]
        for layer in self.layers:
            tensors.extend((
                layer.edge_mlp[0].weight,
                layer.edge_mlp[0].bias,
                layer.edge_mlp[2].weight,
                layer.edge_mlp[2].bias,
                layer.mix_u.weight,
                layer.mix_w.weight,
                layer.mix_A.weight,
                layer.mix_B.weight,
                layer.update_mlp[0].weight,
                layer.update_mlp[0].bias,
                layer.update_mlp[2].weight,
                layer.update_mlp[2].bias,
            ))
        return tuple(
            (id(tensor), int(tensor.data_ptr()), int(tensor._version))
            for tensor in tensors
        )

    def invalidate_cpu_native_cache(self) -> None:
        """Release any cached C++ inference plan owned by this model."""

        cached = self._native_predictor_cache
        self._native_predictor_cache = None
        if cached is not None:
            cached[1].close()

    def compile_cpu_native(
        self,
        *,
        precision: str = "fp64",
        library_path: str | Path | None = None,
        auto_build: bool = True,
        cxx: str | None = None,
        march_native: bool = True,
    ):
        """Compile a frozen C++17 fused CPU inference handle for repeated calls."""

        from .initial_state_native import CompiledLocalEquivariantPredictor

        return CompiledLocalEquivariantPredictor(
            self,
            precision=precision,
            library_path=library_path,
            auto_build=auto_build,
            cxx=cxx,
            march_native=march_native,
        )

    def predict_cpu_native(
        self,
        structure: StructureInput,
        *,
        precision: str = "fp64",
        library_path: str | Path | None = None,
        auto_build: bool = True,
        cxx: str | None = None,
        march_native: bool = True,
    ) -> GFN2SCCState:
        """Evaluate the frozen CPU FP64 model via the fused C++17 kernel.

        Caches the packed native plan across repeated calls and automatically
        rebuilds it if model parameters/buffers change version or storage, or
        if ``precision`` / library options change. Never falls back silently to
        NumPy if the C++ kernel cannot be built or loaded.
        """

        weight = self.embedding.weight
        if (
            self.training
            or weight.device.type != "cpu"
            or weight.dtype != torch.float64
        ):
            raise ValueError(
                "compiled native prediction requires an eval-mode CPU FP64 model"
            )
        lib_key = None if library_path is None else os.fspath(library_path)
        key = (
            precision,
            lib_key,
            cxx,
            bool(march_native),
            self._native_weight_stamp(),
        )
        cached = self._native_predictor_cache
        if cached is None or cached[0] != key or cached[1].closed:
            if cached is not None:
                cached[1].close()
                self._native_predictor_cache = None
            predictor = self.compile_cpu_native(
                precision=precision,
                library_path=library_path,
                auto_build=auto_build,
                cxx=cxx,
                march_native=march_native,
            )
            self._native_predictor_cache = (key, predictor)
        else:
            predictor = cached[1]
        return predictor.predict(structure)


InitialStateModel = GeometricInitialStateModel | LocalEquivariantInitialStateModel


def make_initial_state_model(
    architecture: str = "baseline-v1",
    *,
    hidden_dim: int = 32,
    radial_centers: int = 16,
    num_layers: int = 3,
    cutoff: float = 10.0,
) -> InitialStateModel:
    """Construct one explicitly named initial-state architecture."""

    if architecture in {"baseline", "baseline-v1"}:
        return GeometricInitialStateModel(
            hidden_dim=hidden_dim, radial_centers=radial_centers
        )
    if architecture == "local-equivariant-v1":
        return LocalEquivariantInitialStateModel(
            hidden_dim=hidden_dim,
            radial_centers=radial_centers,
            num_layers=num_layers,
            cutoff=cutoff,
        )
    raise ValueError(
        "unsupported initial-state architecture: "
        f"{architecture!r}; expected 'baseline-v1' or 'local-equivariant-v1'"
    )
