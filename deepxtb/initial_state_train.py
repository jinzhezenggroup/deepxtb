"""Train a reduced GFN2 SCC initial-state predictor on a real CUDA GPU."""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from .initial_state_bundle import (
    load_initial_state_bundle,
    save_initial_state_bundle,
)
from .initial_state_model import (
    GeometricInitialStateModel,
    SupervisedStateDataset,
    SupervisedStateFrame,
    load_supervised_states,
)
from .prediction import canonical_hash, file_hash

_QUAD_WEIGHTS = (1.0, 2.0, 1.0, 2.0, 2.0, 1.0)


def _require_usable_partitions(dataset: SupervisedStateDataset) -> None:
    for partition in ("train", "validation", "test"):
        if not dataset.partitions[partition]:
            raise ValueError(
                f"at least one PASS {partition} label is required"
            )


def _require_clean_source(code_commit: str) -> None:
    root = Path(__file__).resolve().parents[1]
    try:
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("training requires an exact Git checkout") from error
    if actual != code_commit or status:
        raise RuntimeError("training requires the requested clean code commit")


def _blocks(values: torch.Tensor, shell_count: int, natom: int):
    return (
        values[:shell_count],
        values[shell_count : shell_count + 3 * natom].reshape(natom, 3),
        values[shell_count + 3 * natom :].reshape(natom, 6),
    )


def _block_errors(
    predicted: torch.Tensor, target: torch.Tensor, shell_count: int, natom: int,
) -> torch.Tensor:
    q, dipole, quadrupole = _blocks(predicted - target, shell_count, natom)
    weights = torch.as_tensor(
        _QUAD_WEIGHTS, device=predicted.device, dtype=predicted.dtype
    )
    return torch.stack((
        q.square().mean(),
        dipole.square().sum() / (3 * natom),
        (quadrupole.square() * weights).sum() / (9 * natom),
    ))


def _normalization(frames: tuple[SupervisedStateFrame, ...]) -> list[float]:
    """Fit rotationally invariant RMS block scales on train labels alone."""

    if not frames:
        raise ValueError("at least one PASS training label is required")
    total = np.zeros(3, dtype=np.float64)
    for item in frames:
        values = torch.from_numpy(item.state.values.copy())
        total += _block_errors(
            values, torch.zeros_like(values), item.state.shell_count,
            item.frame.atomic_numbers.size,
        ).numpy()
    scales = np.sqrt(total / len(frames))
    return np.maximum(scales, 1e-8).tolist()


def _loss(
    model: GeometricInitialStateModel,
    frame: SupervisedStateFrame,
    scale: torch.Tensor,
) -> torch.Tensor:
    structure = frame.frame.as_structure_input()
    output = model(structure)
    parameter = next(model.parameters())
    target = torch.as_tensor(
        frame.state.values.copy(), device=parameter.device, dtype=parameter.dtype
    )
    error = _block_errors(
        output.values, target, output.shell_count, structure.atomic_numbers.size
    )
    return (error / scale.square()).mean()


@torch.no_grad()
def _mean_loss(
    model: GeometricInitialStateModel,
    frames: tuple[SupervisedStateFrame, ...], scale: torch.Tensor,
) -> float:
    if not frames:
        return math.nan
    return math.fsum(
        float(_loss(model, item, scale).item()) for item in frames
    ) / len(frames)


@torch.no_grad()
def _metrics(
    model: GeometricInitialStateModel,
    frames: tuple[SupervisedStateFrame, ...],
) -> dict:
    if not frames:
        return {"passed": 0, "shell_rmse_e": None,
                "dipole_rmse_e_bohr": None, "quadrupole_rmse_e_bohr2": None,
                "max_abs_shell_charge_sum_e": None}
    errors = np.zeros(3, dtype=np.float64)
    charge_error = 0.0
    for item in frames:
        structure = item.frame.as_structure_input()
        output = model(structure)
        target = torch.as_tensor(
            item.state.values.copy(), device=output.values.device,
            dtype=output.values.dtype,
        )
        errors += _block_errors(
            output.values, target, output.shell_count, structure.atomic_numbers.size
        ).cpu().numpy()
        charge_error = max(charge_error, abs(float(
            output.values[: output.shell_count].sum().item()
        )))
        # This also checks that a fresh structure can consume the predicted v1
        # representation without performing a native SCC calculation.
        output.to_native(structure)
    rmse = np.sqrt(errors / len(frames))
    return {
        "passed": len(frames),
        "shell_rmse_e": float(rmse[0]),
        "dipole_rmse_e_bohr": float(rmse[1]),
        "quadrupole_rmse_e_bohr2": float(rmse[2]),
        "max_abs_shell_charge_sum_e": charge_error,
    }


def run_training(
    geometry_manifest: str | Path,
    label_manifest: str | Path,
    output: str | Path,
    *,
    code_commit: str,
    device: str = "cuda",
    epochs: int = 100,
    learning_rate: float = 1e-3,
    seed: int = 17,
    hidden_dim: int = 32,
    radial_centers: int = 16,
    expected_library_sha256: str | None = None,
    expected_source_commit: str | None = None,
) -> dict:
    """Fit on train, select on validation, then score held-out molecules once."""

    if re.fullmatch(r"[0-9a-f]{40}", code_commit) is None:
        raise ValueError("code_commit must be a 40-character lowercase Git SHA")
    _require_clean_source(code_commit)
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(learning_rate, (float, int)) or (
        not math.isfinite(learning_rate) or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive")
    try:
        selected = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("training device must be cuda or cuda:N") from error
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("real CUDA GPU is required for initial-state training")
    if selected.index is not None and selected.index >= torch.cuda.device_count():
        raise ValueError("requested CUDA device index is unavailable")
    dataset: SupervisedStateDataset = load_supervised_states(
        geometry_manifest, label_manifest,
        expected_library_sha256=expected_library_sha256,
        expected_source_commit=expected_source_commit,
    )
    _require_usable_partitions(dataset)
    target = Path(output)
    if target.exists():
        raise FileExistsError(target)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = GeometricInitialStateModel(
        hidden_dim=hidden_dim, radial_centers=radial_centers
    ).to(selected)
    parameter = next(model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype != torch.float64:
        raise RuntimeError("actual initial-state model is not CUDA FP64")
    scales = _normalization(dataset.partitions["train"])
    scale = torch.as_tensor(scales, device=selected, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    history = []
    best_loss = math.inf
    best_state = None
    best_epoch = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = [_loss(model, item, scale) for item in dataset.partitions["train"]]
        training_loss = torch.stack(losses).mean()
        if not torch.isfinite(training_loss):
            raise ValueError(f"training loss is non-finite at epoch {epoch}")
        training_loss.backward()
        if any(
            parameter.grad is None or not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise ValueError(f"training gradient is invalid at epoch {epoch}")
        optimizer.step()
        model.eval()
        validation_loss = _mean_loss(model, dataset.partitions["validation"], scale)
        if not math.isfinite(validation_loss):
            raise ValueError(f"validation loss is non-finite at epoch {epoch}")
        history.append({
            "epoch": epoch, "train_loss": float(training_loss.item()),
            "validation_loss": validation_loss,
        })
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None and best_epoch is not None
    model.load_state_dict(best_state)
    model.eval()
    execution = {
        "requested_device": device,
        "actual_device": str(parameter.device),
        "actual_dtype": str(parameter.dtype).removeprefix("torch."),
        "gpu_name": torch.cuda.get_device_name(selected),
        "torch_version": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "uv_lock_sha256": file_hash(
            Path(__file__).resolve().parents[1] / "uv.lock"
        ),
        "native_scc_during_training": False,
    }
    identity = {
        "code_commit": code_commit,
        "geometry_identity": dataset.geometry_identity,
        "label_manifest_sha256": dataset.label_manifest_sha256,
        "split_sha256": canonical_hash(dataset.splits),
        "label_provenance": dataset.provenance,
        "execution": execution,
        "seed": seed,
        "normalization": {
            "source": "train_PASS_only",
            "block_rms": scales,
            "floor": 1e-8,
            "quadrupole_offdiagonal_weight": 2,
        },
        "optimization": {
            "epochs": epochs, "learning_rate": float(learning_rate),
            "optimizer": "Adam", "selection": "minimum_validation_loss",
        },
    }
    target.mkdir(parents=True, exist_ok=False)
    bundle_path = save_initial_state_bundle(
        model, target / "best", training_identity=identity,
        validation_loss=best_loss,
    )
    reloaded = load_initial_state_bundle(
        bundle_path, device=selected, expected_training_identity=identity,
    )
    with torch.no_grad():
        reload_delta = max(
            float((
                model(item.frame.as_structure_input()).values
                - reloaded.model(item.frame.as_structure_input()).values
            ).abs().max().item())
            for item in dataset.partitions["train"]
        )
    if reload_delta > 1e-12:
        raise ValueError("reloaded initial-state model changed predictions")
    metrics = {
        partition: {
            **dataset.coverage[partition],
            **_metrics(reloaded.model, dataset.partitions[partition]),
        }
        for partition in ("train", "validation", "test")
    }
    result = {
        "format": "deepxtb.initial_state_training", "version": 1,
        "status": "PASS", "identity": identity, "coverage": dataset.coverage,
        "molecule_counts": {
            partition: len({
                row["group_id"] for row in dataset.records
                if row["partition"] == partition
            })
            for partition in ("train", "validation", "test")
        },
        "failed_labels": [row for row in dataset.records if row["status"] == "FAIL"],
        "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "reload_max_abs_difference": reload_delta,
        "epochs": history, "metrics": metrics,
        "default_guess_error": {
            "status": "UNAVAILABLE",
            "reason": "native API does not export the pre-SCC SAD state",
        },
        "test_used_for_training_or_selection": False,
        "bundle_manifest": str(bundle_path),
        "bundle_manifest_sha256": file_hash(bundle_path),
    }
    (target / "history.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry_manifest", type=Path)
    parser.add_argument("label_manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--radial-centers", type=int, default=16)
    parser.add_argument("--expected-library-sha256")
    parser.add_argument("--expected-source-commit")
    args = parser.parse_args()
    result = run_training(
        args.geometry_manifest, args.label_manifest, args.output,
        code_commit=args.code_commit, device=args.device, epochs=args.epochs,
        learning_rate=args.learning_rate, seed=args.seed,
        hidden_dim=args.hidden_dim, radial_centers=args.radial_centers,
        expected_library_sha256=args.expected_library_sha256,
        expected_source_commit=args.expected_source_commit,
    )
    print(json.dumps({
        "status": result["status"], "best_epoch": result["best_epoch"],
        "metrics": result["metrics"], "bundle_manifest": result["bundle_manifest"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
