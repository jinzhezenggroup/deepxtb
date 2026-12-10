"""Train a reduced GFN2 SCC initial-state predictor on a real CUDA GPU."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .initial_state_bundle import (
    load_initial_state_bundle,
    save_initial_state_bundle,
)
from .initial_state_model import (
    IndexedSupervisedStateFrame,
    InitialStateModel,
    SupervisedStateDataset,
    SupervisedStateFrame,
    index_supervised_states,
    make_initial_state_model,
)
from .prediction import canonical_hash, file_hash

_QUAD_WEIGHTS = (1.0, 2.0, 1.0, 2.0, 2.0, 1.0)
StateFrame = SupervisedStateFrame | IndexedSupervisedStateFrame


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


def _normalization(frames: tuple[StateFrame, ...]) -> list[float]:
    """Fit rotationally invariant RMS block scales on train labels alone."""

    if not frames:
        raise ValueError("at least one PASS training label is required")
    total = np.zeros(3, dtype=np.float64)
    for item in frames:
        state = item.state
        values = torch.from_numpy(state.values.copy())
        total += _block_errors(
            values, torch.zeros_like(values), state.shell_count,
            item.frame.atomic_numbers.size,
        ).numpy()
    scales = np.sqrt(total / len(frames))
    return np.maximum(scales, 1e-8).tolist()


def _loss(
    model: InitialStateModel,
    frame: StateFrame,
    scale: torch.Tensor,
    block_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    structure = frame.frame.as_structure_input()
    output = model(structure)
    parameter = next(model.parameters())
    state = frame.state
    target = torch.as_tensor(
        state.values.copy(), device=parameter.device, dtype=parameter.dtype
    )
    error = _block_errors(
        output.values, target, output.shell_count, structure.atomic_numbers.size
    )
    normalized = error / scale.square()
    if block_weights is None:
        return normalized.mean()
    return (normalized * block_weights).sum() / block_weights.sum()


def _materialize_partition(
    frames: tuple[StateFrame, ...],
) -> tuple[SupervisedStateFrame, ...]:
    """Read and hash-verify each label once, keeping immutable arrays in RAM."""

    return tuple(
        item
        if isinstance(item, SupervisedStateFrame)
        else SupervisedStateFrame(item.frame, item.state, item.partition)
        for item in frames
    )


def _batch_loss(
    model: InitialStateModel,
    frames: list[StateFrame] | tuple[StateFrame, ...],
    scale: torch.Tensor,
    block_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if not hasattr(model, "forward_batch") or len(frames) <= 1:
        return torch.stack([
            _loss(model, item, scale, block_weights) for item in frames
        ]).mean()
    parameter = next(model.parameters())
    structures = [item.frame.as_structure_input() for item in frames]
    outputs = model.forward_batch(structures)
    inv_scale2 = 1.0 / scale.square()
    losses = []
    for output, item, structure in zip(outputs, frames, structures, strict=True):
        target = torch.as_tensor(
            item.state.values.copy(), device=parameter.device, dtype=parameter.dtype
        )
        error = _block_errors(
            output.values, target, output.shell_count, structure.atomic_numbers.size
        )
        normalized = error * inv_scale2
        if block_weights is None:
            losses.append(normalized.mean())
        else:
            losses.append((normalized * block_weights).sum() / block_weights.sum())
    return torch.stack(losses).mean()


@torch.no_grad()
def _mean_loss(
    model: InitialStateModel,
    frames: tuple[StateFrame, ...],
    scale: torch.Tensor,
    block_weights: torch.Tensor | None = None,
    *,
    batch_size: int = 16,
) -> float:
    if not frames:
        return math.nan
    if not hasattr(model, "forward_batch") or batch_size <= 1:
        return math.fsum(
            float(_loss(model, item, scale, block_weights).item()) for item in frames
        ) / len(frames)
    total = 0.0
    for start in range(0, len(frames), batch_size):
        chunk = frames[start : start + batch_size]
        total += float(
            _batch_loss(model, chunk, scale, block_weights).item()
        ) * len(chunk)
    return total / len(frames)


@torch.no_grad()
def _metrics(
    model: InitialStateModel,
    frames: tuple[StateFrame, ...],
    *,
    batch_size: int = 16,
) -> dict:
    if not frames:
        return {"passed": 0, "shell_rmse_e": None,
                "dipole_rmse_e_bohr": None, "quadrupole_rmse_e_bohr2": None,
                "max_abs_shell_charge_sum_e": None}
    errors = np.zeros(3, dtype=np.float64)
    charge_error = 0.0
    use_batch = hasattr(model, "forward_batch") and batch_size > 1
    step = batch_size if use_batch else 1
    for start in range(0, len(frames), step):
        chunk = frames[start : start + step]
        structures = [item.frame.as_structure_input() for item in chunk]
        outputs = (
            model.forward_batch(structures)
            if use_batch and len(chunk) > 1
            else [model(st) for st in structures]
        )
        for item, structure, output in zip(chunk, structures, outputs, strict=True):
            state = item.state
            target = torch.as_tensor(
                state.values.copy(), device=output.values.device,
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


def _save_checkpoint(target: Path, payload: dict, *, epoch: int,
                     cursor: int, updates: int) -> None:
    """Publish a complete immutable checkpoint before advancing latest.json."""

    name = f"checkpoint-{updates:08d}-{epoch:04d}-{cursor:06d}.pt"
    path = target / name
    temporary = target / (name + ".tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(path)
    torch.save(payload, temporary)
    os.replace(temporary, path)
    latest = {"format": "deepxtb.initial_state_checkpoint", "version": 1,
              "file": name, "sha256": file_hash(path), "epoch": epoch,
              "cursor": cursor, "updates": updates}
    pointer = target / "latest.json"
    pending = target / "latest.json.tmp"
    pending.write_text(json.dumps(latest, sort_keys=True, allow_nan=False) + "\n")
    os.replace(pending, pointer)


def _load_checkpoint(target: Path, identity_sha256: str,
                     train_count: int) -> dict:
    latest = json.loads((target / "latest.json").read_text(encoding="utf-8"))
    if not isinstance(latest, dict) or set(latest) != {
        "format", "version", "file", "sha256", "epoch", "cursor", "updates",
    } or (
        latest["format"] != "deepxtb.initial_state_checkpoint"
        or latest["version"] != 1
    ):
        raise ValueError("invalid initial-state checkpoint pointer")
    name = latest["file"]
    if not isinstance(name, str) or re.fullmatch(
        r"checkpoint-[0-9]{8}-[0-9]{4}-[0-9]{6}\.pt", name
    ) is None:
        raise ValueError("invalid initial-state checkpoint filename")
    path = (target / name).resolve(strict=True)
    if path.parent != target.resolve() or file_hash(path) != latest["sha256"]:
        raise ValueError("initial-state checkpoint hash mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("identity_sha256") != identity_sha256
    ):
        raise ValueError("initial-state checkpoint input/config identity mismatch")
    if any(payload.get(key) != latest[key] for key in ("epoch", "cursor", "updates")):
        raise ValueError("initial-state checkpoint position mismatch")
    if not 0 <= payload["cursor"] <= train_count or payload["updates"] < 0:
        raise ValueError("initial-state checkpoint position is invalid")
    permutation = payload.get("permutation")
    if not isinstance(permutation, list) or (
        permutation != [] or payload["cursor"] != 0
    ) and sorted(permutation) != list(range(train_count)):
        raise ValueError("initial-state checkpoint sampler is invalid")
    return payload


def _scheduled_learning_rate(
    base_lr: float,
    *,
    epoch: int,
    total_epochs: int,
    schedule: str,
    warmup_epochs: int = 0,
) -> float:
    """Return the deterministic learning rate for one 1-based epoch."""

    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be nonnegative")
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return float(base_lr) * (epoch / warmup_epochs)
    if schedule == "constant" or total_epochs <= 1:
        return float(base_lr)
    if schedule == "cosine":
        eff_total = max(total_epochs - warmup_epochs, 1)
        eff_epoch = epoch - warmup_epochs
        progress = (eff_epoch - 1) / max(eff_total - 1, 1) if eff_total > 1 else 1.0
        min_lr = 0.01 * float(base_lr)
        return min_lr + 0.5 * (float(base_lr) - min_lr) * (
            1.0 + math.cos(math.pi * progress)
        )
    raise ValueError(f"unsupported lr_schedule: {schedule!r}")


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
    architecture: str = "baseline-v1",
    num_layers: int = 3,
    cutoff: float = 10.0,
    lr_channels: int = 8,
    grad_clip: float | None = None,
    lr_schedule: str = "constant",
    warmup_epochs: int = 0,
    weight_decay: float = 0.0,
    block_loss_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    batch_size: int = 16,
    shuffle: bool = True,
    checkpoint_every: int = 100,
    resume: bool = False,
    stop_after_epoch: int | None = None,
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
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    if stop_after_epoch is not None and (
        type(stop_after_epoch) is not int or not 1 <= stop_after_epoch < epochs
    ):
        raise ValueError("stop_after_epoch must precede the final epoch")
    if not isinstance(learning_rate, (float, int)) or (
        not math.isfinite(learning_rate) or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive")
    if architecture == "baseline":
        architecture = "baseline-v1"
    if architecture not in {
        "baseline-v1", "local-equivariant-v1", "local-equivariant-v2",
    }:
        raise ValueError(
            "architecture must be 'baseline-v1', 'local-equivariant-v1', "
            "or 'local-equivariant-v2'"
        )
    if type(lr_channels) is not int or lr_channels < 1:
        raise ValueError("lr_channels must be a positive integer")
    if grad_clip is not None and (
        not isinstance(grad_clip, (float, int))
        or isinstance(grad_clip, bool)
        or not math.isfinite(grad_clip)
        or grad_clip <= 0
    ):
        raise ValueError("grad_clip must be a finite positive number")
    if lr_schedule not in {"constant", "cosine"}:
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    if type(warmup_epochs) is not int or warmup_epochs < 0 or warmup_epochs >= epochs:
        raise ValueError("warmup_epochs must be an integer in [0, epochs)")
    if (
        not isinstance(weight_decay, (float, int))
        or isinstance(weight_decay, bool)
        or not math.isfinite(weight_decay)
        or weight_decay < 0
    ):
        raise ValueError("weight_decay must be finite and nonnegative")
    weights_tuple = tuple(float(w) for w in block_loss_weights)
    if len(weights_tuple) != 3 or any(
        not math.isfinite(w) or w <= 0 for w in weights_tuple
    ):
        raise ValueError("block_loss_weights must be three finite positive numbers")
    try:
        selected = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("training device must be cuda or cuda:N") from error
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("real CUDA GPU is required for initial-state training")
    if selected.index is not None and selected.index >= torch.cuda.device_count():
        raise ValueError("requested CUDA device index is unavailable")
    torch.use_deterministic_algorithms(True)
    dataset: SupervisedStateDataset = index_supervised_states(
        geometry_manifest, label_manifest,
        expected_library_sha256=expected_library_sha256,
        expected_source_commit=expected_source_commit,
    )
    _require_usable_partitions(dataset)
    target = Path(output)
    if target.exists() and not resume:
        raise FileExistsError(target)
    if resume and not target.is_dir():
        raise ValueError("resume requires an existing output directory")
    if not resume:
        target.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_initial_state_model(
        architecture,
        hidden_dim=hidden_dim,
        radial_centers=radial_centers,
        num_layers=num_layers,
        cutoff=cutoff,
        lr_channels=lr_channels,
    ).to(selected)
    parameter = next(model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype != torch.float64:
        raise RuntimeError("actual initial-state model is not CUDA FP64")
    # Materialize verified immutable labels in RAM once to avoid repeated disk
    # reads and redundant SHA-256 hashing across epochs.
    train_frames = _materialize_partition(dataset.partitions["train"])
    val_frames = _materialize_partition(dataset.partitions["validation"])
    test_frames = _materialize_partition(dataset.partitions["test"])
    scales = _normalization(train_frames)
    scale = torch.as_tensor(scales, device=selected, dtype=torch.float64)
    block_weights_tensor = (
        None
        if weights_tuple == (1.0, 1.0, 1.0)
        else torch.as_tensor(weights_tuple, device=selected, dtype=torch.float64)
    )
    if weight_decay > 0.0:
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        optimizer_name = "AdamW"
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
        optimizer_name = "Adam"
    history = []
    best_loss = math.inf
    best_state = None
    best_epoch = None
    updates = 0
    sampler = torch.Generator(device="cpu").manual_seed(seed)
    train_count = len(train_frames)
    train_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(selected)
    elapsed_before = 0.0
    prior_peak_bytes = 0
    optimization_contract = {
        "code_commit": code_commit,
        "geometry_identity": dataset.geometry_identity,
        "label_manifest_sha256": dataset.label_manifest_sha256,
        "split_sha256": canonical_hash(dataset.splits),
        "label_provenance": dataset.provenance,
        "uv_lock_sha256": file_hash(Path(__file__).resolve().parents[1] / "uv.lock"),
        "seed": seed, "epochs": epochs, "learning_rate": float(learning_rate),
        "hidden_dim": hidden_dim, "radial_centers": radial_centers,
        "batch_size": batch_size, "shuffle": shuffle,
        "checkpoint_every": checkpoint_every,
        "normalization": scales,
    }
    if architecture != "baseline-v1":
        optimization_contract["architecture"] = architecture
        optimization_contract["num_layers"] = num_layers
        optimization_contract["cutoff"] = float(cutoff)
    if architecture == "local-equivariant-v2":
        optimization_contract["lr_channels"] = lr_channels
    if grad_clip is not None:
        optimization_contract["grad_clip"] = float(grad_clip)
    if lr_schedule != "constant":
        optimization_contract["lr_schedule"] = lr_schedule
    if warmup_epochs > 0:
        optimization_contract["warmup_epochs"] = warmup_epochs
    if weight_decay > 0.0:
        optimization_contract["weight_decay"] = float(weight_decay)
    if weights_tuple != (1.0, 1.0, 1.0):
        optimization_contract["block_loss_weights"] = list(weights_tuple)
    contract_hash = canonical_hash(optimization_contract)
    if resume:
        saved = _load_checkpoint(target, contract_hash, train_count)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], selected)
        sampler.set_state(saved["sampler_rng"])
        history = saved["history"]
        best_loss, best_epoch, best_state = (
            saved["best_loss"], saved["best_epoch"], saved["best_state"]
        )
        updates = saved["updates"]
        start_epoch = saved["epoch"]
        cursor = saved["cursor"]
        permutation = saved["permutation"]
        accumulated_loss = saved["accumulated_loss"]
        elapsed_before = saved["elapsed_seconds"]
        prior_peak_bytes = saved["peak_memory_bytes"]
    else:
        start_epoch, cursor = 1, 0
        permutation = []
        accumulated_loss = 0.0
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_lr = _scheduled_learning_rate(
            float(learning_rate),
            epoch=epoch,
            total_epochs=epochs,
            schedule=lr_schedule,
            warmup_epochs=warmup_epochs,
        )
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr
        if not permutation:
            permutation = (torch.randperm(train_count, generator=sampler).tolist()
                           if shuffle else list(range(train_count)))
        while cursor < train_count:
            indices = permutation[cursor:cursor + batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_items = [train_frames[index] for index in indices]
            batch_loss = _batch_loss(
                model, batch_items, scale, block_weights_tensor
            )
            if not torch.isfinite(batch_loss):
                raise ValueError(f"training loss is non-finite at epoch {epoch}")
            batch_loss.backward()
            if any(
                item.grad is None or not torch.isfinite(item.grad).all()
                or item.grad.dtype != torch.float64 or item.grad.device.type != "cuda"
                for item in model.parameters()
            ):
                raise ValueError(f"training gradient is invalid at epoch {epoch}")
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            before_update = [item.detach().clone() for item in model.parameters()]
            optimizer.step()
            if any(not torch.isfinite(item).all() for item in model.parameters()):
                raise ValueError(f"training update is invalid at epoch {epoch}")
            if not any(
                not torch.equal(previous, current)
                for previous, current in zip(
                    before_update, model.parameters(), strict=True
                )
            ):
                raise ValueError(
                    f"optimizer did not update CUDA FP64 parameters at epoch {epoch}"
                )
            if any(
                state[name].device.type != "cuda" or state[name].dtype != torch.float64
                for state in optimizer.state.values()
                for name in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("Adam moments are not CUDA FP64")
            accumulated_loss += float(batch_loss.item()) * len(indices)
            cursor += len(indices)
            updates += 1
            if updates % checkpoint_every == 0 and cursor < train_count:
                _save_checkpoint(target, {
                    "identity_sha256": contract_hash, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(selected),
                    "sampler_rng": sampler.get_state(), "epoch": epoch,
                    "cursor": cursor, "updates": updates,
                    "permutation": permutation, "accumulated_loss": accumulated_loss,
                    "history": history, "best_loss": best_loss,
                    "best_epoch": best_epoch, "best_state": best_state,
                    "elapsed_seconds": elapsed_before + time.monotonic() - train_start,
                    "peak_memory_bytes": max(prior_peak_bytes,
                                             torch.cuda.max_memory_allocated(selected)),
                }, epoch=epoch, cursor=cursor, updates=updates)
        training_loss = accumulated_loss / train_count
        model.eval()
        validation_loss = _mean_loss(
            model, val_frames, scale, block_weights_tensor, batch_size=batch_size
        )
        if not math.isfinite(validation_loss):
            raise ValueError(f"validation loss is non-finite at epoch {epoch}")
        history.append({
            "epoch": epoch, "train_loss": training_loss,
            "validation_loss": validation_loss,
        })
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        cursor, permutation, accumulated_loss = 0, [], 0.0
        _save_checkpoint(target, {
            "identity_sha256": contract_hash, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(selected),
            "sampler_rng": sampler.get_state(), "epoch": epoch + 1,
            "cursor": cursor, "updates": updates,
            "permutation": permutation, "accumulated_loss": accumulated_loss,
            "history": history, "best_loss": best_loss,
            "best_epoch": best_epoch, "best_state": best_state,
            "elapsed_seconds": elapsed_before + time.monotonic() - train_start,
            "peak_memory_bytes": max(prior_peak_bytes,
                                     torch.cuda.max_memory_allocated(selected)),
        }, epoch=epoch + 1, cursor=cursor, updates=updates)
        if stop_after_epoch == epoch:
            return {"status": "IN_PROGRESS", "epoch": epoch, "updates": updates,
                    "checkpoint": str(target / "latest.json")}
    assert best_state is not None and best_epoch is not None
    training_seconds = elapsed_before + time.monotonic() - train_start
    peak_memory_bytes = max(prior_peak_bytes,
                            torch.cuda.max_memory_allocated(selected))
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
        "optimizer_updates": updates,
        "training_seconds": training_seconds,
        "training_frames_per_second": train_count * epochs / training_seconds,
        "peak_cuda_memory_bytes": peak_memory_bytes,
    }
    optimization_meta: dict = {
        "epochs": epochs, "learning_rate": float(learning_rate),
        "optimizer": optimizer_name, "selection": "minimum_validation_loss",
        "architecture": architecture,
        "lr_schedule": lr_schedule,
        "grad_clip": float(grad_clip) if grad_clip is not None else None,
        "batch_size": batch_size, "shuffle": shuffle,
        "checkpoint_every_updates": checkpoint_every,
        "optimizer_updates": updates,
        "ragged_batch_rule": "per_frame_forward_then_mean_loss",
    }
    if warmup_epochs > 0:
        optimization_meta["warmup_epochs"] = warmup_epochs
    if weight_decay > 0.0:
        optimization_meta["weight_decay"] = float(weight_decay)
    if weights_tuple != (1.0, 1.0, 1.0):
        optimization_meta["block_loss_weights"] = list(weights_tuple)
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
        "optimization": optimization_meta,
    }
    bundle_path = save_initial_state_bundle(
        model, target / "best", training_identity=identity,
        validation_loss=best_loss,
    )
    reloaded = load_initial_state_bundle(
        bundle_path, device=selected, expected_training_identity=identity,
    )
    with torch.no_grad():
        if hasattr(model, "forward_batch"):
            reload_delta = 0.0
            for start in range(0, len(train_frames), batch_size):
                chunk = train_frames[start : start + batch_size]
                sts = [item.frame.as_structure_input() for item in chunk]
                left_out = model.forward_batch(sts)
                right_out = reloaded.model.forward_batch(sts)
                for left, right in zip(left_out, right_out, strict=True):
                    reload_delta = max(
                        reload_delta,
                        float((left.values - right.values).abs().max().item()),
                    )
        else:
            reload_delta = max(
                float((
                    model(item.frame.as_structure_input()).values
                    - reloaded.model(item.frame.as_structure_input()).values
                ).abs().max().item())
                for item in train_frames
            )
    if reload_delta > 1e-12:
        raise ValueError("reloaded initial-state model changed predictions")
    partition_frames = {
        "train": train_frames, "validation": val_frames, "test": test_frames,
    }
    metrics = {
        partition: {
            **dataset.coverage[partition],
            **_metrics(
                reloaded.model, partition_frames[partition], batch_size=batch_size
            ),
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
        "optimizer_updates": updates,
        "checkpoint": str(target / "latest.json"),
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
    parser.add_argument(
        "--architecture",
        choices=("baseline-v1", "local-equivariant-v1", "local-equivariant-v2"),
        default="baseline-v1",
    )
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--cutoff", type=float, default=10.0)
    parser.add_argument("--lr-channels", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="constant"
    )
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--block-loss-weights",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 1.0),
        metavar=("W_Q", "W_DIP", "W_QUAD"),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=100,
                        help="optimizer updates between atomic checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int,
                        help="write a resumable checkpoint before the final epoch")
    parser.add_argument("--expected-library-sha256")
    parser.add_argument("--expected-source-commit")
    args = parser.parse_args()
    result = run_training(
        args.geometry_manifest, args.label_manifest, args.output,
        code_commit=args.code_commit, device=args.device, epochs=args.epochs,
        learning_rate=args.learning_rate, seed=args.seed,
        hidden_dim=args.hidden_dim, radial_centers=args.radial_centers,
        architecture=args.architecture, num_layers=args.num_layers,
        cutoff=args.cutoff, lr_channels=args.lr_channels,
        grad_clip=args.grad_clip, lr_schedule=args.lr_schedule,
        warmup_epochs=args.warmup_epochs, weight_decay=args.weight_decay,
        block_loss_weights=tuple(args.block_loss_weights),
        batch_size=args.batch_size, shuffle=not args.no_shuffle,
        checkpoint_every=args.checkpoint_every, resume=args.resume,
        stop_after_epoch=args.stop_after_epoch,
        expected_library_sha256=args.expected_library_sha256,
        expected_source_commit=args.expected_source_commit,
    )
    print(json.dumps({
        "status": result["status"], "best_epoch": result.get("best_epoch"),
        "metrics": result.get("metrics"),
        "bundle_manifest": result.get("bundle_manifest"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
