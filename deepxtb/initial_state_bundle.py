"""Safe JSON/NPZ artifact for the geometry-only GFN2 initial-state predictor."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .initial_state_model import (
    GeometricInitialStateModel,
    InitialStateModel,
    LocalEquivariantInitialStateModel,
    LocalEquivariantV2InitialStateModel,
    make_initial_state_model,
)
from .prediction import canonical_hash, file_hash

_FORMAT = "deepxtb.geometric_gfn2_initial_state"
_LOCAL_EQUIVARIANT_FORMAT = (
    "deepxtb.geometric_gfn2_initial_state_local_equivariant"
)
_LOCAL_EQUIVARIANT_V2_FORMAT = (
    "deepxtb.geometric_gfn2_initial_state_local_equivariant_v2"
)


@dataclass(frozen=True)
class InitialStateBundle:
    model: InitialStateModel
    manifest: dict[str, Any]


def save_initial_state_bundle(
    model: InitialStateModel,
    output: str | Path,
    *,
    training_identity: dict[str, Any],
    validation_loss: float,
) -> Path:
    """Store FP64 parameters without pickle and bind them to training lineage."""

    if not isinstance(
        model,
        (
            GeometricInitialStateModel,
            LocalEquivariantInitialStateModel,
            LocalEquivariantV2InitialStateModel,
        ),
    ):
        raise TypeError("model must be a supported initial-state model")
    if not np.isfinite(validation_loss) or validation_loss < 0:
        raise ValueError("validation_loss must be finite and nonnegative")
    if not isinstance(training_identity, dict) or not {
        "geometry_identity", "label_manifest_sha256", "split_sha256",
        "label_provenance", "execution", "seed", "normalization",
    } <= training_identity.keys():
        raise ValueError("training identity is incomplete")
    parameter = next(model.parameters())
    if parameter.dtype != torch.float64:
        raise ValueError("initial-state artifact requires float64 parameters")
    state = model.state_dict()
    weights: dict[str, np.ndarray] = {}
    for name, tensor in state.items():
        if tensor.dtype != torch.float64 or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid FP64 model tensor: {name}")
        weights[name] = tensor.detach().cpu().numpy().copy()
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    weight_path = target / "weights.npz"
    np.savez_compressed(weight_path, **weights)
    if isinstance(model, GeometricInitialStateModel):
        format_name = _FORMAT
        model_config: dict[str, Any] = {
            "hidden_dim": model.hidden_dim,
            "radial_centers": model.radial_centers,
        }
    elif isinstance(model, LocalEquivariantInitialStateModel):
        format_name = _LOCAL_EQUIVARIANT_FORMAT
        model_config = {
            "hidden_dim": model.hidden_dim,
            "radial_centers": model.radial_centers,
            "num_layers": model.num_layers,
            "cutoff": model.cutoff,
        }
    else:
        format_name = _LOCAL_EQUIVARIANT_V2_FORMAT
        model_config = {
            "hidden_dim": model.hidden_dim,
            "radial_centers": model.radial_centers,
            "num_layers": model.num_layers,
            "cutoff": model.cutoff,
            "lr_channels": model.lr_channels,
        }
    manifest = {
        "format": format_name, "version": 1,
        "model_config": model_config,
        "dtype": "float64", "weights_file": "weights.npz",
        "weights_sha256": file_hash(weight_path),
        "training_identity": training_identity,
        "training_identity_sha256": canonical_hash(training_identity),
        "validation_loss": float(validation_loss),
    }
    path = target / "manifest.json"
    path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_initial_state_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_training_identity: dict[str, Any] | None = None,
) -> InitialStateBundle:
    """Strictly reconstruct a CPU/GPU FP64 model without executable loading."""

    try:
        selected_device = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("bundle device must be cpu or cuda[:N]") from error
    if selected_device.type not in {"cpu", "cuda"}:
        raise ValueError("bundle device must be cpu or cuda[:N]")
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested bundle CUDA device is unavailable")
    source = Path(path)
    if source.is_dir():
        source = source / "manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {
            "format", "version", "model_config", "dtype", "weights_file",
            "weights_sha256", "training_identity", "training_identity_sha256",
            "validation_loss",
        }
        or manifest["format"] not in {
            _FORMAT, _LOCAL_EQUIVARIANT_FORMAT, _LOCAL_EQUIVARIANT_V2_FORMAT,
        }
        or manifest["version"] != 1
    ):
        raise ValueError("unsupported initial-state bundle manifest")
    config = manifest["model_config"]
    if manifest["format"] == _FORMAT:
        architecture = "baseline-v1"
        if not isinstance(config, dict) or set(config) != {
            "hidden_dim", "radial_centers",
        }:
            raise ValueError("invalid initial-state model configuration")
        if any(type(value) is not int or value < 1 for value in config.values()):
            raise ValueError("invalid initial-state model dimensions")
    elif manifest["format"] == _LOCAL_EQUIVARIANT_FORMAT:
        architecture = "local-equivariant-v1"
        if not isinstance(config, dict) or set(config) != {
            "hidden_dim", "radial_centers", "num_layers", "cutoff",
        }:
            raise ValueError("invalid initial-state model configuration")
        if any(
            type(config[key]) is not int or config[key] < 1
            for key in ("hidden_dim", "radial_centers", "num_layers")
        ):
            raise ValueError("invalid initial-state model dimensions")
        cutoff = config["cutoff"]
        if (
            type(cutoff) not in (int, float)
            or not math.isfinite(cutoff)
            or cutoff <= 0.5
        ):
            raise ValueError("invalid initial-state model cutoff")
    else:
        architecture = "local-equivariant-v2"
        if not isinstance(config, dict) or set(config) != {
            "hidden_dim", "radial_centers", "num_layers", "cutoff", "lr_channels",
        }:
            raise ValueError("invalid initial-state model configuration")
        if any(
            type(config[key]) is not int or config[key] < 1
            for key in ("hidden_dim", "radial_centers", "num_layers", "lr_channels")
        ):
            raise ValueError("invalid initial-state model dimensions")
        cutoff = config["cutoff"]
        if (
            type(cutoff) not in (int, float)
            or not math.isfinite(cutoff)
            or cutoff <= 0.5
        ):
            raise ValueError("invalid initial-state model cutoff")
    if manifest["dtype"] != "float64" or manifest["weights_file"] != "weights.npz":
        raise ValueError("unsupported initial-state bundle representation")
    identity = manifest["training_identity"]
    if not isinstance(identity, dict) or not {
        "geometry_identity", "label_manifest_sha256", "split_sha256",
        "label_provenance", "execution", "seed", "normalization",
    } <= identity.keys():
        raise ValueError("initial-state training identity is incomplete")
    if manifest["training_identity_sha256"] != canonical_hash(identity):
        raise ValueError("initial-state training identity hash mismatch")
    if (
        expected_training_identity is not None
        and identity != expected_training_identity
    ):
        raise ValueError("initial-state training identity differs from expected")
    loss = manifest["validation_loss"]
    if type(loss) not in (int, float) or not np.isfinite(loss) or loss < 0:
        raise ValueError("initial-state validation loss is invalid")
    weights_path = (source.parent / manifest["weights_file"]).resolve(strict=True)
    if weights_path.parent != source.parent.resolve():
        raise ValueError("initial-state weights must remain inside bundle")
    if file_hash(weights_path) != manifest["weights_sha256"]:
        raise ValueError("initial-state weights hash mismatch")
    model = make_initial_state_model(architecture, **config)
    expected = model.state_dict()
    with np.load(weights_path, allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            raise ValueError("initial-state weights have missing or extra tensors")
        reconstructed = {}
        for name, expected_tensor in expected.items():
            array = archive[name]
            if array.dtype != np.dtype("<f8") or array.shape != tuple(
                expected_tensor.shape
            ):
                raise ValueError(
                    f"initial-state weight shape or dtype mismatch: {name}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"initial-state weight is non-finite: {name}")
            if name == "centers" and not np.array_equal(
                array, expected_tensor.numpy()
            ):
                raise ValueError("initial-state radial centers differ from model")
            reconstructed[name] = torch.from_numpy(array.copy())
    model.load_state_dict(reconstructed, strict=True)
    model.to(selected_device)
    model.eval()
    return InitialStateBundle(model, manifest)
