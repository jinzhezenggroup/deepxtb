"""Safe, explicitly scoped inference bundles for the radial CPU path.

The legacy :meth:`deepxtb.model.DeepXTBDPA4Model.save` checkpoint uses
``torch.save`` and is intentionally kept as a training checkpoint.  This
module provides a separate inference format for the first supported radial
CPU path: JSON describes the model and physical configuration, while NPZ
stores only numeric tensors.  No pickle, callable, dynamic import, or native
pointer is accepted by the loader.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .geometry import radial_feature_dim, radial_geometry_features
from .model import CorrectionResult, DeepXTBDPA4Model
from .state import ChargeSpinCondition

_FORMAT = "deepxtb.radial_cpu_inference"
_VERSION = 1
_METADATA_NAME = "metadata.json"
_WEIGHTS_NAME = "weights.npz"
_DESCRIPTOR_ID = "pdm-spectrum-v1"
_PROJECTION_IDS = frozenset({"native-shell-v1", "deeptab-108-v1"})
_REQUIRED_SCC_KEYS = frozenset(
    {
        "method",
        "electronic_temperature",
        "max_scc_iterations",
        "charge_tolerance",
        "energy_tolerance",
    }
)
_MODEL_INIT_KEYS = frozenset(
    {
        "geometry_dim",
        "electronic_dim",
        "hidden_dim",
        "max_atomic_number",
        "output_scale",
        "fit_element_constants",
    }
)


def _finite_float(value: object, *, name: str) -> float:
    """Normalize one finite JSON number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_int(value: object, *, name: str) -> int:
    """Normalize one positive JSON integer."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _json_scalar(value: object, *, name: str) -> str | int | float | bool:
    """Validate a scalar that can be stored in the JSON configuration."""

    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _finite_float(value, name=name)
    if isinstance(value, str):
        return value
    raise ValueError(f"{name} must contain only JSON scalar values")


@dataclass(frozen=True)
class RadialInferenceConfig:
    """Resolved configuration for the supported radial CPU bundle.

    The configuration is deliberately explicit.  In particular, the loader
    never infers a descriptor or projection from a tensor width, and a native
    library is identified by name/version rather than by a machine-specific
    path alone.
    """

    n_radial: int
    cutoff: float
    descriptor_id: str
    projection_id: str
    coordinate_unit: str
    energy_unit: str
    supported_atomic_numbers: tuple[int, ...]
    supported_states: tuple[tuple[int, int], ...]
    scc_settings: Mapping[str, str | int | float | bool]
    library_identity: Mapping[str, str]
    native_backend: str = "cpu"

    def __post_init__(self) -> None:
        """Validate the serialized capability boundary."""

        n_radial = _positive_int(self.n_radial, name="n_radial")
        cutoff = _finite_float(self.cutoff, name="cutoff")
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        if self.descriptor_id != _DESCRIPTOR_ID:
            raise ValueError(
                f"unsupported descriptor_id: {self.descriptor_id!r}; "
                f"expected {_DESCRIPTOR_ID!r}"
            )
        if self.projection_id not in _PROJECTION_IDS:
            raise ValueError(f"unsupported projection_id: {self.projection_id!r}")
        if self.coordinate_unit != "bohr":
            raise ValueError("radial CPU bundles require coordinate_unit='bohr'")
        if self.energy_unit != "hartree":
            raise ValueError("radial CPU bundles require energy_unit='hartree'")
        if self.native_backend != "cpu":
            raise ValueError(
                "radial CPU bundles do not support CUDA or other native backends"
            )

        numbers = tuple(self.supported_atomic_numbers)
        if not numbers or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in numbers
        ):
            raise ValueError("supported_atomic_numbers must contain positive integers")
        if numbers != tuple(sorted(set(numbers))):
            raise ValueError("supported_atomic_numbers must be sorted and unique")
        if any(value > 118 for value in numbers):
            raise ValueError("supported_atomic_numbers must be between 1 and 118")

        states = tuple(tuple(state) for state in self.supported_states)
        if not states:
            raise ValueError("supported_states must not be empty")
        for state in states:
            if (
                len(state) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    for value in state
                )
                or state[1] < 1
            ):
                raise ValueError(
                    "supported_states must contain (charge, multiplicity) integer pairs"
                )
        if states != tuple(sorted(set(states))):
            raise ValueError("supported_states must be sorted and unique")

        settings = dict(self.scc_settings)
        if set(settings) != _REQUIRED_SCC_KEYS:
            missing = sorted(_REQUIRED_SCC_KEYS - set(settings))
            extra = sorted(set(settings) - _REQUIRED_SCC_KEYS)
            details = []
            if missing:
                details.append(f"missing {missing}")
            if extra:
                details.append(f"unknown {extra}")
            raise ValueError("scc_settings keys are invalid: " + ", ".join(details))
        if not isinstance(settings["method"], str) or not settings["method"]:
            raise ValueError("scc_settings.method must be a nonempty string")
        _finite_float(
            settings["electronic_temperature"],
            name="scc_settings.electronic_temperature",
        )
        _positive_int(
            settings["max_scc_iterations"], name="scc_settings.max_scc_iterations"
        )
        for key in ("charge_tolerance", "energy_tolerance"):
            tolerance = _finite_float(settings[key], name=f"scc_settings.{key}")
            if tolerance <= 0.0:
                raise ValueError(f"scc_settings.{key} must be positive")
        for key, value in settings.items():
            _json_scalar(value, name=f"scc_settings.{key}")

        identity = dict(self.library_identity)
        if not isinstance(identity.get("name"), str) or not identity["name"]:
            raise ValueError("library_identity.name must be a nonempty string")
        if not isinstance(identity.get("version"), str) or not identity["version"]:
            raise ValueError("library_identity.version must be a nonempty string")
        if set(identity) == {"path"} or ("path" in identity and len(identity) == 1):
            raise ValueError(
                "library_identity cannot rely on a machine-specific path alone"
            )
        if any(not isinstance(value, str) or not value for value in identity.values()):
            raise ValueError("library_identity values must be nonempty strings")

        object.__setattr__(self, "n_radial", n_radial)
        object.__setattr__(self, "cutoff", cutoff)
        object.__setattr__(self, "supported_atomic_numbers", numbers)
        object.__setattr__(self, "supported_states", states)
        object.__setattr__(self, "scc_settings", settings)
        object.__setattr__(self, "library_identity", identity)

    def as_dict(self) -> dict[str, object]:
        """Return JSON-compatible configuration metadata."""

        return {
            "n_radial": self.n_radial,
            "cutoff": self.cutoff,
            "descriptor_id": self.descriptor_id,
            "projection_id": self.projection_id,
            "coordinate_unit": self.coordinate_unit,
            "energy_unit": self.energy_unit,
            "supported_atomic_numbers": list(self.supported_atomic_numbers),
            "supported_states": [list(state) for state in self.supported_states],
            "scc_settings": dict(self.scc_settings),
            "library_identity": dict(self.library_identity),
            "native_backend": self.native_backend,
        }

    @classmethod
    def from_dict(cls, payload: object) -> "RadialInferenceConfig":
        """Parse and validate configuration metadata from JSON."""

        if not isinstance(payload, dict):
            raise ValueError("bundle configuration must be an object")
        required = {
            "n_radial",
            "cutoff",
            "descriptor_id",
            "projection_id",
            "coordinate_unit",
            "energy_unit",
            "supported_atomic_numbers",
            "supported_states",
            "scc_settings",
            "library_identity",
            "native_backend",
        }
        if set(payload) != required:
            raise ValueError("bundle configuration has missing or unknown fields")
        numbers = payload["supported_atomic_numbers"]
        states = payload["supported_states"]
        if not isinstance(numbers, list) or not isinstance(states, list):
            raise ValueError("supported elements and states must be JSON arrays")
        normalized_states: list[tuple[int, int]] = []
        for state in states:
            if not isinstance(state, list) or len(state) != 2:
                raise ValueError("each supported state must be [charge, multiplicity]")
            normalized_states.append((state[0], state[1]))
        settings = payload["scc_settings"]
        identity = payload["library_identity"]
        if not isinstance(settings, dict) or not isinstance(identity, dict):
            raise ValueError("scc_settings and library_identity must be objects")
        return cls(
            n_radial=payload["n_radial"],
            cutoff=payload["cutoff"],
            descriptor_id=payload["descriptor_id"],
            projection_id=payload["projection_id"],
            coordinate_unit=payload["coordinate_unit"],
            energy_unit=payload["energy_unit"],
            supported_atomic_numbers=tuple(numbers),
            supported_states=tuple(normalized_states),
            scc_settings=settings,
            library_identity=identity,
            native_backend=payload["native_backend"],
        )


@dataclass(frozen=True)
class RadialInferenceBundle:
    """Loaded radial model plus its explicit CPU inference configuration."""

    model: DeepXTBDPA4Model
    config: RadialInferenceConfig

    def geometry_features(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the bundle's declared radial geometry representation."""

        numbers = torch.as_tensor(atomic_numbers)
        if numbers.ndim not in (1, 2):
            raise ValueError(
                "atomic_numbers must have shape (natom,) or (batch, natom)"
            )
        flat_numbers = numbers.reshape(-1)
        if any(
            int(number) not in self.config.supported_atomic_numbers
            for number in flat_numbers
        ):
            raise ValueError(
                "atomic_numbers contain an element outside the bundle domain"
            )
        return radial_geometry_features(
            numbers,
            positions,
            cutoff=self.config.cutoff,
            n_radial=self.config.n_radial,
            atom_mask=atom_mask,
        )

    def predict_from_features(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        electronic_features: torch.Tensor,
        condition: ChargeSpinCondition | torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict correction energy from explicit electronic features."""

        return self.model.forward_from_features(
            self.geometry_features(atomic_numbers, positions, atom_mask=atom_mask),
            electronic_features,
            atomic_numbers,
            condition,
            atom_mask=atom_mask,
        )

    def correction_from_density(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        condition: ChargeSpinCondition | torch.Tensor,
        density_charge: torch.Tensor,
        overlap_shells: Sequence[torch.Tensor],
        density_spin: torch.Tensor | None = None,
        *,
        atom_mask: torch.Tensor | None = None,
        create_graph: bool = False,
        detach_density: bool = True,
    ) -> CorrectionResult:
        """Return correction energy and AO potentials using the declared PDM."""

        return self.model.correction_from_density(
            self.geometry_features(atomic_numbers, positions, atom_mask=atom_mask),
            atomic_numbers,
            condition,
            density_charge,
            overlap_shells,
            density_spin,
            atom_mask=atom_mask,
            create_graph=create_graph,
            detach_density=detach_density,
        )


def _model_metadata(
    model: DeepXTBDPA4Model,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Convert model state into JSON metadata and numeric NPZ arrays."""

    parameter = next(model.parameters())
    if parameter.device.type != "cpu":
        raise ValueError("radial CPU bundles require model parameters on CPU")
    if parameter.dtype not in (torch.float32, torch.float64):
        raise ValueError("only float32 and float64 model dtypes are supported")
    init_args: dict[str, object] = {
        "geometry_dim": model.geometry_dim,
        "electronic_dim": model.electronic_dim,
        "hidden_dim": model.hidden_dim,
        "max_atomic_number": model.max_atomic_number,
        "output_scale": model.output_scale,
        "fit_element_constants": model.element_constants is not None,
    }
    arrays: dict[str, np.ndarray] = {}
    tensors: list[dict[str, object]] = []
    for index, (name, tensor) in enumerate(sorted(model.state_dict().items())):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in (
            torch.float32,
            torch.float64,
            torch.int32,
            torch.int64,
            torch.bool,
        ):
            raise ValueError(f"unsupported tensor dtype for {name!r}")
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        if array.dtype.kind == "O" or (
            array.dtype.kind == "f" and not np.isfinite(array).all()
        ):
            raise ValueError(f"model tensor {name!r} must be finite numeric data")
        key = f"tensor_{index}"
        arrays[key] = array
        tensors.append(
            {
                "name": name,
                "array": key,
                "shape": list(array.shape),
                "dtype": array.dtype.str,
            }
        )
    return (
        {
            "class": type(model).__name__,
            "init_args": init_args,
            "dtype": str(parameter.dtype).removeprefix("torch."),
            "tensors": tensors,
        },
        arrays,
    )


def save_radial_inference_bundle(
    model: DeepXTBDPA4Model,
    path: str | Path,
    *,
    config: RadialInferenceConfig,
) -> None:
    """Save a safe JSON+NPZ bundle for the supported radial CPU path."""

    if not isinstance(model, DeepXTBDPA4Model):
        raise TypeError("model must be a DeepXTBDPA4Model")
    if not isinstance(config, RadialInferenceConfig):
        raise TypeError("config must be a RadialInferenceConfig")
    if model.geometry_dim != radial_feature_dim(config.n_radial):
        raise ValueError(
            "model.geometry_dim does not match the configured radial feature width"
        )
    if model.max_atomic_number < max(config.supported_atomic_numbers):
        raise ValueError("model max_atomic_number is smaller than the bundle domain")

    model_metadata, arrays = _model_metadata(model)
    target = Path(path)
    if target.exists() and not target.is_dir():
        raise ValueError("bundle path must be a directory")
    target.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": _FORMAT,
        "version": _VERSION,
        "model": model_metadata,
        "config": config.as_dict(),
    }
    weights_tmp = target / ".weights.npz.tmp.npz"
    metadata_tmp = target / ".metadata.json.tmp"
    np.savez_compressed(weights_tmp, **arrays)
    metadata_tmp.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    weights_tmp.replace(target / _WEIGHTS_NAME)
    metadata_tmp.replace(target / _METADATA_NAME)


def _load_model(metadata: object, arrays: Mapping[str, np.ndarray]) -> DeepXTBDPA4Model:
    """Validate numeric NPZ tensors and reconstruct the model."""

    if not isinstance(metadata, dict):
        raise ValueError("bundle model metadata must be an object")
    if set(metadata) != {"class", "init_args", "dtype", "tensors"}:
        raise ValueError("bundle model metadata has missing or unknown fields")
    if metadata["class"] != "DeepXTBDPA4Model":
        raise ValueError("bundle contains an unsupported model class")
    init_args = metadata["init_args"]
    if not isinstance(init_args, dict) or set(init_args) != _MODEL_INIT_KEYS:
        raise ValueError("bundle model init_args are missing or unknown")
    try:
        model = DeepXTBDPA4Model(**init_args)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid model init_args: {exc}") from exc
    dtype_name = metadata["dtype"]
    if dtype_name == "float64":
        model = model.double()
    elif dtype_name != "float32":
        raise ValueError(f"unsupported model dtype: {dtype_name!r}")

    tensors = metadata["tensors"]
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("bundle must contain at least one model tensor")
    expected = model.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    seen_names: set[str] = set()
    seen_arrays: set[str] = set()
    for item in tensors:
        if not isinstance(item, dict) or set(item) != {
            "name", "array", "shape", "dtype"
        }:
            raise ValueError("malformed model tensor metadata")
        name = item["name"]
        array_key = item["array"]
        shape = item["shape"]
        dtype_name = item["dtype"]
        if (
            not isinstance(name, str)
            or not isinstance(array_key, str)
            or name in seen_names
            or array_key in seen_arrays
            or not isinstance(shape, list)
            or not all(isinstance(value, int) and value >= 0 for value in shape)
            or not isinstance(dtype_name, str)
        ):
            raise ValueError("malformed model tensor metadata")
        if name not in expected or array_key not in arrays:
            raise ValueError("bundle tensor names or array keys do not match the model")
        array = np.asarray(arrays[array_key])
        if array.dtype.kind == "O" or array.dtype.str != dtype_name:
            raise ValueError(f"tensor {name!r} has an unexpected dtype")
        if list(array.shape) != shape:
            raise ValueError(f"tensor {name!r} has an unexpected shape")
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"tensor {name!r} contains non-finite values")
        expected_array = expected[name].detach().cpu().numpy()
        if array.dtype != expected_array.dtype:
            raise ValueError(f"tensor {name!r} dtype does not match model dtype")
        loaded[name] = torch.from_numpy(np.array(array, copy=True))
        seen_names.add(name)
        seen_arrays.add(array_key)
    if seen_names != set(expected) or set(arrays) != seen_arrays:
        raise ValueError("bundle tensors do not exactly match the model state")
    model.load_state_dict(loaded, strict=True)
    return model


def load_radial_inference_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> RadialInferenceBundle:
    """Load and validate a JSON+NPZ radial CPU bundle."""

    requested_device = torch.device(device)
    if requested_device.type != "cpu":
        raise ValueError("radial CPU bundles support only device='cpu'")
    if dtype is not None and dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32, torch.float64, or None")
    target = Path(path)
    if not target.is_dir():
        raise ValueError("bundle path must be an existing directory")
    try:
        metadata = json.loads(
            (target / _METADATA_NAME).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("could not read bundle metadata.json") from exc
    if not isinstance(metadata, dict) or set(metadata) != {
        "format",
        "version",
        "model",
        "config",
    }:
        raise ValueError("bundle metadata has missing or unknown fields")
    if metadata["format"] != _FORMAT or metadata["version"] != _VERSION:
        raise ValueError("unsupported radial inference bundle format")
    config = RadialInferenceConfig.from_dict(metadata["config"])
    try:
        with np.load(target / _WEIGHTS_NAME, allow_pickle=False) as loaded_arrays:
            arrays = {
                name: np.array(loaded_arrays[name], copy=True)
                for name in loaded_arrays.files
            }
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("could not read numeric bundle weights") from exc
    model = _load_model(metadata["model"], arrays)
    if model.geometry_dim != radial_feature_dim(config.n_radial):
        raise ValueError("bundle model width does not match radial configuration")
    if max(config.supported_atomic_numbers) > model.max_atomic_number:
        raise ValueError("bundle element domain exceeds model max_atomic_number")
    if dtype is not None:
        model = model.to(dtype=dtype)
    return RadialInferenceBundle(model=model, config=config)


__all__ = [
    "RadialInferenceBundle",
    "RadialInferenceConfig",
    "load_radial_inference_bundle",
    "save_radial_inference_bundle",
]
