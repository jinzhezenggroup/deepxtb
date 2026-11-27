"""Safe, explicitly scoped radial inference bundles with CPU native SCC.

The legacy :meth:`deepxtb.model.DeepXTBDPA4Model.save` checkpoint uses
``torch.save`` and is intentionally kept as a training checkpoint.  This
module provides a separate inference format for the supported radial path:
JSON describes the model and physical configuration, while NPZ
stores only numeric tensors.  No pickle, callable, dynamic import, or native
pointer is accepted by the loader. The historical format name refers to CPU
SCC; NN placement is selected explicitly at load time and is never serialized.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .descriptor import PDMDescriptorConfig
from .geometry import radial_feature_dim, radial_geometry_features
from .model import CorrectionResult, DeepXTBDPA4Model
from .native_config import inspect_native_library
from .scc_settings import SCCSettings, temperature_in_hartree
from .state import ChargeSpinCondition

_FORMAT = "deepxtb.radial_cpu_inference"
_VERSION = 2
_METADATA_NAME = "metadata.json"
_WEIGHTS_NAME = "weights.npz"
_DESCRIPTOR_ID = "pdm-spectrum-v1"
_PROJECTION_IDS = frozenset({"native-shell-v1", "native-shell-active-ao-v2"})
_PROJECTION_PARAMETER_KEYS = frozenset({"shell_sizes"})
_MAX_N_RADIAL = 256
_MAX_PROJECTION_SHELLS = 64
_MAX_SHELL_SIZE = 64
_MAX_PROJECTION_WIDTH = 2048
_MAX_GEOMETRY_DIM = _MAX_N_RADIAL + 3
_MAX_ELECTRONIC_DIM = 2 * _MAX_PROJECTION_WIDTH
_MAX_HIDDEN_DIM = 2048
_MAX_TENSOR_ELEMENTS = 20_000_000
_MAX_OUTPUT_SCALE = 1.0e6
_MAX_SCC_ITERATIONS = 1_000_000
_REQUIRED_SCC_KEYS = frozenset(
    {
        "method",
        "electronic_temperature",
        "max_scc_iterations",
        "charge_tolerance",
        "energy_tolerance",
    }
)
_OPTIONAL_SCC_KEYS = frozenset(
    {"cpu_threads", "electronic_temperature_unit", "energy_kind"}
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


def _resolve_device(device: str | torch.device) -> torch.device:
    """Resolve placement; only cpu:0 is accepted as an indexed CPU alias."""

    if not isinstance(device, (str, torch.device)):
        raise ValueError("device must be cpu, cuda, or cuda:N")
    try:
        requested = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("device must be cpu, cuda, or cuda:N") from exc
    if requested.type == "cpu":
        if requested.index not in (None, 0):
            raise ValueError("unsupported CPU NN device index; use cpu or cpu:0")
        return torch.device("cpu")
    if requested.type != "cuda":
        raise ValueError("device must be cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise ValueError("CUDA NN device requested, but CUDA is unavailable")
    index = torch.cuda.current_device() if requested.index is None else requested.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA NN device index {index} is unavailable")
    return torch.device("cuda", index)


def _validate_smooth_native_contract(
    model: DeepXTBDPA4Model,
    config: RadialInferenceConfig,
    *,
    capability: str,
) -> None:
    """Bound CUDA energy and optional force deployment to the validated domain."""

    if next(model.parameters()).dtype != torch.float64:
        raise ValueError(f"{capability} requires FP64 model tensors")
    if (
        config.descriptor_id != "pdm-smooth-trace-v2"
        or config.projection_id != "native-shell-active-ao-v2"
    ):
        raise ValueError(f"{capability} requires smooth V2 / active-AO V2")
    if (
        not set(config.supported_atomic_numbers) <= {1, 6, 7, 8}
        or config.supported_states != ((0, 1),)
    ):
        raise ValueError(f"{capability} supports only HCNO neutral-singlet models")
    if config.native_backend != "cpu" or len(config.projection_shell_sizes) != 1:
        raise ValueError(f"{capability} requires CPU SCC and one native shell matrix")
    if (
        config.scc_settings["electronic_temperature"] != 0.0
        or config.scc_settings["energy_kind"] != "internal_energy"
    ):
        raise ValueError(f"{capability} requires zero-temperature internal_energy")


def _finite_float(value: object, *, name: str) -> float:
    """Normalize one finite JSON number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_int(
    value: object, *, name: str, maximum: int | None = None
) -> int:
    """Normalize one positive JSON integer."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
        or (maximum is not None and value > maximum)
    ):
        limit = f" <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be a positive integer{limit}")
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
    projection_parameters: Mapping[str, object]
    coordinate_unit: str
    energy_unit: str
    supported_atomic_numbers: tuple[int, ...]
    supported_states: tuple[tuple[int, int], ...]
    scc_settings: Mapping[str, str | int | float | bool]
    library_identity: Mapping[str, str]
    native_backend: str = "cpu"
    descriptor_parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the serialized capability boundary."""

        n_radial = _positive_int(
            self.n_radial, name="n_radial", maximum=_MAX_N_RADIAL
        )
        cutoff = _finite_float(self.cutoff, name="cutoff")
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        if self.descriptor_id not in {
            _DESCRIPTOR_ID, "pdm-smooth-trace-v1", "pdm-smooth-trace-v2"
        }:
            raise ValueError(
                f"unsupported descriptor_id: {self.descriptor_id!r}; "
                f"expected {_DESCRIPTOR_ID!r}"
            )
        if self.projection_id not in _PROJECTION_IDS:
            raise ValueError(f"unsupported projection_id: {self.projection_id!r}")
        if not isinstance(self.descriptor_parameters, Mapping):
            raise ValueError("descriptor_parameters must be an object")
        descriptor_parameters = dict(self.descriptor_parameters)
        if self.descriptor_id == _DESCRIPTOR_ID:
            if descriptor_parameters:
                raise ValueError("spectrum descriptor_parameters must be empty")
            descriptor_config = PDMDescriptorConfig(projection_id=self.projection_id)
        else:
            if set(descriptor_parameters) != {"scale", "charge_orders", "spin_orders"}:
                raise ValueError(
                    "smooth descriptor_parameters require scale and orders"
                )
            scale = _finite_float(
                descriptor_parameters["scale"], name="descriptor scale"
            )
            for key in ("charge_orders", "spin_orders"):
                orders = descriptor_parameters[key]
                if not isinstance(orders, (list, tuple)) or not 1 <= len(orders) <= 32:
                    raise ValueError(f"descriptor {key} must contain 1 to 32 orders")
                descriptor_parameters[key] = [
                    _positive_int(value, name=f"descriptor {key}", maximum=32)
                    for value in orders
                ]
            descriptor_config = PDMDescriptorConfig(
                mode="smooth_trace", descriptor_id=self.descriptor_id,
                projection_id=self.projection_id, scale=scale,
                charge_orders=tuple(descriptor_parameters["charge_orders"]),
                spin_orders=tuple(descriptor_parameters["spin_orders"]),
            )
            descriptor_parameters["scale"] = scale
        parameters = dict(self.projection_parameters)
        if set(parameters) != _PROJECTION_PARAMETER_KEYS:
            missing = sorted(_PROJECTION_PARAMETER_KEYS - set(parameters))
            extra = sorted(set(parameters) - _PROJECTION_PARAMETER_KEYS)
            details = []
            if missing:
                details.append(f"missing {missing}")
            if extra:
                details.append(f"unknown {extra}")
            raise ValueError(
                "projection_parameters are invalid: " + ", ".join(details)
            )
        shell_sizes_value = parameters["shell_sizes"]
        if not isinstance(shell_sizes_value, (list, tuple)):
            raise ValueError("projection_parameters.shell_sizes must be an array")
        if not shell_sizes_value or len(shell_sizes_value) > _MAX_PROJECTION_SHELLS:
            raise ValueError(
                "projection_parameters.shell_sizes must contain 1 to "
                f"{_MAX_PROJECTION_SHELLS} entries"
            )
        shell_sizes = tuple(
            _positive_int(
                value,
                name="projection_parameters.shell_sizes entry",
                maximum=_MAX_SHELL_SIZE,
            )
            for value in shell_sizes_value
        )
        projection_width = sum(shell_sizes)
        if projection_width > _MAX_PROJECTION_WIDTH:
            raise ValueError(
                "projection_parameters.shell_sizes exceed the supported width"
            )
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
        if not _REQUIRED_SCC_KEYS <= set(settings) or (
            set(settings) - _REQUIRED_SCC_KEYS - _OPTIONAL_SCC_KEYS
        ):
            missing = sorted(_REQUIRED_SCC_KEYS - set(settings))
            extra = sorted(set(settings) - _REQUIRED_SCC_KEYS - _OPTIONAL_SCC_KEYS)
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
            settings["max_scc_iterations"],
            name="scc_settings.max_scc_iterations",
            maximum=_MAX_SCC_ITERATIONS,
        )
        for key in ("charge_tolerance", "energy_tolerance"):
            tolerance = _finite_float(settings[key], name=f"scc_settings.{key}")
            if tolerance <= 0.0:
                raise ValueError(f"scc_settings.{key} must be positive")
        for key, value in settings.items():
            _json_scalar(value, name=f"scc_settings.{key}")
        settings.setdefault("cpu_threads", 1)
        settings.setdefault("electronic_temperature_unit", "hartree")
        resolved = SCCSettings(
            cpu_threads=settings["cpu_threads"],
            method=settings["method"],
            max_scc_iterations=settings["max_scc_iterations"],
            charge_tolerance=settings["charge_tolerance"],
            energy_tolerance=settings["energy_tolerance"],
            electronic_temperature=temperature_in_hartree(
                settings["electronic_temperature"],
                settings["electronic_temperature_unit"],
            ),
        )
        if settings.get("energy_kind", resolved.energy_kind) != resolved.energy_kind:
            raise ValueError("scc_settings.energy_kind disagrees with temperature")
        settings["energy_kind"] = resolved.energy_kind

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
        if "library_sha256" in identity and (
            len(identity["library_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in identity["library_sha256"])
        ):
            raise ValueError(
                "library_identity.library_sha256 must be a SHA-256 hex digest"
            )

        object.__setattr__(self, "n_radial", n_radial)
        object.__setattr__(self, "cutoff", cutoff)
        object.__setattr__(
            self, "projection_parameters", {"shell_sizes": list(shell_sizes)}
        )
        object.__setattr__(self, "supported_atomic_numbers", numbers)
        object.__setattr__(self, "supported_states", states)
        object.__setattr__(self, "scc_settings", settings)
        object.__setattr__(self, "library_identity", identity)
        object.__setattr__(self, "descriptor_parameters", descriptor_parameters)
        # Constructing the descriptor above validates identity pairs even when
        # their feature dimensions happen to agree.
        assert descriptor_config.descriptor_id == self.descriptor_id

    def as_dict(self) -> dict[str, object]:
        """Return JSON-compatible configuration metadata."""

        return {
            "n_radial": self.n_radial,
            "cutoff": self.cutoff,
            "descriptor_id": self.descriptor_id,
            "projection_id": self.projection_id,
            "projection_parameters": {
                "shell_sizes": list(self.projection_shell_sizes)
            },
            "coordinate_unit": self.coordinate_unit,
            "energy_unit": self.energy_unit,
            "supported_atomic_numbers": list(self.supported_atomic_numbers),
            "supported_states": [list(state) for state in self.supported_states],
            "scc_settings": dict(self.scc_settings),
            "library_identity": dict(self.library_identity),
            "native_backend": self.native_backend,
            "descriptor_parameters": dict(self.descriptor_parameters),
        }

    @property
    def projection_shell_sizes(self) -> tuple[int, ...]:
        """Return the declared native-shell projection widths."""

        return tuple(self.projection_parameters["shell_sizes"])  # type: ignore[arg-type]

    @property
    def electronic_dim(self) -> int:
        """Return the fused charge+spin descriptor width for this projection."""

        return self.descriptor_config.expected_width(self.projection_shell_sizes)

    @property
    def descriptor_config(self) -> PDMDescriptorConfig:
        """Reconstruct the exact built-in representation; never infer from width."""

        return PDMDescriptorConfig(
            mode="spectrum" if self.descriptor_id == _DESCRIPTOR_ID else "smooth_trace",
            descriptor_id=self.descriptor_id,
            projection_id=self.projection_id,
            **self.descriptor_parameters,
        )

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
            "projection_parameters",
            "coordinate_unit",
            "energy_unit",
            "supported_atomic_numbers",
            "supported_states",
            "scc_settings",
            "library_identity",
            "native_backend",
        }
        if set(payload) != required | {"descriptor_parameters"}:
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
        projection_parameters = payload["projection_parameters"]
        if (
            not isinstance(settings, dict)
            or not isinstance(identity, dict)
            or not isinstance(projection_parameters, dict)
        ):
            raise ValueError(
                "projection_parameters, scc_settings and library_identity "
                "must be objects"
            )
        return cls(
            n_radial=payload["n_radial"],
            cutoff=payload["cutoff"],
            descriptor_id=payload["descriptor_id"],
            projection_id=payload["projection_id"],
            projection_parameters=projection_parameters,
            coordinate_unit=payload["coordinate_unit"],
            energy_unit=payload["energy_unit"],
            supported_atomic_numbers=tuple(numbers),
            supported_states=tuple(normalized_states),
            scc_settings=settings,
            library_identity=identity,
            native_backend=payload["native_backend"],
            descriptor_parameters=payload["descriptor_parameters"],
        )


@dataclass(frozen=True)
class RadialInferenceBundle:
    """Loaded radial model plus its explicit CPU SCC configuration."""

    model: DeepXTBDPA4Model
    config: RadialInferenceConfig

    @property
    def nn_device(self) -> torch.device:
        """Return the actual model device, including its resolved CUDA index."""

        return next(self.model.parameters()).device

    def _validate_runtime_contract(self) -> None:
        """Reject incompatible placement or a model changed after loading."""

        parameter = next(self.model.parameters())
        tensors = (*self.model.parameters(), *self.model.buffers())
        if parameter.device.type not in {"cpu", "cuda"} or any(
            value.device != parameter.device for value in tensors
        ):
            raise ValueError("bundle model tensors must share one CPU or CUDA device")
        if parameter.dtype not in (torch.float32, torch.float64) or any(
            value.is_floating_point() and value.dtype != parameter.dtype
            for value in tensors
        ):
            raise ValueError("bundle model tensors must share one FP32 or FP64 dtype")
        if (
            self.model.descriptor_config.to_dict()
            != self.config.descriptor_config.to_dict()
        ):
            raise ValueError("model descriptor configuration differs from the bundle")
        if self.model.geometry_dim != radial_feature_dim(self.config.n_radial):
            raise ValueError("model geometry width differs from the radial bundle")
        if self.model.electronic_dim != self.config.electronic_dim:
            raise ValueError(
                "model electronic width differs from the bundle projection"
            )
        if parameter.device.type == "cuda":
            _validate_smooth_native_contract(
                self.model, self.config, capability="CUDA NN inference",
            )

    def validate_force_contract(self) -> None:
        """Preflight the bounded force contract without loading a native library.

        Optional forces use FP64 smooth V2 / active-AO V2, H/C/N/O neutral
        singlets, and zero-temperature CPU SCC on either supported NN device.
        Legacy and FP32 bundles retain their energy-only capability.
        """

        self._validate_runtime_contract()
        _validate_smooth_native_contract(
            self.model, self.config, capability="bundle force inference",
        )

    def make_bridge(
        self, *, library_path: str | Path,
        force_mode: str = "finite_difference",
        force_parameter_gradient_mode: str = "finite_difference_total_scc",
        finite_difference_step: float = 1.0e-4,
    ):
        """Build the declared CPU SCC adapter using an explicitly selected library.

        A matching file hash and the native ABI preflight are required. Legacy
        feature-only bundles lacking a hash remain readable, but cannot silently
        acquire a native deployment contract.
        """

        from .native_bridge import NativeSCCBridge

        self._validate_runtime_contract()
        expected_hash = self.config.library_identity.get("library_sha256")
        if expected_hash is None:
            raise ValueError(
                "native inference requires library_identity.library_sha256"
            )
        report = inspect_native_library(library_path, kind="cpu")
        if not report.usable:
            raise ValueError(report.describe_failure())
        if report.library_sha256 != expected_hash:
            raise ValueError("native library SHA-256 differs from the inference bundle")
        if len(self.config.projection_shell_sizes) != 1:
            raise ValueError(
                "native SCC reconstruction requires one native-shell matrix"
            )
        settings = dict(self.config.scc_settings)
        settings.pop("method")  # Validated GFN2-xTB; no alternate native method.
        return NativeSCCBridge(
            self.model,
            library_path=library_path,
            native_backend="cpu",
            n_radial=self.config.n_radial,
            geometry_builder=self.geometry_features,
            projection_mode="native-shell",
            projection_width=self.config.projection_shell_sizes[0],
            force_mode=force_mode,
            force_parameter_gradient_mode=force_parameter_gradient_mode,
            finite_difference_step=finite_difference_step,
            **settings,
        )

    def validate_structure(self, structure) -> None:
        """Reject elements/states outside the bundle before invoking native SCC."""

        from .backend import StructureInput

        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be a StructureInput")
        self._validate_condition(structure.condition)
        if any(
            int(number) not in self.config.supported_atomic_numbers
            for number in structure.atomic_numbers
        ):
            raise ValueError(
                "atomic_numbers contain an element outside the bundle domain"
            )

    def self_consistent(
        self, structure, *, library_path: str | Path, request_forces: bool = False,
        force_mode: str = "native", finite_difference_step: float = 1.0e-4,
    ):
        """Evaluate the saved zero-temperature SCC model with fresh native state.

        Energy-only inference uses the verified first-parameter surrogate's
        numerical value. Its graph is not a general state derivative. Forces
        require the FP64 smooth V2 deployment contract. Both explicit forward
        force modes retain the complete-SCC finite-difference parameter graph
        and its additional ``6 * natom`` corrected solves.
        """

        if type(request_forces) is not bool:
            raise ValueError("request_forces must be a boolean")

        from .backend import XTBloomBackend

        self.validate_structure(structure)
        if request_forces:
            self.validate_force_contract()
        bridge = self.make_bridge(
            library_path=library_path, force_mode=force_mode,
            finite_difference_step=finite_difference_step,
        )
        try:
            # Inference still differentiates E_NN with respect to density to
            # construct the SCC potential, even without optimizer updates.
            with torch.enable_grad():
                return bridge.self_consistent_torch(
                    structure, correction_model=self.model,
                    backend=XTBloomBackend(sc_bridge=bridge),
                    request_forces=request_forces,
                )
        finally:
            bridge.close()

    def _validate_condition(
        self, condition: ChargeSpinCondition | torch.Tensor
    ) -> None:
        """Reject conditions outside the states declared by this bundle."""

        if isinstance(condition, ChargeSpinCondition):
            states = ((condition.charge, condition.multiplicity),)
        else:
            try:
                value = torch.as_tensor(condition)
                if value.is_complex() or not torch.isfinite(value).all():
                    raise ValueError("condition must be finite real values")
            except (TypeError, RuntimeError) as exc:
                raise ValueError("condition must be a finite tensor") from exc
            if value.ndim == 1:
                if value.shape != (3,):
                    raise ValueError("condition must have shape (3,) or (batch, 3)")
                rows = value.reshape(1, 3)
            elif value.ndim == 2 and value.shape[1] == 3:
                rows = value
            else:
                raise ValueError("condition must have shape (3,) or (batch, 3)")
            states = []
            for charge_value, uhf_value, channels_value in rows.detach().cpu().tolist():
                charge_float = float(charge_value)
                uhf_float = float(uhf_value)
                channels_float = float(channels_value)
                if (
                    not math.isfinite(charge_float)
                    or not math.isfinite(uhf_float)
                    or not math.isfinite(channels_float)
                    or charge_float != math.trunc(charge_float)
                    or uhf_float != math.trunc(uhf_float)
                    or channels_float != math.trunc(channels_float)
                ):
                    raise ValueError(
                        "condition charge, uhf and spin_channels must be integers"
                    )
                charge = int(charge_float)
                uhf = int(uhf_float)
                channels = int(channels_float)
                multiplicity = uhf + 1
                expected_channels = 1 if multiplicity == 1 else 2
                if multiplicity < 1 or channels != expected_channels:
                    raise ValueError("condition has an invalid spin encoding")
                states.append((charge, multiplicity))
        for state in states:
            if state not in self.config.supported_states:
                raise ValueError(
                    "condition state is outside the bundle domain: "
                    f"charge={state[0]}, multiplicity={state[1]}"
                )

    @staticmethod
    def _finite_input(value: object, *, name: str) -> torch.Tensor:
        """Return a real finite tensor without detaching autograd."""

        try:
            tensor = torch.as_tensor(value)
            if tensor.is_complex() or not torch.isfinite(tensor).all():
                raise ValueError(f"{name} must contain only finite real values")
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"{name} must be a finite tensor") from exc
        return tensor

    def _validate_projection_inputs(
        self,
        density_charge: torch.Tensor,
        overlap_shells: Sequence[torch.Tensor],
        density_spin: torch.Tensor | None,
        *,
        atom_count: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor | None]:
        """Validate the declared native-shell projection before model evaluation."""

        charge = self._finite_input(density_charge, name="density_charge")
        if charge.ndim < 2 or charge.shape[-1] != charge.shape[-2]:
            raise ValueError("density_charge must end in a square matrix")
        try:
            shells = tuple(overlap_shells)
        except TypeError as exc:
            raise ValueError("overlap_shells must be a sequence") from exc
        expected_sizes = self.config.projection_shell_sizes
        if len(shells) != len(expected_sizes):
            raise ValueError(
                "overlap_shells do not match the declared native-shell projection"
            )
        nao = int(charge.shape[-1])
        validated_shells: list[torch.Tensor] = []
        for index, (overlap, expected_size) in enumerate(
            zip(shells, expected_sizes, strict=True)
        ):
            tensor = self._finite_input(overlap, name=f"overlap_shells[{index}]")
            if (
                tensor.ndim != 3
                or int(tensor.shape[0]) != nao
                or int(tensor.shape[1]) != atom_count
                or int(tensor.shape[2]) != expected_size
            ):
                raise ValueError(
                    f"overlap_shells[{index}] does not match the declared "
                    "native-shell projection"
                )
            validated_shells.append(tensor)
        spin = None
        if density_spin is not None:
            spin = self._finite_input(density_spin, name="density_spin")
            if spin.shape != charge.shape:
                raise ValueError("density_spin and density_charge shapes differ")
        return charge, tuple(validated_shells), spin

    def geometry_features(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the bundle's declared radial geometry representation."""

        numbers = torch.as_tensor(atomic_numbers)
        if numbers.is_complex() or numbers.dtype == torch.bool:
            raise ValueError("atomic_numbers must be finite integer values")
        try:
            numeric_numbers = numbers.to(dtype=torch.float64)
            if not torch.isfinite(numeric_numbers).all() or not torch.equal(
                numeric_numbers, numeric_numbers.round()
            ):
                raise ValueError("atomic_numbers must be finite integer values")
        except (TypeError, RuntimeError) as exc:
            raise ValueError("atomic_numbers must be finite integer values") from exc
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
        descriptor_id: str | None = None,
    ) -> torch.Tensor:
        """Predict correction energy from explicit electronic features."""

        self._validate_condition(condition)
        electronic = self._finite_input(
            electronic_features, name="electronic_features"
        )
        return self.model.forward_from_features(
            self.geometry_features(atomic_numbers, positions, atom_mask=atom_mask),
            electronic,
            atomic_numbers,
            condition,
            atom_mask=atom_mask,
            descriptor_id=descriptor_id,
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
        active_ao_counts: Sequence[int] | None = None,
    ) -> CorrectionResult:
        """Return correction energy and AO potentials using the declared PDM."""

        self._validate_condition(condition)
        numbers = torch.as_tensor(atomic_numbers)
        if numbers.ndim not in (1, 2):
            raise ValueError(
                "atomic_numbers must have shape (natom,) or (batch, natom)"
            )
        charge, shells, spin = self._validate_projection_inputs(
            density_charge,
            overlap_shells,
            density_spin,
            atom_count=int(numbers.shape[-1]),
        )
        return self.model.correction_from_density(
            self.geometry_features(atomic_numbers, positions, atom_mask=atom_mask),
            atomic_numbers,
            condition,
            charge,
            shells,
            spin,
            atom_mask=atom_mask,
            create_graph=create_graph,
            detach_density=detach_density,
            active_ao_counts=active_ao_counts,
        )


def _model_metadata(
    model: DeepXTBDPA4Model,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Convert model state into JSON metadata and numeric NPZ arrays."""

    parameter = next(model.parameters())
    if parameter.device.type not in {"cpu", "cuda"}:
        raise ValueError("radial inference bundles require CPU or CUDA model tensors")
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
    """Save portable JSON+NPZ state without moving or changing the live model.

    CUDA weights are copied individually to CPU numeric storage. Runtime NN
    placement is never stored; the native backend remains CPU SCC.
    """

    if not isinstance(model, DeepXTBDPA4Model):
        raise TypeError("model must be a DeepXTBDPA4Model")
    if not isinstance(config, RadialInferenceConfig):
        raise TypeError("config must be a RadialInferenceConfig")
    if model.descriptor_config.descriptor_id != config.descriptor_id:
        raise ValueError("model descriptor_id does not match the bundle configuration")
    if model.descriptor_config.projection_id != config.projection_id:
        raise ValueError("model projection_id does not match the bundle configuration")
    if model.descriptor_config.to_dict() != config.descriptor_config.to_dict():
        raise ValueError(
            "model descriptor parameters do not match the bundle configuration"
        )
    if model.geometry_dim != radial_feature_dim(config.n_radial):
        raise ValueError(
            "model.geometry_dim does not match the configured radial feature width"
        )
    if model.electronic_dim != config.electronic_dim:
        raise ValueError(
            "model.electronic_dim does not match the declared native-shell projection"
        )
    if model.max_atomic_number < max(config.supported_atomic_numbers):
        raise ValueError("model max_atomic_number is smaller than the bundle domain")

    RadialInferenceBundle(model, config)._validate_runtime_contract()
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


def _load_model(
    metadata: object,
    arrays: Mapping[str, np.ndarray],
    *,
    config: RadialInferenceConfig,
) -> DeepXTBDPA4Model:
    """Validate numeric NPZ tensors and reconstruct the model."""

    if not isinstance(metadata, dict):
        raise ValueError("bundle model metadata must be an object")
    if set(metadata) != {"class", "init_args", "dtype", "tensors"}:
        raise ValueError("bundle model metadata has missing or unknown fields")
    if metadata["class"] != "DeepXTBDPA4Model":
        raise ValueError("bundle contains an unsupported model class")
    dtype_name = metadata["dtype"]
    if type(dtype_name) is not str or dtype_name not in {"float32", "float64"}:
        raise ValueError(f"unsupported model dtype: {dtype_name!r}")
    tensors = metadata["tensors"]
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("bundle must contain at least one model tensor")

    init_args = metadata["init_args"]
    if not isinstance(init_args, dict) or set(init_args) != _MODEL_INIT_KEYS:
        raise ValueError("bundle model init_args are missing or unknown")
    geometry_dim = _positive_int(
        init_args["geometry_dim"],
        name="model init_args.geometry_dim",
        maximum=_MAX_GEOMETRY_DIM,
    )
    electronic_dim = _positive_int(
        init_args["electronic_dim"],
        name="model init_args.electronic_dim",
        maximum=_MAX_ELECTRONIC_DIM,
    )
    hidden_dim = _positive_int(
        init_args["hidden_dim"],
        name="model init_args.hidden_dim",
        maximum=_MAX_HIDDEN_DIM,
    )
    max_atomic_number = _positive_int(
        init_args["max_atomic_number"],
        name="model init_args.max_atomic_number",
        maximum=118,
    )
    output_scale = _finite_float(
        init_args["output_scale"], name="model init_args.output_scale"
    )
    if abs(output_scale) > _MAX_OUTPUT_SCALE:
        raise ValueError(
            "model init_args.output_scale exceeds the supported magnitude"
        )
    fit_element_constants = init_args["fit_element_constants"]
    if type(fit_element_constants) is not bool:
        raise ValueError("model init_args.fit_element_constants must be a boolean")
    if geometry_dim != radial_feature_dim(config.n_radial):
        raise ValueError("bundle model width does not match radial configuration")
    if electronic_dim != config.electronic_dim:
        raise ValueError(
            "bundle model electronic_dim does not match the declared "
            "native-shell projection"
        )
    if max_atomic_number < max(config.supported_atomic_numbers):
        raise ValueError("bundle element domain exceeds model max_atomic_number")

    normalized_init_args = {
        "geometry_dim": geometry_dim,
        "electronic_dim": electronic_dim,
        "hidden_dim": hidden_dim,
        "max_atomic_number": max_atomic_number,
        "output_scale": output_scale,
        "fit_element_constants": fit_element_constants,
        "descriptor_config": config.descriptor_config,
    }
    try:
        model = DeepXTBDPA4Model(**normalized_init_args)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid model init_args: {exc}") from exc
    if dtype_name == "float64":
        model = model.double()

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
        tensor_dtype = item["dtype"]
        if (
            not isinstance(name, str)
            or not isinstance(array_key, str)
            or name in seen_names
            or array_key in seen_arrays
            or not isinstance(shape, list)
            or not all(type(value) is int and value >= 0 for value in shape)
            or not isinstance(tensor_dtype, str)
        ):
            raise ValueError("malformed model tensor metadata")
        element_count = 1
        for dimension in shape:
            element_count *= dimension
            if element_count > _MAX_TENSOR_ELEMENTS:
                raise ValueError(f"tensor {name!r} exceeds the supported size")
        if name not in expected or array_key not in arrays:
            raise ValueError("bundle tensor names or array keys do not match the model")
        array = np.asarray(arrays[array_key])
        if array.size > _MAX_TENSOR_ELEMENTS:
            raise ValueError(f"tensor {name!r} exceeds the supported size")
        if array.dtype.kind == "O" or array.dtype.str != tensor_dtype:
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
    try:
        model.load_state_dict(loaded, strict=True)
    except RuntimeError as exc:
        raise ValueError("bundle tensors do not match the model state") from exc
    return model


def load_radial_inference_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> RadialInferenceBundle:
    """Load portable radial weights onto an explicitly selected NN device.

    CPU FP32/FP64 and legacy spectrum loading retain their existing contract.
    ``cpu:0`` is accepted as an alias for ``cpu``; other CPU indices are invalid.
    CUDA requires FP64 smooth V2 / active-AO V2 and the bounded zero-temperature
    HCNO neutral-singlet domain. Missing CUDA never falls back to CPU.
    """

    requested_device = _resolve_device(device)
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
    if metadata["format"] != _FORMAT or (
        type(metadata["version"]) is not int or metadata["version"] not in {1, _VERSION}
    ):
        raise ValueError("unsupported radial inference bundle format")
    config_payload = metadata["config"]
    if metadata["version"] == 1:
        if (
            not isinstance(config_payload, dict)
            or "descriptor_parameters" in config_payload
        ):
            raise ValueError("invalid legacy bundle configuration")
        if config_payload.get("descriptor_id") != _DESCRIPTOR_ID:
            raise ValueError("legacy version 1 bundles support only pdm-spectrum-v1")
        config_payload = {**config_payload, "descriptor_parameters": {}}
    config = RadialInferenceConfig.from_dict(config_payload)
    try:
        with np.load(target / _WEIGHTS_NAME, allow_pickle=False) as loaded_arrays:
            arrays = {
                name: np.array(loaded_arrays[name], copy=True)
                for name in loaded_arrays.files
            }
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("could not read numeric bundle weights") from exc
    model = _load_model(metadata["model"], arrays, config=config)
    if dtype is not None:
        model = model.to(dtype=dtype)
    if requested_device.type == "cuda":
        _validate_smooth_native_contract(
            model, config, capability="CUDA NN inference",
        )
        model = model.to(device=requested_device)
    bundle = RadialInferenceBundle(model=model, config=config)
    bundle._validate_runtime_contract()
    return bundle


__all__ = [
    "RadialInferenceBundle",
    "RadialInferenceConfig",
    "load_radial_inference_bundle",
    "save_radial_inference_bundle",
]
