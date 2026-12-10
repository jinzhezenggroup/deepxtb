"""Research-only ctypes bridge to the isolated DeepXTB xTBloom hook.

The bridge intentionally targets the private callback in
``xtbloom-deepxtb`` rather than the released xTBloom ABI.  It evaluates the
Python/PyTorch correction synchronously from the native SCC callback, which is
useful for correctness experiments but is not a production throughput path.
The bridge can consume the fixed 108-function-per-atom DeepATB projection
basis exported by the isolated native runtime.  A shell-aware native-AO
fallback remains available for compatibility with small research models.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch

from .backend import (
    BackendResult,
    SCCBridge,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    _contextualize_scc_error,
    _require_strict_scc_metadata,
    _validate_scc_result,
)
from .descriptor import NATIVE_SHELL_ACTIVE_AO_PROJECTION
from .frozen_baseline import BASELINE_SOURCE, FrozenBaselineSnapshot
from .geometry import radial_feature_dim, radial_geometry_features
from .initial_state import (
    GFN2SCCIOResult,
    GFN2SCCState,
    _shell_count,
)
from .model import DeepXTBDPA4Model
from .native_abi import (
    GFN2_SCC_STATE_SCHEMA_REDUCED_V1,
    NATIVE_ABI_VERSION,
    _Batch,
    _BatchResult,
    _Buffer,
    _ComputeOptions,
    _ConstBuffer,
    _ContextOptions,
    _DeviceModel,
    _Gfn2SccObservation,
    _Gfn2SccStateExport,
    _Gfn2SccStateInfo,
    _Gfn2SccStateView,
)
from .native_config import load_native_library
from .scc_settings import SCCSettings, temperature_in_hartree
from .state import ChargeSpinCondition

_STATUS_SUCCESS = 0
_STATUS_INVALID_ARGUMENT = 1
_STATUS_INTERNAL_ERROR = 6
_DEVICE_TRAINING_GRADIENT = 1 << 2
_BACKEND_CPU = 1
_BACKEND_CUDA = 2
_MODEL_GFN2 = 2
_SCC_START_FRESH = 1
_COMPUTE_ENERGY = 1 << 0
_COMPUTE_FORCES = 1 << 1
_COMPUTE_ATOMIC_CHARGES = 1 << 2
_PHASE_POTENTIAL = 0
_PHASE_ENERGY = 1
_PHASE_FORCE = 2
_MEMORY_HOST = 0
_API_VERSION = NATIVE_ABI_VERSION


@dataclass(frozen=True)
class DifferentiableSCCResult:
    """PyTorch-connected result from one native self-consistent solve.

    Native xTBloom arithmetic is intentionally not represented as a PyTorch
    graph.  At a converged variational density, however, the parameter
    derivative of the total energy is the explicit derivative of the final
    NN correction.  The bridge therefore keeps that correction tensor alive
    and uses a zero-value ``value + (graph - graph.detach())`` splice for
    parameter-gradient training.
    """

    energy: torch.Tensor
    forces: torch.Tensor | None = None
    base_energy: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Final callback density state, when the native backend exposed one.  This
    # is intentionally optional: it is the state input for a future native
    # residual/Jacobian provider used by ``implicit_adjoint_gradients``.
    # Native-backed storage is copied before this state or its energy graph is
    # retained, so it remains valid across later solves and context teardown.
    state: torch.Tensor | None = None
    energy_derivative_mode: str = "parameter_gradient_surrogate"


@dataclass(frozen=True)
class DifferentiableSCCBatchResult:
    """Ragged-batch wrapper for differentiable native SCC results.

    Native xTBloom currently exposes the private DeepXTB callback one member
    at a time.  The batch wrapper therefore dispatches independent solves
    serially while retaining one combined PyTorch graph for the optimizer
    step.  Forces are padded to ``max_atoms`` and guarded by ``atom_mask``;
    no padded coordinates are sent to the native backend.
    """

    energies: torch.Tensor
    forces: torch.Tensor | None = None
    atom_mask: torch.Tensor | None = None
    base_energies: torch.Tensor | None = None
    metadata: list[dict[str, Any]] = field(default_factory=list)
    # Per-member converged density leaves for a backend-provided residual
    # function. They remain ragged rather than being padded into native AO
    # storage, matching the force-mask contract.
    states: tuple[torch.Tensor, ...] | None = None
    energy_derivative_mode: str = "parameter_gradient_surrogate"


_DEVICE_PARAMETER_NAMES = (
    "geometry_encoder.layers.0.weight",
    "geometry_encoder.layers.0.bias",
    "geometry_encoder.layers.2.weight",
    "geometry_encoder.layers.2.bias",
    "geometry_encoder.layers.4.weight",
    "geometry_encoder.layers.4.bias",
    "electronic_encoder.layers.0.weight",
    "electronic_encoder.layers.0.bias",
    "electronic_encoder.layers.2.weight",
    "electronic_encoder.layers.2.bias",
    "electronic_encoder.layers.4.weight",
    "electronic_encoder.layers.4.bias",
    "condition_encoder.layers.0.weight",
    "condition_encoder.layers.0.bias",
    "condition_encoder.layers.2.weight",
    "condition_encoder.layers.2.bias",
    "condition_encoder.layers.4.weight",
    "condition_encoder.layers.4.bias",
    "fitting.layers.0.weight",
    "fitting.layers.0.bias",
    "fitting.layers.2.weight",
    "fitting.layers.2.bias",
    "fitting.layers.4.weight",
    "fitting.layers.4.bias",
    "type_embedding.weight",
)


class _NativeDeviceEnergyFunction(torch.autograd.Function):
    """Attach native CUDA parameter gradients to a scalar energy value.

    The SCC eigensolver remains native and is not unrolled.  At a stationary
    converged density, the explicit derivative of the final NN energy is the
    variational parameter derivative; the CUDA evaluator computes that flat
    vector and this function exposes it to PyTorch without a host callback.
    """

    @staticmethod
    def forward(
        ctx: Any,
        native_value: torch.Tensor,
        flat_gradient: torch.Tensor,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Return the native scalar while retaining gradient chunks."""

        chunks: list[torch.Tensor] = []
        cursor = 0
        flat = flat_gradient.detach()
        for parameter in parameters:
            size = parameter.numel()
            chunks.append(flat[cursor : cursor + size].reshape(parameter.shape))
            cursor += size
        if cursor != flat.numel():
            raise RuntimeError(
                "native CUDA parameter gradient extent does not match model"
            )
        ctx.gradient_chunks = tuple(chunks)
        return native_value

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Return the device-evaluator gradient for every model parameter."""

        return (None, None, *(gradient * chunk for chunk in ctx.gradient_chunks))


_CallbackType = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
)


def _native_buffer(array: np.ndarray) -> _ConstBuffer:
    """Create a host C view while the caller retains the NumPy owner."""

    return _ConstBuffer(
        ctypes.c_void_p(int(array.ctypes.data)),
        array.nbytes,
        _MEMORY_HOST,
        0,
    )


_GFN2_SCC_API_SYMBOLS: tuple[str, ...] = (
    "xtbloom_gfn2_scc_state_info_init",
    "xtbloom_gfn2_scc_state_view_init",
    "xtbloom_gfn2_scc_state_export_init",
    "xtbloom_gfn2_scc_observation_init",
    "xtbloom_gfn2_scc_query_state_info",
    "xtbloom_compute_gfn2_scc",
)


@dataclass
class _Gfn2SccStateTransaction:
    """Caller-owned host arrays for one upstream GFN2 SCC state transaction."""

    initial_state: GFN2SCCState | None
    shell_count: int
    shell_charges: np.ndarray
    atomic_dipoles: np.ndarray
    atomic_quadrupoles: np.ndarray
    first_residual_rms: np.ndarray
    representation_hash: int | None = None


def _empty_host_buffer() -> _Buffer:
    """Create an empty host output buffer view."""

    return _Buffer(None, 0, _MEMORY_HOST, 0)


def _native_output(array: np.ndarray) -> _Buffer:
    """Create a writable host C view while the caller retains the NumPy owner."""

    return _Buffer(
        ctypes.c_void_p(int(array.ctypes.data)),
        array.nbytes,
        _MEMORY_HOST,
        0,
    )


class NativeSCCBridge(SCCBridge):
    """Synchronous Python evaluator attached to the isolated xTBloom hook.

    Parameters are deliberately explicit because this bridge is a research
    adapter, not a wheel-level xTBloom integration. ``library_path`` may point
    to a shared build of ``xtbloom-deepxtb``; when omitted, the canonical
    ``DEEPXTB_XTBLOOM_LIBRARY`` or ``DEEPXTB_XTBLOOM_CUDA_LIBRARY`` variable is
    selected from ``native_backend``.
    The native SCC callback itself is CPU-only, but the PyTorch correction
    model may live on CUDA; callback staging then moves the small native AO
    tensors to the selected CUDA device and copies potentials back to host.
    ``native_backend="cuda-host-staged"`` selects the isolated xTBloom CUDA
    context while explicitly routing callback-enabled synchronous SCC through
    its context-owned CPU cache.  This is a correctness prototype (the CUDA
    SCC graph is not entered) and asynchronous enqueue is rejected for it.
    Its uncorrected reference uses a separate CPU context from the same loaded
    library, so disabling the correction cannot switch the baseline to CUDA.
    ``projection_mode="deeptab"`` selects the 108-function fixed s/p/d basis
    used by DeepATB; ``"auto"`` selects it for a 216-dimensional charge+spin
    model and otherwise retains the legacy shell-aware projection.
    ``force_mode="finite_difference"`` obtains the force of the complete
    corrected SC energy by central differences; this is expensive but includes
    SCC response and is preferable to silently returning baseline forces.
    :meth:`self_consistent_torch` is the end-to-end training entry point; it
    retains only the converged energy graph and splices it onto the native
    scalar without unrolling the C++ eigensolver.
    ``device_training=True`` enables CUDA parameter gradients for energy
    objectives and keeps the native checkpoint synchronized after optimizer
    updates.  ``force_mode="native"`` uses the device-resident stationary
    force evaluator for inference; force-objective mixed parameter derivatives
    remain explicitly labelled as a displaced-energy training fallback.
    ``geometry_builder`` optionally replaces the radial fallback with a
    differentiable DPA4/SeZR feature callable.  It receives batched
    ``(atomic_numbers, positions)`` tensors and must return finite features
    shaped ``(batch, natom, model.geometry_dim)``.
    """

    def __init__(
        self,
        model: DeepXTBDPA4Model,
        *,
        library_path: str | os.PathLike[str] | None = None,
        cpu_threads: int = 1,
        max_scc_iterations: int = 250,
        charge_tolerance: float = 1.0e-6,
        energy_tolerance: float = 1.0e-8,
        electronic_temperature: float = 0.0,
        electronic_temperature_unit: str = "hartree",
        energy_kind: str | None = None,
        n_radial: int = 16,
        projection_width: int | None = None,
        projection_mode: str = "auto",
        force_mode: str = "finite_difference",
        force_parameter_gradient_mode: str = "finite_difference_total_scc",
        finite_difference_step: float = 1.0e-4,
        native_backend: str = "cpu",
        device_training: bool = False,
        geometry_builder: Callable[
            [torch.Tensor, torch.Tensor], torch.Tensor
        ]
        | None = None,
    ) -> None:
        if not isinstance(model, DeepXTBDPA4Model):
            raise TypeError("model must be a DeepXTBDPA4Model")
        parameter = next(model.parameters())
        if parameter.device.type not in {"cpu", "cuda"}:
            raise ValueError(
                "NativeSCCBridge supports CPU or CUDA PyTorch model parameters; "
                f"got device {parameter.device.type!r}"
            )
        if geometry_builder is not None and not callable(geometry_builder):
            raise TypeError("geometry_builder must be callable or None")
        if (
            geometry_builder is None
            and model.geometry_dim != radial_feature_dim(n_radial)
        ):
            raise ValueError(
                "model.geometry_dim must equal radial_feature_dim(n_radial); "
                f"got {model.geometry_dim} and {radial_feature_dim(n_radial)}"
            )
        if projection_width is not None and int(projection_width) != projection_width:
            raise ValueError("projection_width must be an integer or None")
        if projection_width is not None and int(projection_width) < 1:
            raise ValueError("projection_width must be positive")
        if projection_mode not in {"auto", "deeptab", "native-shell"}:
            raise ValueError(
                "projection_mode must be 'auto', 'deeptab', or 'native-shell'"
            )
        if force_mode not in {"finite_difference", "native"}:
            raise ValueError("force_mode must be 'finite_difference' or 'native'")
        if force_parameter_gradient_mode != "finite_difference_total_scc":
            raise ValueError(
                "force_parameter_gradient_mode must be 'finite_difference_total_scc'; "
                "fixed-density analytic force gradients are unsupported"
            )
        if native_backend not in {"cpu", "cuda-host-staged", "cuda-device"}:
            raise ValueError(
                "native_backend must be 'cpu', 'cuda-host-staged', or 'cuda-device'"
            )
        if model.descriptor_config.mode == "smooth_trace":
            if native_backend == "cuda-device":
                raise ValueError(
                    "smooth_trace descriptor is unsupported by "
                    "native_backend=cuda-device"
                )
            if projection_mode != "native-shell":
                raise ValueError(
                    "smooth_trace descriptor requires projection_mode="
                    "native-shell"
                )
            if model.descriptor_config.projection_id not in {
                "native-shell-v1",
                NATIVE_SHELL_ACTIVE_AO_PROJECTION,
            }:
                raise ValueError(
                    "smooth_trace descriptor requires projection_id="
                    f"native-shell-v1 or {NATIVE_SHELL_ACTIVE_AO_PROJECTION}"
                )
            self._check_active_ao_devices(model, native_backend)
        if native_backend == "cuda-device" and geometry_builder is not None:
            raise ValueError(
                "cuda-device currently uses the built-in radial geometry evaluator; "
                "custom geometry_builder is not supported"
            )
        if native_backend == "cuda-device" and model.electronic_dim // 2 > 32:
            raise ValueError(
                "cuda-device native-shell projection supports at most 32 orbitals "
                "per atom"
            )
        if device_training and native_backend != "cuda-device":
            raise ValueError(
                "device_training=True requires native_backend='cuda-device'"
            )
        if (
            native_backend == "cuda-host-staged"
            and os.environ.get("XTBLOOM_CPU_ISA") != "baseline"
        ):
            raise ValueError(
                "cuda-host-staged requires XTBLOOM_CPU_ISA=baseline so its "
                "CPU-cache correction and same-library CPU baseline use the "
                "same CPU ISA; unset/auto or other ISA selections are unsupported"
            )
        if finite_difference_step <= 0.0 or not np.isfinite(finite_difference_step):
            raise ValueError("finite_difference_step must be finite and positive")
        self.model = model
        self.cpu_threads = cpu_threads
        self.max_scc_iterations = max_scc_iterations
        self.charge_tolerance = float(charge_tolerance)
        self.energy_tolerance = float(energy_tolerance)
        self.electronic_temperature = temperature_in_hartree(
            electronic_temperature, electronic_temperature_unit,
        )
        settings = self.calculation_settings
        if energy_kind is not None and energy_kind != settings.energy_kind:
            raise ValueError(
                f"native energy_kind is {settings.energy_kind!r} at the "
                "requested temperature"
            )
        self.n_radial = int(n_radial)
        self.projection_width = (
            None if projection_width is None else int(projection_width)
        )
        self.projection_mode = projection_mode
        self.force_mode = force_mode
        self.force_parameter_gradient_mode = force_parameter_gradient_mode
        self.finite_difference_step = float(finite_difference_step)
        self.native_backend = native_backend
        self.device_training = bool(device_training)
        self.geometry_builder = geometry_builder
        self._lock = threading.RLock()
        self._callback_error: BaseException | None = None
        self._last_callback_metadata: dict[str, Any] = {}
        self._last_density_charge: np.ndarray | None = None
        self._last_density_spin: np.ndarray | None = None
        self._last_correction_energy_tensor: torch.Tensor | None = None
        self._last_correction_force_tensor: torch.Tensor | None = None
        self._last_density_state_tensor: torch.Tensor | None = None
        self._capture_baseline_inputs = False
        self._last_baseline_inputs: dict[str, Any] | None = None
        # The ordinary inference path may discard the autograd graph after
        # extracting the NN potential.  End-to-end SCC training temporarily
        # enables graph retention for energy-phase callbacks so the converged
        # correction can be spliced back onto the native scalar result.
        self._retain_energy_graph = False
        library_kind = "cpu" if native_backend == "cpu" else "cuda"
        self._library = self._load_library(
            library_path,
            kind=library_kind,
            require_device_symbols=native_backend == "cuda-device",
        )
        self._configure_library()
        self._callback = _CallbackType(self._callback_entry)
        self._context: ctypes.c_void_p | None = None
        self._baseline_context: ctypes.c_void_p | None = None
        self._device_parameter_array: np.ndarray | None = None
        self._device_model_spec: _DeviceModel | None = None
        try:
            self._context = self._create_context()
            if self.native_backend == "cuda-device":
                self._install_device_model(training=self.device_training)
            else:
                status = self._library.xtbloom_context_set_external_energy_callback(
                    self._context, self._callback, None
                )
                self._check_status(status, "installing DeepXTB callback")
            if self.native_backend == "cuda-host-staged":
                # Callback-free CUDA contexts dispatch to CUDA SCC, whereas
                # corrected host staging uses CPU SCC. Never subtract those
                # different routes to obtain a correction energy.
                self._baseline_context = self._create_context(backend=_BACKEND_CPU)
        except Exception:
            self.close()
            raise

    @property
    def calculation_settings(self) -> SCCSettings:
        """Validate the settings used to populate each native compute call."""
        return SCCSettings(
            cpu_threads=self.cpu_threads,
            max_scc_iterations=self.max_scc_iterations,
            charge_tolerance=self.charge_tolerance,
            energy_tolerance=self.energy_tolerance,
            electronic_temperature=self.electronic_temperature,
        )

    def _check_backend(self, backend: XTBloomBackend, *, training=False) -> None:
        if not isinstance(backend, XTBloomBackend):
            raise TypeError("backend must be an XTBloomBackend instance")
        settings = self.calculation_settings
        for name in (
            "method", "cpu_threads", "max_scc_iterations", "charge_tolerance",
            "energy_tolerance", "electronic_temperature", "energy_kind",
        ):
            if getattr(backend, name) != getattr(settings, name):
                raise ValueError(f"conflicting facade/bridge setting: {name}")
        expected_backend = "cpu" if self.native_backend == "cpu" else "cuda"
        if backend.backend not in {"auto", expected_backend}:
            raise ValueError("conflicting facade/bridge setting: backend")
        if backend.warm_start:
            raise ValueError("native SCC bridge does not support warm_start")
        if backend.sc_bridge is not self:
            raise ValueError("facade must reference this native SCC bridge")
        if training and settings.electronic_temperature != 0:
            raise ValueError(
                "stationary parameter-gradient training requires zero electronic "
                "temperature; finite-temperature training is not validated"
            )

    @staticmethod
    def _check_active_ao_devices(
        model: DeepXTBDPA4Model, native_backend: str
    ) -> None:
        if not model.descriptor_config.uses_active_ao_counts:
            return
        if native_backend != "cpu":
            raise ValueError(
                f"{NATIVE_SHELL_ACTIVE_AO_PROJECTION} requires CPU native SCC"
            )
        parameter = next(model.parameters())
        tensors = (*model.parameters(), *model.buffers())
        if parameter.device.type not in {"cpu", "cuda"} or any(
            value.device != parameter.device for value in tensors
        ):
            raise ValueError(
                f"{NATIVE_SHELL_ACTIVE_AO_PROJECTION} requires CPU or CUDA "
                "model tensors on one device"
            )
        if any(
            value.is_floating_point() and value.dtype != parameter.dtype
            for value in tensors
        ):
            raise ValueError("active-AO model tensors must share one floating dtype")
        if parameter.device.type == "cuda" and parameter.dtype != torch.float64:
            raise ValueError("CUDA active-AO models require FP64 model tensors")

    @staticmethod
    def _callback_input_tensor(
        array: np.ndarray, *, device: torch.device, dtype: torch.dtype,
        retain: bool = False,
    ) -> torch.Tensor:
        """Stage host ABI input synchronously and own every retained snapshot.

        CPU tensors can alias native buffers, so retained CPU inputs must be
        copied. CUDA copies already own their storage, but remain blocking:
        xTBloom is allowed to reuse the ABI buffer as soon as this callback
        returns. No detached host intermediate participates in the NN graph.
        """

        source = array.copy() if retain and device.type == "cpu" else array
        return torch.as_tensor(source).to(device=device, dtype=dtype)

    @staticmethod
    def _load_library(
        path: str | os.PathLike[str] | None,
        *,
        kind: Literal["cpu", "cuda"] = "cpu",
        require_device_symbols: bool = False,
    ) -> ctypes.CDLL:
        """Load the explicitly selected private shared library."""

        return load_native_library(
            path,
            kind=kind,
            require_device_symbols=require_device_symbols,
        )

    def _configure_library(self) -> None:
        library = self._library
        library.xtbloom_get_last_error.argtypes = []
        library.xtbloom_get_last_error.restype = ctypes.c_char_p
        library.xtbloom_status_string.argtypes = [ctypes.c_int32]
        library.xtbloom_status_string.restype = ctypes.c_char_p
        library.xtbloom_context_options_init.argtypes = [
            ctypes.POINTER(_ContextOptions),
            ctypes.c_size_t,
        ]
        library.xtbloom_context_options_init.restype = ctypes.c_int32
        library.xtbloom_context_create.argtypes = [
            ctypes.POINTER(_ContextOptions),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.xtbloom_context_create.restype = ctypes.c_int32
        library.xtbloom_context_destroy.argtypes = [ctypes.c_void_p]
        library.xtbloom_context_destroy.restype = None
        library.xtbloom_batch_init.argtypes = [ctypes.POINTER(_Batch), ctypes.c_size_t]
        library.xtbloom_batch_init.restype = ctypes.c_int32
        library.xtbloom_compute_options_init.argtypes = [
            ctypes.POINTER(_ComputeOptions),
            ctypes.c_size_t,
        ]
        library.xtbloom_compute_options_init.restype = ctypes.c_int32
        library.xtbloom_batch_result_init.argtypes = [
            ctypes.POINTER(_BatchResult),
            ctypes.c_size_t,
        ]
        library.xtbloom_batch_result_init.restype = ctypes.c_int32
        library.xtbloom_compute.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Batch),
            ctypes.POINTER(_ComputeOptions),
            ctypes.POINTER(_BatchResult),
        ]
        library.xtbloom_compute.restype = ctypes.c_int32
        missing_scc_symbols = [
            name for name in _GFN2_SCC_API_SYMBOLS if not hasattr(library, name)
        ]
        if len(missing_scc_symbols) == len(_GFN2_SCC_API_SYMBOLS):
            self._gfn2_scc_api: dict[str, Any] | None = None
        elif missing_scc_symbols:
            missing = ", ".join(missing_scc_symbols)
            raise RuntimeError(
                "incompatible xTBloom library: incomplete GFN2 SCC state ABI "
                f"symbols; missing {missing}"
            )
        else:
            scc_api = {name: getattr(library, name) for name in _GFN2_SCC_API_SYMBOLS}
            scc_api["xtbloom_gfn2_scc_state_info_init"].argtypes = [
                ctypes.POINTER(_Gfn2SccStateInfo),
                ctypes.c_size_t,
            ]
            scc_api["xtbloom_gfn2_scc_state_info_init"].restype = ctypes.c_int32
            scc_api["xtbloom_gfn2_scc_state_view_init"].argtypes = [
                ctypes.POINTER(_Gfn2SccStateView),
                ctypes.c_size_t,
            ]
            scc_api["xtbloom_gfn2_scc_state_view_init"].restype = ctypes.c_int32
            scc_api["xtbloom_gfn2_scc_state_export_init"].argtypes = [
                ctypes.POINTER(_Gfn2SccStateExport),
                ctypes.c_size_t,
            ]
            scc_api["xtbloom_gfn2_scc_state_export_init"].restype = ctypes.c_int32
            scc_api["xtbloom_gfn2_scc_observation_init"].argtypes = [
                ctypes.POINTER(_Gfn2SccObservation),
                ctypes.c_size_t,
            ]
            scc_api["xtbloom_gfn2_scc_observation_init"].restype = ctypes.c_int32
            scc_api["xtbloom_gfn2_scc_query_state_info"].argtypes = [
                ctypes.POINTER(_Batch),
                ctypes.POINTER(_ComputeOptions),
                ctypes.POINTER(_Gfn2SccStateInfo),
                _Buffer,
                _Buffer,
                _Buffer,
            ]
            scc_api["xtbloom_gfn2_scc_query_state_info"].restype = ctypes.c_int32
            scc_api["xtbloom_compute_gfn2_scc"].argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_Batch),
                ctypes.POINTER(_ComputeOptions),
                ctypes.POINTER(_Gfn2SccStateView),
                ctypes.POINTER(_BatchResult),
                ctypes.POINTER(_Gfn2SccStateExport),
                ctypes.POINTER(_Gfn2SccObservation),
            ]
            scc_api["xtbloom_compute_gfn2_scc"].restype = ctypes.c_int32
            self._gfn2_scc_api = scc_api
        library.xtbloom_context_set_external_energy_callback.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        library.xtbloom_context_set_external_energy_callback.restype = ctypes.c_int32
        if self.native_backend == "cuda-device":
            library.xtbloom_context_set_external_energy_device_model.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_DeviceModel),
            ]
            library.xtbloom_context_set_external_energy_device_model.restype = (
                ctypes.c_int32
            )
            library.xtbloom_context_copy_external_energy_device_gradients.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
            ]
            library.xtbloom_context_copy_external_energy_device_gradients.restype = (
                ctypes.c_int32
            )

    def _install_device_model(self, *, training: bool | None = None) -> None:
        """Flatten and upload the checkpoint, optionally enabling gradients."""

        if self._context is None:
            raise RuntimeError("NativeSCCBridge is closed")
        state = self.model.state_dict()
        chunks = []
        for name in _DEVICE_PARAMETER_NAMES:
            if name not in state:
                raise ValueError(f"device evaluator checkpoint is missing {name}")
            chunks.append(
                state[name]
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .numpy()
                .ravel()
            )
        if self.model.element_constants is not None:
            chunks.append(
                self.model.element_constants
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .numpy()
                .ravel()
            )
        else:
            chunks.append(
                np.zeros(self.model.max_atomic_number + 1, dtype=np.float64)
            )
        self._device_parameter_array = np.ascontiguousarray(
            np.concatenate(chunks), dtype=np.float64
        )
        spec = _DeviceModel()
        spec.struct_size = ctypes.sizeof(spec)
        spec.api_version = _API_VERSION
        spec.geometry_dim = self.model.geometry_dim
        spec.electronic_dim = self.model.electronic_dim
        spec.hidden_dim = self.model.hidden_dim
        spec.max_atomic_number = self.model.max_atomic_number
        spec.projection_width = self.model.electronic_dim // 2
        spec.radial_count = self.n_radial
        spec.output_scale = self.model.output_scale
        spec.parameters = _native_buffer(self._device_parameter_array)
        use_training = self.device_training if training is None else bool(training)
        spec.flags = (1 << 0) | (1 << 1) | (
            _DEVICE_TRAINING_GRADIENT if use_training else 0
        )
        spec.reserved = 0
        self._device_model_spec = spec
        status = self._library.xtbloom_context_set_external_energy_device_model(
            self._context, ctypes.byref(spec)
        )
        self._check_status(status, "installing DeepXTB CUDA device model")

    def _device_parameter_tensors(self) -> list[torch.Tensor]:
        """Return trainable tensors in the native flat-checkpoint order."""

        parameters = dict(self.model.named_parameters())
        result: list[torch.Tensor] = []
        for name in _DEVICE_PARAMETER_NAMES:
            try:
                result.append(parameters[name])
            except KeyError as exc:  # pragma: no cover - constructor invariants
                raise RuntimeError(
                    f"device checkpoint parameter is missing {name}"
                ) from exc
        if self.model.element_constants is not None:
            result.append(self.model.element_constants)
        else:
            parameter = next(self.model.parameters())
            result.append(
                torch.zeros(
                    self.model.max_atomic_number + 1,
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )
        return result

    def _copy_device_parameter_gradient(self) -> np.ndarray:
        """Download the last native CUDA energy gradient checkpoint vector."""

        if self._context is None or self._device_model_spec is None:
            raise RuntimeError("NativeSCCBridge is closed")
        if (self._device_model_spec.flags & _DEVICE_TRAINING_GRADIENT) == 0:
            raise RuntimeError(
                "device-training gradients were not enabled for this bridge"
            )
        if self._device_parameter_array is None:
            raise RuntimeError("device model parameters are not installed")
        gradient = np.empty_like(self._device_parameter_array)
        status = self._library.xtbloom_context_copy_external_energy_device_gradients(
            self._context,
            gradient.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            gradient.size,
        )
        self._check_status(status, "copying DeepXTB CUDA device gradients")
        if not np.isfinite(gradient).all():
            raise RuntimeError(
                "DeepXTB CUDA device gradient contains non-finite values"
            )
        return gradient

    def _create_context(self, *, backend: int | None = None) -> ctypes.c_void_p:
        options = _ContextOptions()
        status = self._library.xtbloom_context_options_init(
            ctypes.byref(options), ctypes.sizeof(options)
        )
        self._check_status(status, "initializing xTBloom context options")
        if backend is None:
            backend = (
                _BACKEND_CUDA
                if self.native_backend in {"cuda-host-staged", "cuda-device"}
                else _BACKEND_CPU
            )
        options.backend = backend
        options.cpu_threads = self.cpu_threads
        context = ctypes.c_void_p()
        status = self._library.xtbloom_context_create(
            ctypes.byref(options), ctypes.byref(context)
        )
        self._check_status(
            status, f"creating xTBloom context (backend={options.backend})"
        )
        if not context:
            raise RuntimeError(
                "xTBloom returned a null context after successful creation"
            )
        return context

    def _check_status(self, status: int, operation: str) -> None:
        if int(status) == _STATUS_SUCCESS:
            return
        message = self._library.xtbloom_get_last_error()
        detail = message.decode("utf-8", errors="replace") if message else ""
        raise RuntimeError(f"{operation} failed with status {status}: {detail}")

    def _callback_entry(
        self,
        _opaque: ctypes.c_void_p,
        system: int,
        phase: int,
        spin_channels: int,
        atom_count: int,
        nao: int,
        atomic_numbers: Any,
        atomic_number_elements: int,
        positions: Any,
        position_elements: int,
        orbital_to_atom: Any,
        orbital_to_atom_elements: int,
        atom_index_begin: int,
        shell_count: int,
        shell_orbital_offsets: Any,
        shell_orbital_offset_elements: int,
        shell_to_atom: Any,
        shell_to_atom_elements: int,
        principal_quantum_numbers: Any,
        principal_quantum_number_elements: int,
        angular_momenta: Any,
        angular_momentum_elements: int,
        shell_index_begin: int,
        shell_orbital_index_begin: int,
        molecular_charge: float,
        unpaired_electrons: int,
        density: Any,
        density_elements: int,
        overlap: Any,
        overlap_elements: int,
        overlap_gradient: Any,
        overlap_gradient_elements: int,
        projection_orbitals: int,
        projection_shell_count: int,
        projection_shell_orbital_offsets: Any,
        projection_shell_orbital_offset_elements: int,
        projection_shell_to_atom: Any,
        projection_shell_to_atom_elements: int,
        projection_angular_momenta: Any,
        projection_angular_momentum_elements: int,
        projection_overlap: Any,
        projection_overlap_elements: int,
        projection_overlap_gradient: Any,
        projection_overlap_gradient_elements: int,
        hamiltonian: Any,
        hamiltonian_elements: int,
        force: Any,
        force_elements: int,
        energy: Any,
    ) -> int:
        """Translate one native callback into a differentiable PyTorch call."""

        try:
            if (
                system < 0
                or spin_channels not in (1, 2)
                or atom_count <= 0
                or nao <= 0
            ):
                return _STATUS_INVALID_ARGUMENT
            if (
                atomic_number_elements != atom_count
                or position_elements != 3 * atom_count
            ):
                return _STATUS_INVALID_ARGUMENT
            if orbital_to_atom_elements != nao:
                return _STATUS_INVALID_ARGUMENT
            if (
                shell_count <= 0
                or shell_orbital_offset_elements != shell_count + 1
                or shell_to_atom_elements != shell_count
                or principal_quantum_number_elements != shell_count
                or angular_momentum_elements != shell_count
                or shell_index_begin < 0
                or shell_orbital_index_begin < 0
            ):
                return _STATUS_INVALID_ARGUMENT
            numbers = np.ctypeslib.as_array(atomic_numbers, shape=(atom_count,)).copy()
            coords = np.ctypeslib.as_array(positions, shape=(3 * atom_count,)).copy()
            mapping = np.ctypeslib.as_array(orbital_to_atom, shape=(nao,)).copy()
            shell_offsets = np.ctypeslib.as_array(
                shell_orbital_offsets, shape=(shell_orbital_offset_elements,)
            ).copy()
            shell_atoms = np.ctypeslib.as_array(
                shell_to_atom, shape=(shell_to_atom_elements,)
            ).copy()
            shell_principal = np.ctypeslib.as_array(
                principal_quantum_numbers, shape=(principal_quantum_number_elements,)
            ).copy()
            shell_l = np.ctypeslib.as_array(
                angular_momenta, shape=(angular_momentum_elements,)
            ).copy()
            expected_density_elements = spin_channels * nao * nao
            if density_elements != expected_density_elements:
                self._callback_error = ValueError(
                    "native density extent does not match spin channels and AO count; "
                    f"got {density_elements}, expected {expected_density_elements}"
                )
                return _STATUS_INVALID_ARGUMENT
            density_array = np.ctypeslib.as_array(
                density, shape=(density_elements,)
            ).reshape(spin_channels, nao, nao)
            overlap_array = np.ctypeslib.as_array(
                overlap, shape=(overlap_elements,)
            ).reshape(nao, nao)
            expected_overlap_gradient_elements = 3 * atom_count * nao * nao
            if overlap_gradient_elements not in (0, expected_overlap_gradient_elements):
                return _STATUS_INVALID_ARGUMENT
            if overlap_gradient_elements == expected_overlap_gradient_elements:
                overlap_gradient_array = np.ctypeslib.as_array(
                    overlap_gradient, shape=(overlap_gradient_elements,)
                ).reshape(atom_count, 3, nao, nao)
            else:
                overlap_gradient_array = None
            if (
                projection_orbitals <= 0
                or projection_shell_count <= 0
                or projection_shell_orbital_offset_elements
                != projection_shell_count + 1
                or projection_shell_to_atom_elements != projection_shell_count
                or projection_angular_momentum_elements != projection_shell_count
                or projection_overlap_elements != nao * projection_orbitals
            ):
                self._callback_error = ValueError(
                    "native projection metadata does not match its AO dimensions"
                )
                return _STATUS_INVALID_ARGUMENT
            projection_shell_offsets = np.ctypeslib.as_array(
                projection_shell_orbital_offsets,
                shape=(projection_shell_orbital_offset_elements,),
            ).copy()
            projection_shell_atoms = np.ctypeslib.as_array(
                projection_shell_to_atom, shape=(projection_shell_to_atom_elements,)
            ).copy()
            projection_shell_l = np.ctypeslib.as_array(
                projection_angular_momenta,
                shape=(projection_angular_momentum_elements,),
            ).copy()
            if (
                projection_shell_offsets[0] != 0
                or projection_shell_offsets[-1] != projection_orbitals
                or (np.diff(projection_shell_offsets) <= 0).any()
                or (projection_shell_atoms < 0).any()
                or (projection_shell_atoms >= atom_count).any()
                or (projection_shell_l > 2).any()
            ):
                return _STATUS_INVALID_ARGUMENT
            local_mapping = mapping - int(atom_index_begin)
            if (local_mapping < 0).any() or (local_mapping >= atom_count).any():
                return _STATUS_INVALID_ARGUMENT
            local_shell_offsets = shell_offsets - int(shell_orbital_index_begin)
            local_shell_atoms = shell_atoms - int(atom_index_begin)
            if (
                local_shell_offsets[0] != 0
                or local_shell_offsets[-1] != nao
                or (np.diff(local_shell_offsets) <= 0).any()
                or (local_shell_atoms < 0).any()
                or (local_shell_atoms >= atom_count).any()
                or (shell_principal < 1).any()
                or (shell_l > 4).any()
            ):
                return _STATUS_INVALID_ARGUMENT
            # ``auto`` selects the exact 108-function DeepATB basis whenever
            # the model was built for its 216-dimensional charge+spin input.
            # The native-shell path remains available for small compatibility
            # models and for debugging the original callback seam.
            use_deeptab = self.projection_mode == "deeptab" or (
                self.projection_mode == "auto"
                and projection_orbitals == 108 * atom_count
                and self.model.electronic_dim == 216
            )
            if (
                self.projection_mode == "deeptab"
                and projection_orbitals != 108 * atom_count
            ):
                self._callback_error = ValueError(
                    "DeepATB projection mode requires 108 projection orbitals per atom"
                )
                return _STATUS_INVALID_ARGUMENT
            overlap_shell_arrays: list[np.ndarray] = []
            projection_gradient_arrays: list[np.ndarray | None] = []
            projection_mode_name = "shell-aware-overlap"
            descriptor_config = self.model.descriptor_config
            active_ao_counts: tuple[int, ...] | None = None
            if use_deeptab:
                if self.model.electronic_dim != 216:
                    self._callback_error = ValueError(
                        "DeepATB projection mode requires model.electronic_dim=216"
                    )
                    return _STATUS_INVALID_ARGUMENT
                projection_array = np.ctypeslib.as_array(
                    projection_overlap, shape=(projection_overlap_elements,)
                ).reshape(nao, projection_orbitals)
                projection_mode_name = "deeptab-108"
                if projection_shell_count != 36 * atom_count:
                    self._callback_error = ValueError(
                        "DeepATB projection metadata must contain 36 shells per atom"
                    )
                    return _STATUS_INVALID_ARGUMENT
                for radial_group, width_group in ((0, 1), (12, 3), (24, 5)):
                    for radial in range(12):
                        columns = []
                        shell_indices = []
                        for atom in range(atom_count):
                            shell_index = atom * 36 + radial_group + radial
                            shell_indices.append(shell_index)
                            if (
                                int(projection_shell_atoms[shell_index]) != atom
                                or int(projection_shell_l[shell_index])
                                != (
                                    0
                                    if width_group == 1
                                    else 1
                                    if width_group == 3
                                    else 2
                                )
                                or int(
                                    projection_shell_offsets[shell_index + 1]
                                    - projection_shell_offsets[shell_index]
                                )
                                != width_group
                            ):
                                self._callback_error = ValueError(
                                    "DeepATB projection shell metadata is not "
                                    "atom-major"
                                )
                                return _STATUS_INVALID_ARGUMENT
                            begin = int(projection_shell_offsets[shell_index])
                            end = int(projection_shell_offsets[shell_index + 1])
                            columns.append(projection_array[:, begin:end])
                        overlap_shell_arrays.append(np.stack(columns, axis=1))
                        if phase == _PHASE_FORCE:
                            if projection_overlap_gradient_elements == 0:
                                self._callback_error = ValueError(
                                    "native force callback requires DeepATB "
                                    "projection derivatives"
                                )
                                return _STATUS_INVALID_ARGUMENT
                            projection_gradient_array = np.ctypeslib.as_array(
                                projection_overlap_gradient,
                                shape=(projection_overlap_gradient_elements,),
                            ).reshape(atom_count, 3, nao, projection_orbitals)
                            gradient_columns = []
                            for shell_index in shell_indices:
                                begin = int(projection_shell_offsets[shell_index])
                                end = int(projection_shell_offsets[shell_index + 1])
                                gradient_columns.append(
                                    projection_gradient_array[:, :, :, begin:end]
                                )
                            projection_gradient_arrays.append(
                                np.stack(gradient_columns, axis=3)
                            )
                        else:
                            projection_gradient_arrays.append(None)
            else:
                width = self.projection_width
                if width is None:
                    width = max(
                        int(np.count_nonzero(local_mapping == atom))
                        for atom in range(atom_count)
                    )
                if width < 1:
                    self._callback_error = ValueError(
                        "native-shell projection width must be positive"
                    )
                    return _STATUS_INVALID_ARGUMENT
                if descriptor_config.mode == "smooth_trace":
                    expected_width = descriptor_config.expected_width((width,))
                    if self.model.electronic_dim != expected_width:
                        self._callback_error = ValueError(
                            "model.electronic_dim must equal "
                            "smooth_trace output width"
                        )
                        return _STATUS_INVALID_ARGUMENT
                elif self.model.electronic_dim != 2 * width:
                    self._callback_error = ValueError(
                        "model.electronic_dim must equal twice the AO "
                        "projection width; "
                        f"got {self.model.electronic_dim} and {2 * width}"
                    )
                    return _STATUS_INVALID_ARGUMENT
                if phase == _PHASE_FORCE and overlap_gradient_array is None:
                    self._callback_error = ValueError(
                        "native force callback requires AO overlap coordinate "
                        "derivatives"
                    )
                    return _STATUS_INVALID_ARGUMENT
                projection = np.zeros((nao, atom_count, width), dtype=np.float64)
                counters = np.zeros(atom_count, dtype=np.int64)
                projection_assignments: list[tuple[int, int, int]] = []
                for shell in range(shell_count):
                    atom = int(local_shell_atoms[shell])
                    ao_begin = int(local_shell_offsets[shell])
                    ao_end = int(local_shell_offsets[shell + 1])
                    expected_shell_width = 2 * int(shell_l[shell]) + 1
                    if ao_end - ao_begin != expected_shell_width:
                        self._callback_error = ValueError(
                            "native shell metadata does not match spherical AO width; "
                            f"shell {shell} has {ao_end - ao_begin} AOs, expected "
                            f"{expected_shell_width} for l={int(shell_l[shell])}"
                        )
                        return _STATUS_INVALID_ARGUMENT
                    for ao in range(ao_begin, ao_end):
                        if int(local_mapping[ao]) != atom:
                            self._callback_error = ValueError(
                                f"native AO {ao} mapping disagrees with shell {shell}"
                            )
                            return _STATUS_INVALID_ARGUMENT
                        slot = int(counters[atom])
                        if slot >= width:
                            self._callback_error = ValueError(
                                f"native-shell projection width {width} is too small "
                                f"for the active AOs of atom {atom}"
                            )
                            return _STATUS_INVALID_ARGUMENT
                        projection[:, atom, slot] = overlap_array[:, ao]
                        projection_assignments.append((ao, atom, slot))
                        counters[atom] += 1
                if (counters == 0).any():
                    self._callback_error = ValueError(
                        "native-shell metadata must provide at least one AO per atom"
                    )
                    return _STATUS_INVALID_ARGUMENT
                if (
                    descriptor_config.mode == "smooth_trace"
                    and not descriptor_config.uses_active_ao_counts
                    and (counters != width).any()
                ):
                    self._callback_error = ValueError(
                        "pdm-smooth-trace-v1 requires every atom to fill the "
                        f"projection width; use {NATIVE_SHELL_ACTIVE_AO_PROJECTION} "
                        "for mixed AO counts or padding"
                    )
                    return _STATUS_INVALID_ARGUMENT
                if descriptor_config.uses_active_ao_counts:
                    active_ao_counts = tuple(int(count) for count in counters)
                overlap_shell_arrays = [projection]
                projection_gradient_arrays = [None]

            condition = ChargeSpinCondition(
                float(molecular_charge), int(unpaired_electrons) + 1
            )
            dtype = next(self.model.parameters()).dtype
            device = next(self.model.parameters()).device
            number_tensor = torch.as_tensor(
                numbers, device=device, dtype=torch.long
            ).unsqueeze(0)
            position_tensor = torch.as_tensor(
                coords.reshape(atom_count, 3), device=device, dtype=dtype
            ).unsqueeze(0)
            if phase == _PHASE_FORCE:
                # The force phase is an additive post-SCC hook.  Autograd
                # covers the explicit geometry branch, while the native AO
                # overlap derivative below supplies the projection/Pulay
                # contribution for this shell-aware research projection.
                position_tensor = position_tensor.requires_grad_(True)
            geometry = radial_geometry_features(
                number_tensor, position_tensor, n_radial=self.n_radial
            ) if self.geometry_builder is None else self.geometry_builder(
                number_tensor, position_tensor
            )
            geometry = torch.as_tensor(
                geometry, device=device, dtype=dtype
            )
            if (
                geometry.ndim != 3
                or geometry.shape != (1, atom_count, self.model.geometry_dim)
                or not torch.isfinite(geometry).all()
            ):
                self._callback_error = ValueError(
                    "geometry_builder must return finite features with shape "
                    f"(1, {atom_count}, {self.model.geometry_dim})"
                )
                return _STATUS_INVALID_ARGUMENT
            # Native xTBloom may reuse the callback density buffer on the next
            # SCC solve or release it when the context closes.  Only the
            # retained energy graph crosses that callback lifetime, so give it
            # an owned snapshot without copying short-lived callback inputs.
            density_tensor = self._callback_input_tensor(
                density_array, device=device, dtype=dtype,
                retain=phase == _PHASE_ENERGY and self._retain_energy_graph,
            ).unsqueeze(0)
            if phase == _PHASE_ENERGY and self._retain_energy_graph:
                # Keep the converged density as a live leaf for callers that
                # provide an external SCC residual/Jacobian to the implicit
                # adjoint helper. Native xTBloom itself is still outside this
                # graph; this does not claim a device residual is available.
                density_tensor = density_tensor.detach().requires_grad_(True)
                self._last_density_state_tensor = density_tensor
            density_charge = density_tensor.sum(dim=1)
            density_spin = (
                density_tensor[:, 0] - density_tensor[:, 1]
                if spin_channels == 2
                else torch.zeros_like(density_charge)
            )
            if phase == _PHASE_ENERGY:
                self._last_density_charge = density_array.sum(axis=0).copy()
                self._last_density_spin = (
                    (density_array[0] - density_array[1]).copy()
                    if spin_channels == 2
                    else np.zeros((nao, nao), dtype=np.float64)
                )
            overlap_tensors = [
                self._callback_input_tensor(value, device=device, dtype=dtype)
                for value in overlap_shell_arrays
            ]
            if getattr(self, "_capture_baseline_inputs", False):
                # Observe the uncorrected eigensolve. Do not evaluate the NN,
                # modify Hamiltonians, or add a learned energy at any phase.
                if phase == _PHASE_POTENTIAL:
                    if (
                        not bool(hamiltonian)
                        or hamiltonian_elements != spin_channels * nao * nao
                        or bool(force) or force_elements != 0
                    ):
                        return _STATUS_INVALID_ARGUMENT
                elif phase == _PHASE_ENERGY:
                    if (
                        bool(hamiltonian) or hamiltonian_elements != 0
                        or bool(force) or force_elements != 0
                    ):
                        return _STATUS_INVALID_ARGUMENT
                    self._last_baseline_inputs = {
                        "geometry_features": geometry.detach().cpu().numpy().copy(),
                        "density_charge": density_charge.detach().cpu().numpy().copy(),
                        "density_spin": density_spin.detach().cpu().numpy().copy(),
                        "overlap_shells": tuple(
                            value.copy() for value in overlap_shell_arrays
                        ),
                        "active_ao_counts": tuple(int(x) for x in active_ao_counts),
                    }
                else:
                    return _STATUS_INVALID_ARGUMENT
                if not bool(energy):
                    return _STATUS_INVALID_ARGUMENT
                energy[0] = 0.0
                self._last_callback_metadata = {
                    "baseline_observer": True, "learned_potential_injected": False,
                    "correction_energy_hartree": 0.0, "source": BASELINE_SOURCE,
                }
                return _STATUS_SUCCESS
            if phase == _PHASE_FORCE:
                overlap_tensors = [
                    value.requires_grad_(True) for value in overlap_tensors
                ]
            result = self.model.correction_from_density(
                geometry,
                number_tensor,
                condition,
                density_charge,
                overlap_tensors,
                density_spin,
                active_ao_counts=active_ao_counts,
                create_graph=(
                    phase == _PHASE_FORCE
                    or (phase == _PHASE_ENERGY and self._retain_energy_graph)
                ),
                detach_density=not (
                    phase == _PHASE_ENERGY and self._retain_energy_graph
                ),
            )
            if phase == _PHASE_ENERGY:
                # Keep only the most recent SCC energy graph. Earlier callback
                # graphs are no longer needed once xTBloom has mixed that
                # iteration's density, so replacing this reference bounds
                # Python autograd memory during long SCC runs.
                self._last_correction_energy_tensor = result.energy[0]
            if phase == _PHASE_POTENTIAL:
                if (
                    not bool(hamiltonian)
                    or hamiltonian_elements != spin_channels * nao * nao
                    or bool(force)
                    or force_elements != 0
                ):
                    return _STATUS_INVALID_ARGUMENT
                target = np.ctypeslib.as_array(
                    hamiltonian, shape=(hamiltonian_elements,)
                ).reshape(spin_channels, nao, nao)
                alpha = result.potential_alpha.detach().cpu().numpy()[0]
                beta = result.potential_beta.detach().cpu().numpy()[0]
                target[0] += alpha
                if spin_channels == 2:
                    target[1] += beta
            elif phase == _PHASE_ENERGY:
                if (
                    bool(hamiltonian)
                    or hamiltonian_elements != 0
                    or bool(force)
                    or force_elements != 0
                ):
                    return _STATUS_INVALID_ARGUMENT
            elif phase == _PHASE_FORCE:
                if (
                    bool(hamiltonian)
                    or hamiltonian_elements != 0
                    or not bool(force)
                    or force_elements != 3 * atom_count
                ):
                    return _STATUS_INVALID_ARGUMENT
                (position_gradient,) = torch.autograd.grad(
                    result.energy.sum(),
                    position_tensor,
                    create_graph=self._retain_energy_graph,
                    retain_graph=True,
                )
                projection_gradient_tensors = torch.autograd.grad(
                    result.energy.sum(),
                    overlap_tensors,
                    create_graph=self._retain_energy_graph,
                    retain_graph=self._retain_energy_graph,
                )
                projection_force = np.zeros((atom_count, 3), dtype=np.float64)
                projection_force_tensor = torch.zeros(
                    (atom_count, 3), device=device, dtype=dtype
                )
                if use_deeptab:
                    for gradient_array, gradient_tensor in zip(
                        projection_gradient_arrays,
                        projection_gradient_tensors,
                        strict=True,
                    ):
                        if gradient_array is None:
                            raise RuntimeError(
                                "missing DeepATB projection derivative in force phase"
                            )
                        projection_force -= np.einsum(
                            "dxrap,rap->dx",
                            gradient_array,
                            gradient_tensor.detach().cpu().numpy(),
                        )
                        projection_force_tensor = projection_force_tensor - (
                            torch.einsum(
                                "dxrap,rap->dx",
                                torch.as_tensor(
                                    gradient_array, device=device, dtype=dtype
                                ),
                                gradient_tensor,
                            )
                        )
                else:
                    (projection_gradient_tensor,) = projection_gradient_tensors
                    projection_gradient = np.zeros(
                        (atom_count, 3, nao, atom_count, width), dtype=np.float64
                    )
                    for ao, atom, slot in projection_assignments:
                        projection_gradient[:, :, :, atom, slot] = (
                            overlap_gradient_array[:, :, :, ao]
                        )
                    projection_force = -np.einsum(
                        "dxrap,rap->dx",
                        projection_gradient,
                        projection_gradient_tensor.detach().cpu().numpy(),
                    )
                    projection_force_tensor = -torch.einsum(
                        "dxrap,rap->dx",
                        torch.as_tensor(
                            projection_gradient, device=device, dtype=dtype
                        ),
                        projection_gradient_tensor,
                    )
                analytic_force_tensor = -position_gradient[0] + projection_force_tensor
                self._last_correction_force_tensor = analytic_force_tensor
                force_array = np.ctypeslib.as_array(
                    force, shape=(force_elements,)
                )
                force_array[...] = (
                    -position_gradient.detach().cpu().numpy()[0] + projection_force
                ).reshape(-1)
            else:
                return _STATUS_INVALID_ARGUMENT
            if not bool(energy):
                return _STATUS_INVALID_ARGUMENT
            energy[0] = float(result.energy.detach().cpu().numpy()[0])
            self._last_callback_metadata = {
                "system": int(system),
                "phase": (
                    "potential"
                    if phase == _PHASE_POTENTIAL
                    else "energy"
                    if phase == _PHASE_ENERGY
                    else "force"
                ),
                "spin_channels": int(spin_channels),
                "atom_count": int(atom_count),
                "nao": int(nao),
                "shell_count": int(shell_count),
                "shell_index_begin": int(shell_index_begin),
                "shell_orbital_offsets": local_shell_offsets.astype(np.int64).tolist(),
                "shell_to_atom": local_shell_atoms.astype(np.int64).tolist(),
                "shell_principal_quantum_numbers": shell_principal.astype(
                    np.int64
                ).tolist(),
                "shell_angular_momenta": shell_l.astype(np.int64).tolist(),
                "projection_mode": projection_mode_name,
                "projection_orbitals": int(projection_orbitals),
                "projection_shell_count": int(projection_shell_count),
                "charge": float(molecular_charge),
                "multiplicity": int(unpaired_electrons) + 1,
                "nn_device": str(device),
                "descriptor": result.descriptor.metadata,
            }
            return _STATUS_SUCCESS
        except BaseException as exc:  # ctypes callbacks must never unwind into C++.
            self._callback_error = exc
            return _STATUS_INTERNAL_ERROR

    def _set_callback(self, enabled: bool) -> None:
        if self._context is None:
            raise RuntimeError("NativeSCCBridge is closed")
        callback = ctypes.cast(self._callback, ctypes.c_void_p) if enabled else None
        status = self._library.xtbloom_context_set_external_energy_callback(
            self._context, callback, None
        )
        self._check_status(status, "toggling DeepXTB callback")

    def _set_device_model(self, enabled: bool) -> None:
        """Temporarily toggle the native CUDA evaluator for baseline probes."""

        if self._context is None or self._device_model_spec is None:
            raise RuntimeError("Native device model is not installed")
        model = ctypes.byref(self._device_model_spec) if enabled else None
        status = self._library.xtbloom_context_set_external_energy_device_model(
            self._context, model
        )
        self._check_status(status, "toggling DeepXTB CUDA device model")

    def _compute_native(
        self,
        structure: StructureInput,
        *,
        callback_enabled: bool,
        request_forces: bool,
        diagnostic_only: bool = False,
        scc_state_io: _Gfn2SccStateTransaction | None = None,
    ) -> BackendResult:
        """Run one native call and validate its result before exposing it."""

        if self._context is None:
            raise RuntimeError("NativeSCCBridge is closed")
        baseline_cpu = (
            self.native_backend == "cuda-host-staged" and not callback_enabled
        )
        context = self._baseline_context if baseline_cpu else self._context
        if context is None:
            raise RuntimeError(
                "host-staged same-library CPU baseline context unavailable"
            )
        if callback_enabled:
            self._check_active_ao_devices(self.model, self.native_backend)

        settings = self.calculation_settings
        numbers = np.ascontiguousarray(structure.atomic_numbers, dtype=np.int32)
        positions = np.ascontiguousarray(structure.positions, dtype=np.float64)
        atom_offsets = np.asarray([0, numbers.size], dtype=np.int64)
        charges = np.asarray([structure.charge], dtype=np.float64)
        unpaired = np.asarray([structure.multiplicity - 1], dtype=np.int32)
        spin_channels = np.asarray([structure.condition.spin_channels], dtype=np.int32)
        energies = np.full(1, np.nan, dtype=np.float64)
        forces = np.full((numbers.size, 3), np.nan, dtype=np.float64)
        atomic_charges = np.full(numbers.size, np.nan, dtype=np.float64)
        iterations = np.full(1, -1, dtype=np.int32)
        converged = np.zeros(1, dtype=np.uint8)
        statuses = np.full(1, _STATUS_INTERNAL_ERROR, dtype=np.int32)

        batch = _Batch()
        self._check_status(
            self._library.xtbloom_batch_init(ctypes.byref(batch), ctypes.sizeof(batch)),
            "initializing xTBloom batch",
        )
        batch.batch_size = 1
        batch.total_atoms = numbers.size
        batch.atom_offsets = _native_buffer(atom_offsets)
        batch.atomic_numbers = _native_buffer(numbers)
        batch.positions = _native_buffer(positions)
        batch.molecular_charges = _native_buffer(charges)
        batch.unpaired_electrons = _native_buffer(unpaired)
        batch.spin_channels = _native_buffer(spin_channels)

        options = _ComputeOptions()
        self._check_status(
            self._library.xtbloom_compute_options_init(
                ctypes.byref(options), ctypes.sizeof(options)
            ),
            "initializing xTBloom compute options",
        )
        options.model = _MODEL_GFN2
        options.flags = _COMPUTE_ENERGY | _COMPUTE_ATOMIC_CHARGES
        if request_forces:
            options.flags |= _COMPUTE_FORCES
        options.max_scc_iterations = settings.max_scc_iterations
        options.charge_tolerance = settings.charge_tolerance
        options.energy_tolerance = settings.energy_tolerance
        options.electronic_temperature = settings.electronic_temperature

        result = _BatchResult()
        self._check_status(
            self._library.xtbloom_batch_result_init(
                ctypes.byref(result), ctypes.sizeof(result)
            ),
            "initializing xTBloom result",
        )
        result.energies = _native_output(energies)
        result.atomic_charges = _native_output(atomic_charges)
        result.scc_iterations = _native_output(iterations)
        result.scc_converged = _native_output(converged)
        result.per_system_status = _native_output(statuses)
        if request_forces:
            result.forces = _native_output(forces)

        callback_error = None
        state_export: _Gfn2SccStateExport | None = None
        expected_representation_hash: int | None = None
        if scc_state_io is not None:
            api = self._gfn2_scc_api
            if api is None:
                raise RuntimeError("selected xTBloom library lacks GFN2 SCC state I/O")
            options.scc_start_mode = _SCC_START_FRESH
            info = _Gfn2SccStateInfo()
            self._check_status(
                api["xtbloom_gfn2_scc_state_info_init"](
                    ctypes.byref(info), ctypes.sizeof(info)
                ),
                "initializing xTBloom GFN2 SCC state info",
            )
            empty = _empty_host_buffer()
            self._check_status(
                api["xtbloom_gfn2_scc_query_state_info"](
                    ctypes.byref(batch),
                    ctypes.byref(options),
                    ctypes.byref(info),
                    empty,
                    empty,
                    empty,
                ),
                "querying xTBloom GFN2 SCC state info",
            )
            if (
                info.struct_size != ctypes.sizeof(info)
                or info.api_version != NATIVE_ABI_VERSION
                or info.schema_version != GFN2_SCC_STATE_SCHEMA_REDUCED_V1
                or info.model != _MODEL_GFN2
                or info.batch_size != 1
                or info.total_atoms != numbers.size
                or info.total_shells != scc_state_io.shell_count
                or info.total_spin_shells != scc_state_io.shell_count
                or info.total_spin_atoms != numbers.size
                or info.representation_hash == 0
            ):
                raise RuntimeError("incompatible xTBloom GFN2 SCC state info")
            expected_representation_hash = int(info.representation_hash)

            initial_view_arg = None
            initial_buffers: tuple[np.ndarray, ...] = ()
            if scc_state_io.initial_state is not None:
                n_shells = scc_state_io.shell_count
                n_atoms = numbers.size
                packed = scc_state_io.initial_state.values
                in_qsh = np.ascontiguousarray(packed[:n_shells], dtype=np.float64)
                in_dip = np.ascontiguousarray(
                    packed[n_shells : n_shells + 3 * n_atoms], dtype=np.float64
                )
                in_quad = np.ascontiguousarray(
                    packed[n_shells + 3 * n_atoms :], dtype=np.float64
                )
                initial_buffers = (in_qsh, in_dip, in_quad)
                view = _Gfn2SccStateView()
                self._check_status(
                    api["xtbloom_gfn2_scc_state_view_init"](
                        ctypes.byref(view), ctypes.sizeof(view)
                    ),
                    "initializing xTBloom GFN2 SCC state view",
                )
                if (
                    view.struct_size != ctypes.sizeof(view)
                    or view.api_version != NATIVE_ABI_VERSION
                ):
                    raise RuntimeError("incompatible xTBloom GFN2 SCC state view")
                view.schema_version = info.schema_version
                view.model = info.model
                view.batch_size = info.batch_size
                view.total_atoms = info.total_atoms
                view.total_shells = info.total_shells
                view.total_orbitals = info.total_orbitals
                view.total_spin_shells = info.total_spin_shells
                view.total_spin_atoms = info.total_spin_atoms
                view.representation_hash = info.representation_hash
                view.shell_charges = _native_buffer(in_qsh)
                view.atomic_dipoles = _native_buffer(in_dip)
                view.atomic_quadrupoles = _native_buffer(in_quad)
                initial_view_arg = ctypes.byref(view)

            state_export = _Gfn2SccStateExport()
            self._check_status(
                api["xtbloom_gfn2_scc_state_export_init"](
                    ctypes.byref(state_export), ctypes.sizeof(state_export)
                ),
                "initializing xTBloom GFN2 SCC state export",
            )
            if (
                state_export.struct_size != ctypes.sizeof(state_export)
                or state_export.api_version != NATIVE_ABI_VERSION
            ):
                raise RuntimeError("incompatible xTBloom GFN2 SCC state export")
            state_export.shell_charges = _native_output(scc_state_io.shell_charges)
            state_export.atomic_dipoles = _native_output(scc_state_io.atomic_dipoles)
            state_export.atomic_quadrupoles = _native_output(
                scc_state_io.atomic_quadrupoles
            )

            observation = _Gfn2SccObservation()
            self._check_status(
                api["xtbloom_gfn2_scc_observation_init"](
                    ctypes.byref(observation), ctypes.sizeof(observation)
                ),
                "initializing xTBloom GFN2 SCC observation",
            )
            if (
                observation.struct_size != ctypes.sizeof(observation)
                or observation.api_version != NATIVE_ABI_VERSION
            ):
                raise RuntimeError("incompatible xTBloom GFN2 SCC observation")
            observation.first_residual_rms = _native_output(
                scc_state_io.first_residual_rms
            )

            fresh_context = self._create_context(backend=_BACKEND_CPU)
            try:
                status = api["xtbloom_compute_gfn2_scc"](
                    fresh_context,
                    ctypes.byref(batch),
                    ctypes.byref(options),
                    initial_view_arg,
                    ctypes.byref(result),
                    ctypes.byref(state_export),
                    ctypes.byref(observation),
                )
                self._check_status(status, "computing xTBloom GFN2 SCC state I/O")
            finally:
                self._library.xtbloom_context_destroy(fresh_context)
            del initial_buffers
        else:
            previous_error = self._callback_error
            self._callback_error = None
            if callback_enabled:
                self._last_density_charge = None
                self._last_density_spin = None
                self._last_correction_energy_tensor = None
                self._last_correction_force_tensor = None
                self._last_density_state_tensor = None
            if self.native_backend == "cuda-device":
                self._set_device_model(callback_enabled)
            elif callback_enabled:
                self._set_callback(True)
            elif not baseline_cpu:
                self._set_callback(False)
            try:
                status = self._library.xtbloom_compute(
                    context, ctypes.byref(batch), ctypes.byref(options),
                    ctypes.byref(result),
                )
            finally:
                if self.native_backend == "cuda-device":
                    # Keep the training gradient until it is downloaded.
                    if not (self.device_training and callback_enabled):
                        self._set_device_model(True)
                elif callback_enabled:
                    self._set_callback(True)
            callback_error = self._callback_error
            self._callback_error = previous_error
        try:
            validation_message = _validate_scc_result(
                overall_status=status,
                per_system_status=statuses,
                scc_converged=converged,
                scc_iterations=iterations,
                energies=energies,
                forces=forces if request_forces else None,
                charges=atomic_charges,
                expected_atom_count=numbers.size,
                request_forces=request_forces,
                member="member 0",
                max_scc_iterations=self.max_scc_iterations,
                charge_tolerance=self.charge_tolerance,
                energy_tolerance=self.energy_tolerance,
                diagnostic_only=diagnostic_only,
                additional_values=(
                    {
                        "density_charge": self._last_density_charge,
                        "density_spin": self._last_density_spin,
                    }
                    if callback_enabled and self.native_backend != "cuda-device"
                    else None
                ),
            )
        except SCCValidationError as validation_error:
            if callback_error is None:
                raise
            raise SCCValidationError(
                f"{validation_error}; callback error: {callback_error}",
                member=validation_error.member,
                iterations=validation_error.iterations,
                max_scc_iterations=validation_error.max_scc_iterations,
                charge_tolerance=validation_error.charge_tolerance,
                energy_tolerance=validation_error.energy_tolerance,
            ) from callback_error
        if callback_error is not None:
            raise RuntimeError("DeepXTB callback failed") from callback_error
        if state_export is not None and scc_state_io is not None:
            if (
                state_export.valid != 1
                or state_export.schema_version != GFN2_SCC_STATE_SCHEMA_REDUCED_V1
                or int(state_export.representation_hash) != expected_representation_hash
            ):
                raise RuntimeError(
                    "xTBloom returned an invalid exported GFN2 SCC state"
                )
            scc_state_io.representation_hash = expected_representation_hash
        return_value = BackendResult(
            energy=float(energies[0]),
            forces=forces if request_forces else np.zeros_like(positions),
            charges=atomic_charges,
            density_charge=self._last_density_charge if callback_enabled else None,
            density_spin=self._last_density_spin if callback_enabled else None,
            metadata={
                "method": "GFN2-xTB",
                **settings.as_dict(),
                "model_dtype": str(next(self.model.parameters()).dtype),
                "nn_device": str(next(self.model.parameters()).device),
                "representation": self.model.descriptor_config.to_dict(),
                "projection_mode": self.projection_mode,
                "backend": self.native_backend,
                "context_backend": (
                    "cpu" if self.native_backend == "cpu" or baseline_cpu else "cuda"
                ),
                "native_precision": "float64",
                "scc_backend": (
                    "cpu"
                    if self.native_backend == "cpu" or baseline_cpu
                    else "cuda-device"
                    if self.native_backend == "cuda-device" and callback_enabled
                    else "cuda"
                    if self.native_backend == "cuda-device"
                    else "cpu-host-staged"
                ),
                "scc_iterations": int(iterations[0]),
                "scc_converged": bool(converged[0]),
                "scc_status": int(statuses[0]),
                **({
                    "scc_start_mode": "fresh",
                    "scc_mixer_history": int(options.scc_mixer_history),
                    "scc_mixer_damping": float(options.scc_mixer_damping),
                    "scc_mixer": "modified_broyden",
                } if scc_state_io is not None else {}),
                "scc_max_iterations": self.max_scc_iterations,
                "charge_tolerance": self.charge_tolerance,
                "energy_tolerance": self.energy_tolerance,
                "native_callback": bool(callback_enabled),
                "strict_nn_forces": bool(request_forces and callback_enabled),
                "force_components": (
                    "device_geometry_and_overlap_adjoint"
                    if request_forces
                    and callback_enabled
                    and self.native_backend == "cuda-device"
                    else "analytic_geometry_and_overlap_projection"
                    if request_forces and callback_enabled
                    else None
                ),
                "callback_metadata": (
                    dict(self._last_callback_metadata) if callback_enabled else {}
                ),
                "scc_validation": (
                    "diagnostic-only" if diagnostic_only else "strict"
                ),
                "scc_valid": validation_message is None,
                **(
                    {"scc_validation_error": validation_message}
                    if validation_message is not None
                    else {}
                ),
            },
        )
        return return_value

    def _compute_native_checked(
        self,
        context: str,
        structure: StructureInput,
        *,
        callback_enabled: bool,
        request_forces: bool,
    ) -> BackendResult:
        """Run a strict native solve and attach its caller context to errors."""

        try:
            result = self._compute_native(
                structure,
                callback_enabled=callback_enabled,
                request_forces=request_forces,
            )
            _require_strict_scc_metadata(
                result.metadata,
                member="member 0",
                consumer="strict native SCC",
            )
            return result
        except Exception as error:
            raise _contextualize_scc_error(error, context) from error

    def diagnostic_singlepoint(
        self,
        structure: StructureInput,
        *,
        callback_enabled: bool = False,
        request_forces: bool = False,
    ) -> BackendResult:
        """Inspect one native result without strict SCC convergence gating.

        This explicitly diagnostic-only path may return a finite,
        unconverged result marked with ``scc_valid=False``.  It is not used by
        any strict public or training entry point.
        """

        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be a StructureInput")
        with self._lock:
            return self._compute_native(
                structure,
                callback_enabled=callback_enabled,
                request_forces=request_forces,
                diagnostic_only=True,
            )

    def baseline_singlepoint(
        self, structure: StructureInput, *, request_forces: bool = False,
    ) -> BackendResult:
        """Return uncorrected CPU energy, optional forces, and SCC diagnostics.

        The bridge uses its own loaded library, context and SCC settings, with
        the correction callback disabled. Failed or unconverged SCC raises
        ``SCCValidationError``. Geometry is in bohr, as for corrected SCC.
        """
        if type(request_forces) is not bool:
            raise ValueError("request_forces must be a boolean")
        if self.native_backend != "cpu" or self.electronic_temperature != 0.0:
            raise ValueError("baseline requires zero-temperature CPU SCC")
        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be a StructureInput")
        with self._lock:
            baseline = self._compute_native_checked(
                "baseline SCC solve",
                structure,
                callback_enabled=False,
                request_forces=request_forces,
            )
        baseline.metadata.update({
            "corrected_scc_solves": 0,
            "baseline_scc_solves": 1,
            "force_displaced_scc_solves": 0,
            "total_scc_solves": 1,
            "force_forward_mode": "native" if request_forces else "none",
            "force_parameter_gradient_mode": "none",
            "force_finite_difference_step": None,
        })
        return baseline

    def baseline_energy(self, structure: StructureInput) -> float:
        """Return the same-build zero-temperature GFN2 energy in Hartree."""

        return self.baseline_singlepoint(structure).energy

    @property
    def has_gfn2_scc_state_io(self) -> bool:
        """Whether the loaded xTBloom library exposes upstream GFN2 SCC state I/O."""

        return self._gfn2_scc_api is not None

    def gfn2_scc_state_singlepoint(
        self,
        structure: StructureInput,
        *,
        initial_state: GFN2SCCState | None = None,
        request_forces: bool = False,
    ) -> GFN2SCCIOResult:
        """Export a strict CPU GFN2 reduced state using a fresh native context.

        Supplying a state starts the first SCC step from its packed values.
        Otherwise xTBloom uses its default initial guess.
        """
        if self.native_backend != "cpu" or self.electronic_temperature != 0:
            raise ValueError("GFN2 SCC state I/O requires zero-temperature CPU SCC")
        if type(request_forces) is not bool:
            raise ValueError("request_forces must be a boolean")
        shell_count = _shell_count(structure)
        if initial_state is not None:
            if not isinstance(initial_state, GFN2SCCState):
                raise TypeError("initial_state must be a GFN2SCCState")
            initial_state._require_geometry(structure)
        if not self.has_gfn2_scc_state_io:
            raise RuntimeError("selected xTBloom library lacks GFN2 SCC state I/O")

        n_atoms = structure.atomic_numbers.size
        shell_charges = np.full(shell_count, np.nan, dtype=np.float64)
        atomic_dipoles = np.full(3 * n_atoms, np.nan, dtype=np.float64)
        atomic_quadrupoles = np.full(6 * n_atoms, np.nan, dtype=np.float64)
        residual = np.full(1, np.nan, dtype=np.float64)
        transaction = _Gfn2SccStateTransaction(
            initial_state=initial_state,
            shell_count=shell_count,
            shell_charges=shell_charges,
            atomic_dipoles=atomic_dipoles,
            atomic_quadrupoles=atomic_quadrupoles,
            first_residual_rms=residual,
        )
        with self._lock:
            if self._context is None:
                raise RuntimeError("NativeSCCBridge is closed")
            result = self._compute_native(
                structure,
                callback_enabled=False,
                request_forces=request_forces,
                scc_state_io=transaction,
            )
        if not np.isfinite(residual[0]) or residual[0] < 0:
            raise RuntimeError("xTBloom returned an invalid first SCC residual")
        state_values = np.concatenate(
            (shell_charges, atomic_dipoles, atomic_quadrupoles)
        )
        state = GFN2SCCState(structure, state_values)
        result.metadata.update({
            "initial_state_source": "default" if initial_state is None else "external",
            "scc_state_version": state.state_version,
            "scc_state_sha256": state.state_sha256,
        })
        return GFN2SCCIOResult(result, state, float(residual[0]))

    @property
    def frozen_input_identity(self) -> dict[str, Any]:
        """Exact supported CPU FP64 radial/smooth input and native identity.

        Only the default radial geometry and the safely reconstructed bundle's
        built-in radial callable are self-describing. Arbitrary callables have
        no frozen-snapshot contract, even when their feature widths match.
        """

        from .bundle import RadialInferenceBundle

        parameter = next(self.model.parameters())
        if (
            self.native_backend != "cpu" or self.electronic_temperature != 0.0
            or parameter.device.type != "cpu" or parameter.dtype != torch.float64
            or self.projection_mode != "native-shell"
            or self.model.descriptor_config.descriptor_id != "pdm-smooth-trace-v2"
        ):
            raise ValueError(
                "baseline snapshots require zero-temperature CPU FP64 smooth-v2"
            )
        cutoff = 6.0
        if self.geometry_builder is not None:
            owner = getattr(self.geometry_builder, "__self__", None)
            function = getattr(self.geometry_builder, "__func__", None)
            if (
                type(owner) is not RadialInferenceBundle
                or function is not RadialInferenceBundle.geometry_features
                or owner.model is not self.model
                or owner.config.n_radial != self.n_radial
                or owner.config.descriptor_config != self.model.descriptor_config
            ):
                raise ValueError(
                    "baseline snapshots require a declared built-in radial geometry"
                )
            cutoff = owner.config.cutoff
        return {
            "descriptor": self.model.descriptor_config.to_dict(),
            "projection_mode": self.projection_mode,
            "projection_width": self.projection_width,
            "geometry": {"kind": "radial", "n_radial": self.n_radial,
                         "cutoff_bohr": cutoff},
            "model_dtype": str(parameter.dtype),
            "scc_settings": self.calculation_settings.as_dict(),
            "library_sha256": hashlib.sha256(
                Path(self._library._name).read_bytes()
            ).hexdigest(),
        }

    def capture_baseline_snapshot(
        self, structure: StructureInput,
    ) -> FrozenBaselineSnapshot:
        """Capture owned uncorrected inputs with an exactly zero observer hook.

        This is not detached corrected density. Both learned potential and
        learned energy are zero throughout a real strict baseline SCC solve.
        The result remains usable after later solves or ``close()``.
        """

        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be a StructureInput")
        with self._lock:
            identity = self.frozen_input_identity
            self._last_baseline_inputs = None
            previous = self._capture_baseline_inputs
            self._capture_baseline_inputs = True
            try:
                result = self._compute_native_checked(
                    "uncorrected baseline snapshot", structure,
                    callback_enabled=True, request_forces=False,
                )
                if self._last_baseline_inputs is None:
                    raise RuntimeError(
                        "native baseline solve did not provide density inputs"
                    )
                metadata = {
                    **result.metadata, "source": BASELINE_SOURCE,
                    "baseline_observer": True, "learned_potential_injected": False,
                    "correction_energy_hartree": 0.0,
                }
                return FrozenBaselineSnapshot.from_native_inputs(
                    energy=result.energy, structure=structure,
                    inputs=self._last_baseline_inputs, identity=identity,
                    metadata=metadata,
                )
            finally:
                self._capture_baseline_inputs = previous
                self._last_baseline_inputs = None

    def frozen_baseline_torch(
        self, structure: StructureInput, *, correction_model: object,
        backend: XTBloomBackend | None = None,
        snapshot: FrozenBaselineSnapshot | None = None,
        request_forces: bool = False,
    ) -> DifferentiableSCCResult:
        """Energy-only correction on uncorrected density, with no feedback.

        A supplied snapshot performs no native work. A missing snapshot costs
        one uncorrected observer SCC solve. This route has ordinary explicit
        parameter gradients and makes no force/response derivative claim.
        """

        if correction_model is not self.model:
            raise ValueError("correction_model must be this bridge's model")
        if request_forces:
            raise ValueError("frozen baseline snapshots support energy only")
        if snapshot is not None and not isinstance(snapshot, FrozenBaselineSnapshot):
            raise TypeError("snapshot must be an owned FrozenBaselineSnapshot")
        if backend is not None:
            self._check_backend(backend, training=True)
        captured = snapshot is None
        if snapshot is None:
            snapshot = self.capture_baseline_snapshot(structure)
        energy = snapshot.total_energy(
            self.model, structure, expected_identity=self.frozen_input_identity,
        )
        return DifferentiableSCCResult(
            energy=energy, base_energy=snapshot.energy,
            metadata={
                **snapshot.metadata, "energy_route": "frozen_baseline",
                "snapshot_sha256": snapshot.sha256,
                "corrected_scc_solves": 0,
                "baseline_scc_solves": int(captured),
                "displaced_scc_solves": 0,
                "force_displaced_scc_solves": 0,
                "total_scc_solves": int(captured),
                "force_forward_mode": None,
                "parameter_gradient_mode": "explicit_fixed_uncorrected_density",
            },
            energy_derivative_mode="explicit_fixed_uncorrected_density",
        )

    def self_consistent(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
        backend: XTBloomBackend,
    ) -> BackendResult:
        """Evaluate corrected SCC energy and optional total forces.

        Native device SCC supplies corrected energies, density potentials, and
        (for ``force_mode="native"``) stationary analytic force seeds.  The
        latter stay on the CUDA stream and reuse xTBloom's integral reverse
        chain; finite differences remain an explicit fallback mode.
        """

        if correction_model is not self.model:
            raise ValueError(
                "NativeSCCBridge was initialized with a different correction model"
            )
        self._check_backend(backend)
        with self._lock:
            corrected = self._compute_native_checked(
                "corrected SCC solve",
                structure,
                callback_enabled=True,
                request_forces=self.force_mode == "native",
            )
            baseline = self._compute_native_checked(
                "baseline SCC solve",
                structure,
                callback_enabled=False,
                request_forces=False,
            )
            if self.force_mode == "finite_difference":
                force = np.zeros_like(structure.positions, dtype=np.float64)
                step = self.finite_difference_step
                for atom in range(structure.positions.shape[0]):
                    for axis in range(3):
                        displaced = structure.positions.copy()
                        displaced[atom, axis] += step
                        plus = self._compute_native_checked(
                            f"force stencil atom={atom} axis={axis} sign=+",
                            StructureInput(
                                structure.atomic_numbers,
                                displaced,
                                charge=structure.charge,
                                multiplicity=structure.multiplicity,
                            ),
                            callback_enabled=True,
                            request_forces=False,
                        )
                        displaced[atom, axis] -= 2.0 * step
                        minus = self._compute_native_checked(
                            f"force stencil atom={atom} axis={axis} sign=-",
                            StructureInput(
                                structure.atomic_numbers,
                                displaced,
                                charge=structure.charge,
                                multiplicity=structure.multiplicity,
                            ),
                            callback_enabled=True,
                            request_forces=False,
                        )
                        force[atom, axis] = -(plus.energy - minus.energy) / (2.0 * step)
                corrected.forces = force
            corrected.metadata.update(
                {
                    "base_energy": baseline.energy,
                    **self._baseline_provenance(baseline),
                    "correction_energy": corrected.energy - baseline.energy,
                    "charge": structure.charge,
                    "multiplicity": structure.multiplicity,
                    "spin_channels": structure.condition.spin_channels,
                    "force_mode": self.force_mode,
                    "strict_nn_forces": self.force_mode
                    in {"native", "finite_difference"},
                    "force_components": (
                        "device_geometry_and_overlap_adjoint"
                        if self.native_backend == "cuda-device"
                        and self.force_mode == "native"
                        else "analytic_geometry_and_overlap_projection"
                        if self.force_mode == "native"
                        else "finite_difference_total_scc"
                    ),
                    "device_force_derivatives": bool(
                        self.native_backend == "cuda-device"
                        and self.force_mode == "native"
                    ),
                    "bridge": "native-ctypes-research",
                }
            )
            return corrected

    def _self_consistent_torch_device(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
        backend: XTBloomBackend,
    ) -> DifferentiableSCCResult:
        """Run CUDA device SCC and attach its native parameter gradient.

        The CUDA evaluator accumulates the explicit derivative of the final
        NN energy with respect to the flattened checkpoint.  This method
        re-uploads current PyTorch weights before each training forward and
        exposes that vector through :class:`_NativeDeviceEnergyFunction`.
        Force objectives are evaluated by the displaced-energy wrapper below so
        every stencil energy retains its native device parameter gradient.  The
        non-training/native inference path uses the analytic device force
        evaluator directly.
        """

        if correction_model is not self.model:
            raise ValueError(
                "NativeSCCBridge was initialized with a different correction model"
            )
        if backend is None:
            raise TypeError("backend must be an XTBloomBackend instance")
        if not self.device_training:
            raise RuntimeError(
                "cuda-device training requires NativeSCCBridge(device_training=True)"
            )
        with self._lock:
            # The native graph owns an immutable checkpoint.  Rebuild/upload
            # it at every optimizer step so PyTorch updates are visible to SCC.
            self._install_device_model(training=True)
            corrected = self._compute_native_checked(
                "corrected CUDA SCC solve",
                structure,
                callback_enabled=True,
                request_forces=False,
            )
            flat_gradient = self._copy_device_parameter_gradient()
            baseline = self._compute_native_checked(
                "baseline CUDA SCC solve",
                structure,
                callback_enabled=False,
                request_forces=False,
            )
            parameters = self._device_parameter_tensors()
            parameter = next(self.model.parameters())
            gradient_tensor = torch.as_tensor(
                flat_gradient, device=parameter.device, dtype=parameter.dtype
            )
            native_value = torch.as_tensor(
                corrected.energy, device=parameter.device, dtype=parameter.dtype
            )
            energy = _NativeDeviceEnergyFunction.apply(
                native_value, gradient_tensor, *parameters
            )
            metadata = dict(corrected.metadata)
            metadata.update(
                {
                    "base_energy": baseline.energy,
                    **self._baseline_provenance(baseline),
                    "correction_energy": corrected.energy - baseline.energy,
                    "charge": structure.charge,
                    "multiplicity": structure.multiplicity,
                    "spin_channels": structure.condition.spin_channels,
                    "force_mode": "none",
                    "strict_nn_forces": False,
                    "end_to_end_scc": True,
                    "device_parameter_gradients": True,
                    "gradient_splice": "native_value_plus_device_parameter_vjp",
                    "energy_derivative_mode": "parameter_gradient_surrogate",
                    "state_derivatives_supported": False,
                    "higher_derivatives_supported": False,
                    "bridge": "native-ctypes-research",
                }
            )
            return DifferentiableSCCResult(
                energy=energy,
                forces=None,
                state=None,
                base_energy=baseline.energy,
                metadata=metadata,
            )

    def _self_consistent_torch_device_force(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
        backend: XTBloomBackend,
    ) -> DifferentiableSCCResult:
        """Build a force-training graph with an analytic device forward value.

        The native CUDA force evaluator supplies the returned force directly.
        Until a device mixed Hessian-vector kernel is available, a central
        displaced-energy graph is retained as a backward-only splice so force
        losses still produce native parameter gradients.  This costs
        ``6 * natom`` additional SCC solves and is reported separately from
        the analytic forward mode in metadata.
        """

        if correction_model is not self.model:
            raise ValueError(
                "NativeSCCBridge was initialized with a different correction model"
            )
        step = self.finite_difference_step
        try:
            central = self._self_consistent_torch_device(
                structure,
                correction_model=correction_model,
                backend=backend,
            )
        except Exception as error:
            raise _contextualize_scc_error(
                error, "central CUDA force SCC solve"
            ) from error
        # The forward force is now evaluated by the native device-side
        # stationary derivative.  We retain the displaced-energy graph below
        # only for the currently implemented mixed dF/dtheta fallback, so
        # optimizer gradients remain available while the value itself never
        # comes from coordinate finite differences.
        analytic_native = self._compute_native_checked(
            "analytic CUDA force SCC solve",
            structure,
            callback_enabled=True,
            request_forces=True,
        )
        force_values: list[torch.Tensor] = []
        for atom in range(structure.positions.shape[0]):
            axis_values: list[torch.Tensor] = []
            for axis in range(3):
                displaced = structure.positions.copy()
                displaced[atom, axis] += step
                try:
                    plus = self._self_consistent_torch_device(
                        StructureInput(
                            structure.atomic_numbers,
                            displaced,
                            charge=structure.charge,
                            multiplicity=structure.multiplicity,
                        ),
                        correction_model=correction_model,
                        backend=backend,
                    )
                except Exception as error:
                    raise _contextualize_scc_error(
                        error,
                        f"force stencil atom={atom} axis={axis} sign=+",
                    ) from error
                displaced[atom, axis] -= 2.0 * step
                try:
                    minus = self._self_consistent_torch_device(
                        StructureInput(
                            structure.atomic_numbers,
                            displaced,
                            charge=structure.charge,
                            multiplicity=structure.multiplicity,
                        ),
                        correction_model=correction_model,
                        backend=backend,
                    )
                except Exception as error:
                    raise _contextualize_scc_error(
                        error,
                        f"force stencil atom={atom} axis={axis} sign=-",
                    ) from error
                axis_values.append(-(plus.energy - minus.energy) / (2.0 * step))
            force_values.append(torch.stack(axis_values))

        fd_force_graph = torch.stack(force_values)
        parameter = next(self.model.parameters())
        native_force = torch.as_tensor(
            analytic_native.forces, device=parameter.device, dtype=parameter.dtype
        )
        # Preserve the native analytic forward value while exposing the
        # displaced-energy mixed derivative to PyTorch until the CUDA
        # Hessian-vector evaluator is added.
        force_tensor = native_force + fd_force_graph - fd_force_graph.detach()

        metadata = dict(central.metadata)
        metadata.update(
            {
                "force_mode": "analytic_device",
                "force_components": "device_geometry_and_overlap_adjoint",
                "strict_nn_forces": True,
                "device_force_parameter_gradients": True,
                "force_parameter_gradient_mode": "finite_difference_device_scc",
                "force_stencil": "central_mixed_gradient_fallback",
                "force_displaced_scc_solves": 6 * structure.atomic_numbers.size,
            }
        )
        return DifferentiableSCCResult(
            energy=central.energy,
            forces=force_tensor,
            state=central.state,
            base_energy=central.base_energy,
            metadata=metadata,
        )

    def self_consistent_torch(
        self,
        structure: StructureInput,
        *,
        correction_model: object,
        backend: XTBloomBackend,
        request_forces: bool = False,
    ) -> DifferentiableSCCResult:
        """Run SCC and retain a PyTorch-connected total-energy surrogate.

        xTBloom performs the eigensolve and density mixing natively, so those
        operations are not unrolled into a PyTorch graph.  At a converged
        variational density the parameter derivative is nevertheless the
        explicit derivative of the final NN correction.  The callback keeps
        that final correction graph and this method applies the zero-value
        splice ``E_native + (E_NN - E_NN.detach())``.  The returned scalar is
        numerically identical to the native corrected SCC energy while
        ``backward()`` reaches model parameters.

        When ``request_forces`` is true, both forward modes differentiate
        complete corrected SCC energies for the parameter gradient (``6 *
        natom`` additional solves). ``force_mode="native"`` preserves the
        native analytic forward force with that difference graph as its
        backward surrogate. ``force_mode="finite_difference"`` uses the
        difference value as well. A fixed-density callback force graph is
        insufficient for strict force supervision.

        The ``cuda-device`` backend supports differentiable energy and force
        training when the bridge was created with ``device_training=True``.
        Device force training uses complete-SCC central differences, retaining
        the native device parameter-gradient graph for every stencil energy.
        """

        if correction_model is not self.model:
            raise ValueError(
                "NativeSCCBridge was initialized with a different correction model"
            )
        self._check_backend(backend, training=True)
        self._check_active_ao_devices(self.model, self.native_backend)
        if self.native_backend == "cuda-device":
            if self.device_training:
                if request_forces:
                    return self._self_consistent_torch_device_force(
                        structure,
                        correction_model=correction_model,
                        backend=backend,
                    )
                return self._self_consistent_torch_device(
                    structure,
                    correction_model=correction_model,
                    backend=backend,
                )
            raise RuntimeError(
                "self_consistent_torch requires a differentiable Python callback "
                "graph; use native_backend='cuda-host-staged' for PyTorch SCC "
                "training, while 'cuda-device' is the native inference/serving "
                "path"
            )
        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be a StructureInput")
        use_analytic_forces = request_forces and self.force_mode == "native"
        corrected_solves = 0

        def corrected_energy(
            current_structure: StructureInput,
            *,
            request_native_forces: bool = False,
            context: str = "corrected SCC solve",
        ) -> tuple[BackendResult, torch.Tensor]:
            nonlocal corrected_solves
            corrected_solves += 1
            native = self._compute_native_checked(
                context,
                current_structure,
                callback_enabled=True,
                request_forces=request_native_forces,
            )
            correction = self._last_correction_energy_tensor
            if correction is None:
                raise RuntimeError(
                    "xTBloom completed without an energy callback; cannot build "
                    "a differentiable SCC surrogate"
                )
            native_value = torch.as_tensor(
                native.energy,
                device=correction.device,
                dtype=correction.dtype,
            )
            surrogate = native_value + correction - correction.detach()
            return native, surrogate

        with self._lock:
            previous_retain = self._retain_energy_graph
            self._retain_energy_graph = True
            try:
                corrected, energy = corrected_energy(
                    structure, request_native_forces=use_analytic_forces
                )
                if (
                    use_analytic_forces
                    and self._last_correction_force_tensor is None
                ):
                    raise RuntimeError(
                        "xTBloom completed without an analytic force callback; "
                        "cannot return a complete native forward force"
                    )
                converged_state = self._last_density_state_tensor
                baseline = self._compute_native_checked(
                    "baseline SCC solve",
                    structure,
                    callback_enabled=False,
                    request_forces=False,
                )

                force_tensor: torch.Tensor | None = None
                if request_forces:
                    step = self.finite_difference_step
                    force_values: list[torch.Tensor] = []
                    for atom in range(structure.positions.shape[0]):
                        axis_values: list[torch.Tensor] = []
                        for axis in range(3):
                            displaced = structure.positions.copy()
                            displaced[atom, axis] += step
                            plus_structure = StructureInput(
                                structure.atomic_numbers,
                                displaced,
                                charge=structure.charge,
                                multiplicity=structure.multiplicity,
                            )
                            _, plus_energy = corrected_energy(
                                plus_structure,
                                context=(
                                    f"force stencil atom={atom} axis={axis} sign=+"
                                ),
                            )
                            displaced[atom, axis] -= 2.0 * step
                            minus_structure = StructureInput(
                                structure.atomic_numbers,
                                displaced,
                                charge=structure.charge,
                                multiplicity=structure.multiplicity,
                            )
                            _, minus_energy = corrected_energy(
                                minus_structure,
                                context=(
                                    f"force stencil atom={atom} axis={axis} sign=-"
                                ),
                            )
                            axis_values.append(
                                -(plus_energy - minus_energy) / (2.0 * step)
                            )
                        force_values.append(torch.stack(axis_values))
                    force_tensor = torch.stack(force_values)
                    if use_analytic_forces:
                        native_force = torch.as_tensor(
                            corrected.forces,
                            device=force_tensor.device,
                            dtype=force_tensor.dtype,
                        )
                        force_tensor = native_force + (
                            force_tensor - force_tensor.detach()
                        )

                metadata = dict(corrected.metadata)
                metadata.update(
                    {
                        "base_energy": baseline.energy,
                        **self._baseline_provenance(baseline),
                        "correction_energy": corrected.energy - baseline.energy,
                        "charge": structure.charge,
                        "multiplicity": structure.multiplicity,
                        "spin_channels": structure.condition.spin_channels,
                        "force_mode": (
                            "analytic_geometry_and_overlap_projection"
                            if use_analytic_forces
                            else "finite_difference_total_scc"
                            if request_forces
                            else "none"
                        ),
                        "force_components": (
                            "analytic_geometry_and_overlap_projection"
                            if use_analytic_forces
                            else "finite_difference_total_scc"
                            if request_forces
                            else None
                        ),
                        "strict_nn_forces": bool(request_forces),
                        "force_forward_mode": (
                            "native" if use_analytic_forces else "finite_difference"
                            if request_forces else "none"
                        ),
                        "force_parameter_gradient_mode": (
                            "finite_difference_total_scc" if request_forces else "none"
                        ),
                        "force_finite_difference_step": (
                            self.finite_difference_step if request_forces else None
                        ),
                        "corrected_scc_solves": corrected_solves,
                        "baseline_scc_solves": 1,
                        "force_displaced_scc_solves": corrected_solves - 1,
                        "total_scc_solves": corrected_solves + 1,
                        "end_to_end_scc": True,
                        "gradient_splice": "native_value_plus_final_nn_graph",
                        "energy_derivative_mode": "parameter_gradient_surrogate",
                        "state_derivatives_supported": False,
                        "higher_derivatives_supported": False,
                        "bridge": "native-ctypes-research",
                    }
                )
                return DifferentiableSCCResult(
                    energy=energy,
                    forces=force_tensor,
                    state=converged_state,
                    base_energy=baseline.energy,
                    metadata=metadata,
                )
            finally:
                self._retain_energy_graph = previous_retain

    def self_consistent_torch_batch(
        self,
        structures: Sequence[StructureInput],
        *,
        correction_model: object,
        backend: XTBloomBackend,
        request_forces: bool = False,
    ) -> DifferentiableSCCBatchResult:
        """Evaluate a ragged SCC batch and combine its autograd graphs.

        This is a correctness-first batch API: each member retains its own
        converged SCC graph, then energies are stacked for one loss/backward
        call.  It deliberately does not pad and submit artificial atoms to
        xTBloom.  A future CUDA DeepXTB callback can replace the serial
        dispatch without changing the returned ragged contract.
        """

        if not structures:
            raise ValueError("structures must contain at least one member")
        if any(not isinstance(item, StructureInput) for item in structures):
            raise TypeError("all batch members must be StructureInput instances")
        if correction_model is not self.model:
            raise ValueError(
                "NativeSCCBridge was initialized with a different correction model"
            )
        if backend is None:
            raise TypeError("backend must be an XTBloomBackend instance")

        results: list[DifferentiableSCCResult] = []
        for index, structure in enumerate(structures):
            try:
                result = self.self_consistent_torch(
                    structure,
                    correction_model=correction_model,
                    backend=backend,
                    request_forces=request_forces,
                )
                _require_strict_scc_metadata(
                    result.metadata,
                    member=f"member {index}",
                    consumer="strict native SCC batch",
                )
            except Exception as error:
                context = (
                    f"batch member {index} "
                    f"(charge={structure.charge}, "
                    f"multiplicity={structure.multiplicity})"
                )
                raise _contextualize_scc_error(error, context) from error
            results.append(result)
        energies = torch.stack([item.energy for item in results])
        base_energies = torch.as_tensor(
            [item.base_energy for item in results],
            device=energies.device,
            dtype=energies.dtype,
        )
        if not request_forces:
            return DifferentiableSCCBatchResult(
                energies=energies,
                base_energies=base_energies,
                states=tuple(
                    item.state for item in results if item.state is not None
                )
                if all(item.state is not None for item in results)
                else None,
                metadata=[dict(item.metadata) for item in results],
            )

        max_atoms = max(item.atomic_numbers.size for item in structures)
        padded_forces: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for structure, result in zip(structures, results, strict=True):
            if result.forces is None:
                raise RuntimeError("bridge did not return requested SCC forces")
            atom_count = structure.atomic_numbers.size
            if atom_count < max_atoms:
                padding = result.forces.new_zeros((max_atoms - atom_count, 3))
                padded_forces.append(torch.cat((result.forces, padding), dim=0))
            else:
                padded_forces.append(result.forces)
            masks.append(
                torch.cat(
                    (
                        torch.ones(
                            atom_count, dtype=torch.bool, device=energies.device
                        ),
                        torch.zeros(
                            max_atoms - atom_count,
                            dtype=torch.bool,
                            device=energies.device,
                        ),
                    )
                )
            )
        return DifferentiableSCCBatchResult(
            energies=energies,
            forces=torch.stack(padded_forces),
            atom_mask=torch.stack(masks),
            states=tuple(
                item.state for item in results if item.state is not None
            )
            if all(item.state is not None for item in results)
            else None,
            base_energies=base_energies,
            metadata=[dict(item.metadata) for item in results],
        )

    @staticmethod
    def _baseline_provenance(baseline: BackendResult) -> dict[str, Any]:
        """Keep the reference route and convergence beside paired energies."""

        return {
            f"baseline_{name}": baseline.metadata.get(name)
            for name in (
                "scc_backend", "context_backend", "native_precision",
                "scc_iterations", "scc_converged", "scc_status", "scc_validation",
            )
        }

    def close(self) -> None:
        """Destroy the native contexts; safe to call repeatedly."""

        with self._lock:
            context, self._context = self._context, None
            if context:
                self._library.xtbloom_context_destroy(context)
            baseline_context = getattr(self, "_baseline_context", None)
            self._baseline_context = None
            if baseline_context:
                self._library.xtbloom_context_destroy(baseline_context)

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown path
        try:
            self.close()
        except Exception:
            pass
