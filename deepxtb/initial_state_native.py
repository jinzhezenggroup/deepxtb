"""Compiled C++17 CPU inference kernel for LocalEquivariantInitialStateModel.

This module builds (explicitly or on demand) and loads the fused C++17 shared
library in ``deepxtb/csrc/local_equivariant_infer.cpp`` via ``ctypes``.  It
never silently falls back to NumPy when native kernel execution is requested.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .backend import StructureInput
from .initial_state import GFN2SCCState
from .prediction import file_hash

if TYPE_CHECKING:
    from .initial_state_model import (
        LocalEquivariantInitialStateModel,
        LocalEquivariantV2InitialStateModel,
    )

DEEPXTB_INITIAL_STATE_KERNEL_ENV = "DEEPXTB_INITIAL_STATE_KERNEL_LIBRARY"
DEEPXTB_KERNEL_CACHE_ENV = "DEEPXTB_KERNEL_CACHE_DIR"
INITIAL_STATE_KERNEL_ABI_VERSION = 2

_STATUS_OK = 0
_STATUS_INVALID_ARG = -1
_STATUS_UNSUPPORTED_ELEMENT = -2
_STATUS_NON_FINITE = -3
_STATUS_ALLOC_ERROR = -4

_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
_DOUBLE_PTR_PTR = ctypes.POINTER(_DOUBLE_PTR)
_INT32_PTR = ctypes.POINTER(ctypes.c_int32)
_VOID_PTR = ctypes.c_void_p

_SHELL_LOOKUP = np.zeros(9, dtype=np.int32)
_SHELL_LOOKUP[1] = 1
_SHELL_LOOKUP[6] = 2
_SHELL_LOOKUP[7] = 2
_SHELL_LOOKUP[8] = 2

_LOADED_LIBRARIES: dict[tuple[str, int, int], ctypes.CDLL] = {}


def kernel_source_path() -> Path:
    """Return the path to the C++17 fused inference kernel source file."""

    path = Path(__file__).resolve().parent / "csrc" / "local_equivariant_infer.cpp"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing initial-state C++ kernel source: {path}"
        )
    return path


def kernel_source_sha256() -> str:
    """Return the SHA-256 hex digest of the C++17 kernel source."""

    return file_hash(kernel_source_path())


def _resolve_cxx(cxx: str | None) -> str:
    candidates = (
        [cxx]
        if cxx is not None
        else [
            os.environ.get("CXX"),
            "g++",
            "c++",
            "clang++",
        ]
    )
    for candidate in candidates:
        if not candidate:
            continue
        found = shutil.which(candidate)
        if found is not None:
            return found
    raise RuntimeError(
        "no C++17 compiler (g++/c++/clang++) found to build initial-state kernel"
    )


def _compiler_signature(cxx_path: str) -> str:
    proc = subprocess.run(
        [cxx_path, "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    first_line = (proc.stdout or proc.stderr or cxx_path).splitlines()[0]
    return hashlib.sha256(
        f"{cxx_path}\n{first_line}".encode("utf-8")
    ).hexdigest()[:12]


def _default_cache_dir() -> Path:
    override = os.environ.get(DEEPXTB_KERNEL_CACHE_ENV)
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "deepxtb" / "kernels"
    home = Path.home()
    if home.is_dir():
        return home / ".cache" / "deepxtb" / "kernels"
    return Path(tempfile.gettempdir()) / f"deepxtb-kernels-{os.getuid()}"


def _cached_library_path(*, cxx_path: str, march_native: bool) -> Path:
    src_hash = kernel_source_sha256()[:16]
    cxx_sig = _compiler_signature(cxx_path)
    arch = platform.machine() or "unknown"
    isa_tag = "native" if march_native else "portable"
    name = (
        f"libdeepxtb_local_eq_v{INITIAL_STATE_KERNEL_ABI_VERSION}_"
        f"{src_hash}_{cxx_sig}_{arch}_{isa_tag}.so"
    )
    return _default_cache_dir() / name


def build_initial_state_kernel(
    output_path: str | Path | None = None,
    *,
    cxx: str | None = None,
    march_native: bool = True,
) -> Path:
    """Compile the C++17 fused inference shared library atomically.

    When ``output_path`` is omitted, writes into a content-addressed cache
    directory keyed by the C++ source SHA-256, compiler version, and ISA mode.
    """

    source = kernel_source_path()
    cxx_path = _resolve_cxx(cxx)
    target = (
        Path(output_path).resolve()
        if output_path is not None
        else _cached_library_path(cxx_path=cxx_path, march_native=march_native)
    )
    if output_path is None and target.is_file():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp.so"
    cmd = [
        cxx_path,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-fno-math-errno",
    ]
    if march_native:
        cmd.append("-march=native")
    cmd.extend([str(source), "-o", str(tmp_path)])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"failed to compile initial-state C++ kernel ({proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.deepxtb_local_eq_abi_version.argtypes = []
    lib.deepxtb_local_eq_abi_version.restype = ctypes.c_int32

    lib.deepxtb_local_eq_has_avx2.argtypes = []
    lib.deepxtb_local_eq_has_avx2.restype = ctypes.c_int32

    lib.deepxtb_local_eq_v1_create.argtypes = [
        ctypes.c_int32,  # hidden_dim
        ctypes.c_int32,  # radial_centers
        ctypes.c_int32,  # num_layers
        ctypes.c_double,  # cutoff
        ctypes.c_double,  # radial_width
        _DOUBLE_PTR,  # centers
        _DOUBLE_PTR,  # embedding_weight
        _DOUBLE_PTR_PTR,  # layer_edge_w0
        _DOUBLE_PTR_PTR,  # layer_edge_b0
        _DOUBLE_PTR_PTR,  # layer_edge_w2
        _DOUBLE_PTR_PTR,  # layer_edge_b2
        _DOUBLE_PTR_PTR,  # layer_mix_u
        _DOUBLE_PTR_PTR,  # layer_mix_w
        _DOUBLE_PTR_PTR,  # layer_mix_a
        _DOUBLE_PTR_PTR,  # layer_mix_b
        _DOUBLE_PTR_PTR,  # layer_upd_w0
        _DOUBLE_PTR_PTR,  # layer_upd_b0
        _DOUBLE_PTR_PTR,  # layer_upd_w2
        _DOUBLE_PTR_PTR,  # layer_upd_b2
        _DOUBLE_PTR,  # atom_w0
        _DOUBLE_PTR,  # atom_b0
        _DOUBLE_PTR,  # atom_w2
        _DOUBLE_PTR,  # atom_b2
        _DOUBLE_PTR,  # dipole_w
        _DOUBLE_PTR,  # quad_w
        ctypes.c_int32,  # use_fp32
        ctypes.POINTER(_VOID_PTR),  # out_plan
    ]
    lib.deepxtb_local_eq_v1_create.restype = ctypes.c_int32

    lib.deepxtb_local_eq_v1_destroy.argtypes = [_VOID_PTR]
    lib.deepxtb_local_eq_v1_destroy.restype = None

    lib.deepxtb_local_eq_v1_predict.argtypes = [
        _VOID_PTR,  # plan
        ctypes.c_int32,  # natom
        _INT32_PTR,  # atomic_numbers
        _DOUBLE_PTR,  # positions_bohr
        _DOUBLE_PTR,  # out_values
        ctypes.c_int32,  # out_len
    ]
    lib.deepxtb_local_eq_v1_predict.restype = ctypes.c_int32

    lib.deepxtb_local_eq_v2_create.argtypes = [
        ctypes.c_int32,  # hidden_dim
        ctypes.c_int32,  # radial_centers
        ctypes.c_int32,  # num_layers
        ctypes.c_int32,  # lr_channels
        ctypes.c_int32,  # num_lr_layers
        ctypes.c_double,  # cutoff
        ctypes.c_double,  # radial_width
        _DOUBLE_PTR,  # centers
        _DOUBLE_PTR,  # embedding_weight
        _DOUBLE_PTR_PTR,  # layer_edge_w0
        _DOUBLE_PTR_PTR,  # layer_edge_b0
        _DOUBLE_PTR_PTR,  # layer_edge_w2
        _DOUBLE_PTR_PTR,  # layer_edge_b2
        _DOUBLE_PTR_PTR,  # layer_mix_u
        _DOUBLE_PTR_PTR,  # layer_mix_w
        _DOUBLE_PTR_PTR,  # layer_mix_a
        _DOUBLE_PTR_PTR,  # layer_mix_b
        _DOUBLE_PTR_PTR,  # layer_upd_w0
        _DOUBLE_PTR_PTR,  # layer_upd_b0
        _DOUBLE_PTR_PTR,  # layer_upd_w2
        _DOUBLE_PTR_PTR,  # layer_upd_b2
        _DOUBLE_PTR_PTR,  # lr_charge_w
        _DOUBLE_PTR_PTR,  # lr_charge_b
        _DOUBLE_PTR_PTR,  # lr_sigma
        _DOUBLE_PTR_PTR,  # lr_kappa
        _DOUBLE_PTR_PTR,  # lr_s_w0
        _DOUBLE_PTR_PTR,  # lr_s_b0
        _DOUBLE_PTR_PTR,  # lr_s_w2
        _DOUBLE_PTR_PTR,  # lr_s_b2
        _DOUBLE_PTR_PTR,  # lr_v_proj
        _DOUBLE_PTR_PTR,  # lr_v_gate_w
        _DOUBLE_PTR_PTR,  # lr_v_gate_b
        _DOUBLE_PTR_PTR,  # lr_t_proj
        _DOUBLE_PTR_PTR,  # lr_t_gate_w
        _DOUBLE_PTR_PTR,  # lr_t_gate_b
        _DOUBLE_PTR,  # atom_w0
        _DOUBLE_PTR,  # atom_b0
        _DOUBLE_PTR,  # atom_w2
        _DOUBLE_PTR,  # atom_b2
        _DOUBLE_PTR,  # dipole_w
        _DOUBLE_PTR,  # quad_w
        ctypes.c_int32,  # use_fp32
        ctypes.POINTER(_VOID_PTR),  # out_plan
    ]
    lib.deepxtb_local_eq_v2_create.restype = ctypes.c_int32

    lib.deepxtb_local_eq_v2_destroy.argtypes = [_VOID_PTR]
    lib.deepxtb_local_eq_v2_destroy.restype = None

    lib.deepxtb_local_eq_v2_predict.argtypes = [
        _VOID_PTR,
        ctypes.c_int32,
        _INT32_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
        ctypes.c_int32,
    ]
    lib.deepxtb_local_eq_v2_predict.restype = ctypes.c_int32
    return lib


def load_initial_state_kernel(
    library_path: str | Path | None = None,
    *,
    auto_build: bool = False,
    cxx: str | None = None,
    march_native: bool = True,
) -> tuple[ctypes.CDLL, Path]:
    """Load the compiled C++17 fused inference kernel and check its ABI."""

    resolved: Path | None = None
    if library_path is not None:
        resolved = Path(library_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"configured initial-state kernel library not found: {resolved}"
            )
    else:
        env_path = os.environ.get(DEEPXTB_INITIAL_STATE_KERNEL_ENV)
        if env_path:
            resolved = Path(env_path).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"{DEEPXTB_INITIAL_STATE_KERNEL_ENV} does not exist: {resolved}"
                )
        else:
            try:
                cxx_path = _resolve_cxx(cxx)
                cached = _cached_library_path(
                    cxx_path=cxx_path, march_native=march_native
                )
            except RuntimeError:
                cached = None
            if cached is not None and cached.is_file():
                resolved = cached
            elif auto_build:
                resolved = build_initial_state_kernel(
                    cxx=cxx, march_native=march_native
                )
            else:
                raise RuntimeError(
                    "compiled initial-state C++ kernel library is unavailable; "
                    "pass auto_build=True, call build_initial_state_kernel(), "
                    f"or set {DEEPXTB_INITIAL_STATE_KERNEL_ENV}"
                )

    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    lib = _LOADED_LIBRARIES.get(cache_key)
    if lib is None:
        lib = _configure_library(ctypes.CDLL(str(resolved)))
        abi = int(lib.deepxtb_local_eq_abi_version())
        if abi != INITIAL_STATE_KERNEL_ABI_VERSION:
            raise RuntimeError(
                f"initial-state C++ kernel ABI mismatch: got {abi}, "
                f"expected {INITIAL_STATE_KERNEL_ABI_VERSION}"
            )
        _LOADED_LIBRARIES[cache_key] = lib
    return lib, resolved


def _as_f64_contiguous(tensor: torch.Tensor) -> np.ndarray:
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("model parameter contains non-finite values")
    return arr


def _ptr_array(arrays: list[np.ndarray]) -> ctypes.Array:
    arr_type = _DOUBLE_PTR * len(arrays)
    return arr_type(*(a.ctypes.data_as(_DOUBLE_PTR) for a in arrays))


class CompiledLocalEquivariantPredictor:
    """Frozen C++17 CPU inference handle for ``LocalEquivariantInitialStateModel``.

    Captures an immutable packed snapshot of the model weights at construction
    time so steady-state ``predict()`` performs zero weight re-packing and zero
    heap allocations in C++. Call ``close()`` or use as a context manager to
    release native memory deterministically.
    """

    def __init__(
        self,
        model: (
            LocalEquivariantInitialStateModel
            | LocalEquivariantV2InitialStateModel
        ),
        *,
        precision: str = "fp64",
        library_path: str | Path | None = None,
        auto_build: bool = True,
        cxx: str | None = None,
        march_native: bool = True,
    ) -> None:
        from .initial_state_model import (
            LocalEquivariantInitialStateModel,
            LocalEquivariantV2InitialStateModel,
        )

        is_v2 = isinstance(model, LocalEquivariantV2InitialStateModel)
        if not isinstance(
            model,
            (
                LocalEquivariantInitialStateModel,
                LocalEquivariantV2InitialStateModel,
            ),
        ):
            raise TypeError(
                "CompiledLocalEquivariantPredictor requires a "
                "LocalEquivariantInitialStateModel or "
                "LocalEquivariantV2InitialStateModel"
            )
        parameter = next(model.parameters())
        if (
            model.training
            or parameter.device.type != "cpu"
            or parameter.dtype != torch.float64
        ):
            raise ValueError(
                "compiled native prediction requires an eval-mode CPU FP64 model"
            )
        if precision not in {"fp64", "fp32"}:
            raise ValueError("precision must be 'fp64' or 'fp32'")

        lib, resolved_path = load_initial_state_kernel(
            library_path=library_path,
            auto_build=auto_build,
            cxx=cxx,
            march_native=march_native,
        )

        # Extract contiguous float64 copies and digest for provenance.
        digest = hashlib.sha256()
        centers = _as_f64_contiguous(model.centers)
        embedding = _as_f64_contiguous(model.embedding.weight)
        digest.update(centers.astype("<f8", copy=False).tobytes())
        digest.update(embedding.astype("<f8", copy=False).tobytes())

        edge_w0_list: list[np.ndarray] = []
        edge_b0_list: list[np.ndarray] = []
        edge_w2_list: list[np.ndarray] = []
        edge_b2_list: list[np.ndarray] = []
        mix_u_list: list[np.ndarray] = []
        mix_w_list: list[np.ndarray] = []
        mix_a_list: list[np.ndarray] = []
        mix_b_list: list[np.ndarray] = []
        upd_w0_list: list[np.ndarray] = []
        upd_b0_list: list[np.ndarray] = []
        upd_w2_list: list[np.ndarray] = []
        upd_b2_list: list[np.ndarray] = []

        for layer in model.layers:
            tensors = (
                (edge_w0_list, layer.edge_mlp[0].weight),
                (edge_b0_list, layer.edge_mlp[0].bias),
                (edge_w2_list, layer.edge_mlp[2].weight),
                (edge_b2_list, layer.edge_mlp[2].bias),
                (mix_u_list, layer.mix_u.weight),
                (mix_w_list, layer.mix_w.weight),
                (mix_a_list, layer.mix_A.weight),
                (mix_b_list, layer.mix_B.weight),
                (upd_w0_list, layer.update_mlp[0].weight),
                (upd_b0_list, layer.update_mlp[0].bias),
                (upd_w2_list, layer.update_mlp[2].weight),
                (upd_b2_list, layer.update_mlp[2].bias),
            )
            for target_list, tensor in tensors:
                arr = _as_f64_contiguous(tensor)
                target_list.append(arr)
                digest.update(arr.astype("<f8", copy=False).tobytes())

        atom_w0 = _as_f64_contiguous(model.atom_head[0].weight)
        atom_b0 = _as_f64_contiguous(model.atom_head[0].bias)
        atom_w2 = _as_f64_contiguous(model.atom_head[2].weight)
        atom_b2 = _as_f64_contiguous(model.atom_head[2].bias)
        dipole_w = _as_f64_contiguous(model.dipole_head.weight)
        quad_w = _as_f64_contiguous(model.quadrupole_head.weight)
        for arr in (atom_w0, atom_b0, atom_w2, atom_b2, dipole_w, quad_w):
            digest.update(arr.astype("<f8", copy=False).tobytes())

        plan_ptr = _VOID_PTR()
        if not is_v2:
            status = int(
                lib.deepxtb_local_eq_v1_create(
                    int(model.hidden_dim),
                    int(model.radial_centers),
                    int(model.num_layers),
                    float(model.cutoff),
                    float(model.radial_width),
                    centers.ctypes.data_as(_DOUBLE_PTR),
                    embedding.ctypes.data_as(_DOUBLE_PTR),
                    _ptr_array(edge_w0_list),
                    _ptr_array(edge_b0_list),
                    _ptr_array(edge_w2_list),
                    _ptr_array(edge_b2_list),
                    _ptr_array(mix_u_list),
                    _ptr_array(mix_w_list),
                    _ptr_array(mix_a_list),
                    _ptr_array(mix_b_list),
                    _ptr_array(upd_w0_list),
                    _ptr_array(upd_b0_list),
                    _ptr_array(upd_w2_list),
                    _ptr_array(upd_b2_list),
                    atom_w0.ctypes.data_as(_DOUBLE_PTR),
                    atom_b0.ctypes.data_as(_DOUBLE_PTR),
                    atom_w2.ctypes.data_as(_DOUBLE_PTR),
                    atom_b2.ctypes.data_as(_DOUBLE_PTR),
                    dipole_w.ctypes.data_as(_DOUBLE_PTR),
                    quad_w.ctypes.data_as(_DOUBLE_PTR),
                    1 if precision == "fp32" else 0,
                    ctypes.byref(plan_ptr),
                )
            )
        else:
            lr_charge_w_list: list[np.ndarray] = []
            lr_charge_b_list: list[np.ndarray] = []
            lr_sigma_list: list[np.ndarray] = []
            lr_kappa_list: list[np.ndarray] = []
            lr_s_w0_list: list[np.ndarray] = []
            lr_s_b0_list: list[np.ndarray] = []
            lr_s_w2_list: list[np.ndarray] = []
            lr_s_b2_list: list[np.ndarray] = []
            lr_v_proj_list: list[np.ndarray] = []
            lr_v_gate_w_list: list[np.ndarray] = []
            lr_v_gate_b_list: list[np.ndarray] = []
            lr_t_proj_list: list[np.ndarray] = []
            lr_t_gate_w_list: list[np.ndarray] = []
            lr_t_gate_b_list: list[np.ndarray] = []

            for lr in model.lr_layers:
                sigma_t, kappa_t = lr._effective_radii_and_kappas()
                lr_tensors = (
                    (lr_charge_w_list, lr.charge_head.weight),
                    (lr_charge_b_list, lr.charge_head.bias),
                    (lr_sigma_list, sigma_t),
                    (lr_kappa_list, kappa_t),
                    (lr_s_w0_list, lr.s_mlp[0].weight),
                    (lr_s_b0_list, lr.s_mlp[0].bias),
                    (lr_s_w2_list, lr.s_mlp[2].weight),
                    (lr_s_b2_list, lr.s_mlp[2].bias),
                    (lr_v_proj_list, lr.v_proj.weight),
                    (lr_v_gate_w_list, lr.v_gate.weight),
                    (lr_v_gate_b_list, lr.v_gate.bias),
                    (lr_t_proj_list, lr.t_proj.weight),
                    (lr_t_gate_w_list, lr.t_gate.weight),
                    (lr_t_gate_b_list, lr.t_gate.bias),
                )
                for target_list, tensor in lr_tensors:
                    arr = _as_f64_contiguous(tensor)
                    target_list.append(arr)
                    digest.update(arr.astype("<f8", copy=False).tobytes())

            status = int(
                lib.deepxtb_local_eq_v2_create(
                    int(model.hidden_dim),
                    int(model.radial_centers),
                    int(model.num_layers),
                    int(model.lr_channels),
                    int(len(model.lr_layers)),
                    float(model.cutoff),
                    float(model.radial_width),
                    centers.ctypes.data_as(_DOUBLE_PTR),
                    embedding.ctypes.data_as(_DOUBLE_PTR),
                    _ptr_array(edge_w0_list),
                    _ptr_array(edge_b0_list),
                    _ptr_array(edge_w2_list),
                    _ptr_array(edge_b2_list),
                    _ptr_array(mix_u_list),
                    _ptr_array(mix_w_list),
                    _ptr_array(mix_a_list),
                    _ptr_array(mix_b_list),
                    _ptr_array(upd_w0_list),
                    _ptr_array(upd_b0_list),
                    _ptr_array(upd_w2_list),
                    _ptr_array(upd_b2_list),
                    _ptr_array(lr_charge_w_list),
                    _ptr_array(lr_charge_b_list),
                    _ptr_array(lr_sigma_list),
                    _ptr_array(lr_kappa_list),
                    _ptr_array(lr_s_w0_list),
                    _ptr_array(lr_s_b0_list),
                    _ptr_array(lr_s_w2_list),
                    _ptr_array(lr_s_b2_list),
                    _ptr_array(lr_v_proj_list),
                    _ptr_array(lr_v_gate_w_list),
                    _ptr_array(lr_v_gate_b_list),
                    _ptr_array(lr_t_proj_list),
                    _ptr_array(lr_t_gate_w_list),
                    _ptr_array(lr_t_gate_b_list),
                    atom_w0.ctypes.data_as(_DOUBLE_PTR),
                    atom_b0.ctypes.data_as(_DOUBLE_PTR),
                    atom_w2.ctypes.data_as(_DOUBLE_PTR),
                    atom_b2.ctypes.data_as(_DOUBLE_PTR),
                    dipole_w.ctypes.data_as(_DOUBLE_PTR),
                    quad_w.ctypes.data_as(_DOUBLE_PTR),
                    1 if precision == "fp32" else 0,
                    ctypes.byref(plan_ptr),
                )
            )
        if status != _STATUS_OK or not plan_ptr.value:
            raise RuntimeError(
                f"failed to initialize C++ initial-state plan (status={status})"
            )

        self._lib = lib
        self._plan = plan_ptr
        self._is_v2 = is_v2
        self.precision = precision
        self.architecture = model.architecture
        self.weights_sha256 = digest.hexdigest()
        self.library_path = resolved_path
        self.library_sha256 = file_hash(resolved_path)
        self.has_avx2 = bool(lib.deepxtb_local_eq_has_avx2())

    @property
    def closed(self) -> bool:
        return self._plan is None

    def close(self) -> None:
        plan = getattr(self, "_plan", None)
        if plan is not None:
            self._plan = None
            if getattr(self, "_is_v2", False):
                self._lib.deepxtb_local_eq_v2_destroy(plan)
            else:
                self._lib.deepxtb_local_eq_v1_destroy(plan)

    def __enter__(self) -> CompiledLocalEquivariantPredictor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def predict(self, structure: StructureInput) -> GFN2SCCState:
        """Predict one geometry-bound reduced GFN2 SCC state via the C++ kernel."""

        if self._plan is None:
            raise RuntimeError("CompiledLocalEquivariantPredictor is closed")
        if not isinstance(structure, StructureInput):
            raise TypeError("structure must be StructureInput")
        if structure.charge != 0 or structure.multiplicity != 1:
            raise ValueError("initial-state predictor requires a neutral singlet")

        numbers = np.ascontiguousarray(structure.atomic_numbers, dtype=np.int32)
        if numbers.ndim != 1 or numbers.size < 1:
            raise ValueError("structure must contain at least one atom")
        if (numbers < 0).any() or (numbers >= _SHELL_LOOKUP.size).any():
            raise ValueError("initial-state predictor supports only H/C/N/O")
        shells_per_atom = _SHELL_LOOKUP[numbers]
        if (shells_per_atom == 0).any():
            raise ValueError("initial-state predictor supports only H/C/N/O")
        natom = int(numbers.size)
        shell_count = int(shells_per_atom.sum())

        positions = np.ascontiguousarray(structure.positions, dtype=np.float64)
        out = np.empty(shell_count + 9 * natom, dtype=np.float64)
        predict_fn = (
            self._lib.deepxtb_local_eq_v2_predict
            if self._is_v2
            else self._lib.deepxtb_local_eq_v1_predict
        )
        status = int(
            predict_fn(
                self._plan,
                natom,
                numbers.ctypes.data_as(_INT32_PTR),
                positions.ctypes.data_as(_DOUBLE_PTR),
                out.ctypes.data_as(_DOUBLE_PTR),
                int(out.size),
            )
        )
        if status != _STATUS_OK:
            if status == _STATUS_UNSUPPORTED_ELEMENT:
                raise ValueError("initial-state predictor supports only H/C/N/O")
            if status == _STATUS_NON_FINITE:
                raise ValueError("initial-state prediction is non-finite")
            raise RuntimeError(
                f"C++ initial-state prediction failed (status={status})"
            )
        return GFN2SCCState(structure, out)
