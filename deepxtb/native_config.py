"""Explicit discovery and diagnostics for xTBloom native libraries.

The native bridge is a research adapter and must never guess a developer
checkout. This module keeps the supported environment contract in one place
for the bridge and command-line smoke tools.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

from .native_abi import _CPU_ABI_SPECS, NATIVE_ABI_VERSION

NativeLibraryKind = Literal["cpu", "cuda"]

_ENVIRONMENT_NAMES: dict[NativeLibraryKind, str] = {
    "cpu": "DEEPXTB_XTBLOOM_LIBRARY",
    "cuda": "DEEPXTB_XTBLOOM_CUDA_LIBRARY",
}
_LEGACY_CPU_ENVIRONMENT = "XTBLOOM_LIBRARY"

# Reject only builds with retained, reproducible process-crash evidence. This
# identifies one binary, not every MKL provider or every build of its source.
# An unknown hash still requires independent native runtime acceptance.
_KNOWN_UNSAFE_BUILDS: dict[str, str] = {
    "9628d0bd097f62e9696f51f5a549ec7f33ae9191a59dd390aa0116363bb1b2cf": (
        "CPU/MKL isolated-runtime SIGSEGV reproduced after process environment "
        "growth; see #114 "
        "(https://github.com/jinzhezenggroup/deepxtb/issues/114). "
        "Use the supported OpenBLAS CPU reference described in "
        "docs/native-cpu-reference.md."
    ),
}

# These are the symbols configured by the CPU callback bridge. The CUDA device
# symbols are intentionally separate: a CPU build must not be rejected merely
# because it does not export unrelated CUDA upload/gradient entry points.
CORE_NATIVE_SYMBOLS: tuple[str, ...] = (
    "xtbloom_get_last_error",
    "xtbloom_status_string",
    "xtbloom_context_options_init",
    "xtbloom_context_create",
    "xtbloom_context_destroy",
    "xtbloom_batch_init",
    "xtbloom_compute_options_init",
    "xtbloom_batch_result_init",
    "xtbloom_compute",
    "xtbloom_context_set_external_energy_callback",
)
CUDA_DEVICE_SYMBOLS: tuple[str, ...] = (
    "xtbloom_context_set_external_energy_device_model",
    "xtbloom_context_copy_external_energy_device_gradients",
)


class NativeLibraryError(FileNotFoundError):
    """Raised when an explicitly requested native library cannot be selected."""


@dataclass(frozen=True)
class NativeLibrarySelection:
    """Resolved native library path and the configuration source it used."""

    path: Path
    kind: NativeLibraryKind
    source: str


@dataclass(frozen=True)
class NativeABICheck:
    """Result of one non-SCC native ABI initialization probe."""

    name: str
    init_symbol: str
    expected_size: int
    expected_api_version: int
    actual_size: int | None
    actual_api_version: int | None
    status: int | None
    error: str | None = None

    @property
    def valid(self) -> bool:
        """Whether the native initializer returned the expected ABI fields."""

        return (
            self.error is None
            and self.status == 0
            and self.actual_size == self.expected_size
            and self.actual_api_version == self.expected_api_version
        )

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serializable ABI diagnostics."""

        return {
            "actual_api_version": self.actual_api_version,
            "actual_size": self.actual_size,
            "error": self.error,
            "expected_api_version": self.expected_api_version,
            "expected_size": self.expected_size,
            "init_symbol": self.init_symbol,
            "name": self.name,
            "status": self.status,
            "valid": self.valid,
        }

    def describe(self) -> str:
        """Return an actionable mismatch description."""

        if self.error:
            return f"{self.name}: {self.error}"
        return (
            f"{self.name}: expected size={self.expected_size}, "
            f"api_version={self.expected_api_version}; got "
            f"size={self.actual_size}, api_version={self.actual_api_version}, "
            f"status={self.status}"
        )


@dataclass(frozen=True)
class NativeLibraryReport:
    """Non-executing dependency preflight result for a native library."""

    path: Path | None
    kind: NativeLibraryKind
    header_path: Path | None
    library_sha256: str | None
    header_sha256: str | None
    required_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    optional_cuda_symbols: tuple[str, ...]
    missing_optional_cuda_symbols: tuple[str, ...]
    abi_checks: tuple["NativeABICheck", ...] = ()
    abi_mismatches: tuple[str, ...] = ()
    load_error: str | None = None
    compatibility_error: str | None = None

    @property
    def usable(self) -> bool:
        """Whether the requested bridge symbols can be loaded."""

        return (
            self.load_error is None
            and self.compatibility_error is None
            and not self.missing_symbols
            and not self.abi_mismatches
        )

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serializable diagnostics."""

        return {
            "abi_checks": [check.as_dict() for check in self.abi_checks],
            "abi_mismatches": list(self.abi_mismatches),
            "backend": self.kind,
            "compatibility_error": self.compatibility_error,
            "header_path": None if self.header_path is None else str(self.header_path),
            "header_sha256": self.header_sha256,
            "library_path": None if self.path is None else str(self.path),
            "library_sha256": self.library_sha256,
            "load_error": self.load_error,
            "missing_optional_cuda_symbols": list(self.missing_optional_cuda_symbols),
            "missing_symbols": list(self.missing_symbols),
            "optional_cuda_symbols": list(self.optional_cuda_symbols),
            "required_symbols": list(self.required_symbols),
            "usable": self.usable,
        }

    def describe_failure(self) -> str:
        """Return a concise actionable error for bridge construction."""

        if self.usable:
            return ""
        details: list[str] = []
        if self.compatibility_error:
            details.append(self.compatibility_error)
        if self.load_error:
            details.append(self.load_error)
        if self.missing_symbols:
            details.append(
                "missing required symbols: " + ", ".join(self.missing_symbols)
            )
        if self.abi_mismatches:
            details.append(
                "ABI mismatches: "
                + "; ".join(
                    check.describe() for check in self.abi_checks
                    if check.name in self.abi_mismatches
                )
            )
        return f"xTBloom {self.kind} native library preflight failed" + (
            ": " + "; ".join(details) if details else ""
        )


def native_library_environment(kind: NativeLibraryKind) -> str:
    """Return the canonical environment variable for a native library kind."""

    if kind not in _ENVIRONMENT_NAMES:
        raise ValueError(f"unsupported native library kind: {kind!r}")
    return _ENVIRONMENT_NAMES[kind]


def select_native_library(
    path: str | os.PathLike[str] | None = None,
    *,
    kind: NativeLibraryKind = "cpu",
    environ: Mapping[str, str] | None = None,
) -> NativeLibrarySelection:
    """Resolve a native library from an explicit path or canonical ENV01 input.

    Explicit paths and their canonical environment variable must agree when
    both are supplied. This prevents a shell configuration from silently
    selecting a different backend than the command requested. The returned
    path is absolute and must point to an existing regular file.
    """

    environment = os.environ if environ is None else environ
    variable = native_library_environment(kind)
    configured = environment.get(variable)
    source_variable = variable
    if kind == "cpu" and (configured is None or not configured.strip()):
        configured = environment.get(_LEGACY_CPU_ENVIRONMENT)
        source_variable = _LEGACY_CPU_ENVIRONMENT

    explicit = None if path is None else Path(path).expanduser()
    from_environment = (
        None
        if configured is None or not configured.strip()
        else Path(configured).expanduser()
    )
    if explicit is not None and from_environment is not None:
        if explicit.resolve(strict=False) != from_environment.resolve(strict=False):
            raise NativeLibraryError(
                f"conflicting {kind} native library settings: explicit path "
                f"{str(explicit)!r} and {source_variable}={configured!r}"
            )

    candidate = explicit or from_environment
    if candidate is None:
        raise NativeLibraryError(
            f"{kind} xTBloom native library is not configured; pass "
            f"library_path/--library or set {variable}"
        )

    resolved = candidate.resolve(strict=False)
    if not resolved.is_file():
        source = "explicit path" if explicit is not None else source_variable
        raise NativeLibraryError(
            f"{kind} xTBloom native library from {source} does not exist or is "
            f"not a file: {resolved}"
        )
    source = "explicit path" if explicit is not None else source_variable
    return NativeLibrarySelection(path=resolved, kind=kind, source=source)


def resolve_native_library(
    path: str | os.PathLike[str] | None = None,
    *,
    kind: NativeLibraryKind = "cpu",
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return the selected native library path."""

    return select_native_library(path, kind=kind, environ=environ).path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_cpu_abi(library: Any) -> tuple[NativeABICheck, ...]:
    """Probe CPU struct initializers without creating a context or running SCC."""

    checks: list[NativeABICheck] = []
    for name, init_symbol, struct_type in _CPU_ABI_SPECS:
        expected_size = ctypes.sizeof(struct_type)
        actual_size: int | None = None
        actual_api_version: int | None = None
        status: int | None = None
        error: str | None = None
        try:
            initializer = getattr(library, init_symbol)
            initializer.argtypes = [
                ctypes.POINTER(struct_type),
                ctypes.c_size_t,
            ]
            initializer.restype = ctypes.c_int32
            value = struct_type()
            status = int(initializer(ctypes.byref(value), expected_size))
            actual_size = int(value.struct_size)
            actual_api_version = int(value.api_version)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        checks.append(
            NativeABICheck(
                name=name,
                init_symbol=init_symbol,
                expected_size=expected_size,
                expected_api_version=NATIVE_ABI_VERSION,
                actual_size=actual_size,
                actual_api_version=actual_api_version,
                status=status,
                error=error,
            )
        )
    return tuple(checks)


def inspect_native_library(
    path: str | os.PathLike[str] | None = None,
    *,
    kind: NativeLibraryKind = "cpu",
    environ: Mapping[str, str] | None = None,
    header_path: str | os.PathLike[str] | None = None,
    require_device_symbols: bool = False,
) -> NativeLibraryReport:
    """Load a library and report the symbols required by the requested mode.

    The preflight does not create an xTBloom context or run a calculation. It
    rejects exact known-unsafe build hashes before loading the shared object.
    Otherwise it checks exported symbol names, invokes only the CPU struct
    initializers to verify struct_size/api_version, and records hashes for
    reproducibility. CUDA device symbols are optional unless the caller
    explicitly requests the device evaluator. Passing these checks does not
    establish native runtime safety.
    """

    required = CORE_NATIVE_SYMBOLS + (
        CUDA_DEVICE_SYMBOLS if require_device_symbols else ()
    )
    optional = CUDA_DEVICE_SYMBOLS
    try:
        selection = select_native_library(path, kind=kind, environ=environ)
    except (NativeLibraryError, ValueError) as exc:
        return NativeLibraryReport(
            path=None,
            kind=kind,
            header_path=None,
            library_sha256=None,
            header_sha256=None,
            required_symbols=required,
            missing_symbols=required,
            optional_cuda_symbols=optional,
            missing_optional_cuda_symbols=optional,
            load_error=str(exc),
        )

    resolved_header: Path | None = None
    header_hash: str | None = None
    header_error: str | None = None
    if header_path is not None:
        resolved_header = Path(header_path).expanduser().resolve(strict=False)
        if not resolved_header.is_file():
            header_error = (
                "header file does not exist or is not a file: "
                f"{resolved_header}"
            )
        else:
            header_hash = _sha256(resolved_header)

    library_hash = _sha256(selection.path)
    incompatibility = _KNOWN_UNSAFE_BUILDS.get(library_hash)
    if incompatibility is not None:
        return NativeLibraryReport(
            path=selection.path,
            kind=kind,
            header_path=resolved_header,
            library_sha256=library_hash,
            header_sha256=header_hash,
            required_symbols=required,
            missing_symbols=(),
            optional_cuda_symbols=optional,
            missing_optional_cuda_symbols=(),
            load_error=header_error,
            compatibility_error=(
                f"known unsafe xTBloom build SHA-256 {library_hash}: "
                f"{incompatibility} Library not loaded; symbol and ABI probes "
                "NOT RUN."
            ),
        )

    try:
        library = ctypes.CDLL(str(selection.path))
    except OSError as exc:
        return NativeLibraryReport(
            path=selection.path,
            kind=kind,
            header_path=resolved_header,
            library_sha256=library_hash,
            header_sha256=header_hash,
            required_symbols=required,
            missing_symbols=required,
            optional_cuda_symbols=optional,
            missing_optional_cuda_symbols=optional,
            load_error=f"could not load library: {exc}",
        )

    missing = tuple(name for name in required if not hasattr(library, name))
    missing_optional = tuple(
        name for name in optional if not hasattr(library, name)
    )
    abi_checks = () if missing else _probe_cpu_abi(library)
    abi_mismatches = tuple(check.name for check in abi_checks if not check.valid)
    errors = [header_error] if header_error else []
    return NativeLibraryReport(
        path=selection.path,
        kind=kind,
        header_path=resolved_header,
        library_sha256=library_hash,
        header_sha256=header_hash,
        required_symbols=required,
        missing_symbols=missing,
        optional_cuda_symbols=optional,
        missing_optional_cuda_symbols=missing_optional,
        abi_checks=abi_checks,
        abi_mismatches=abi_mismatches,
        load_error="; ".join(errors) if errors else None,
    )


def load_native_library(
    path: str | os.PathLike[str] | None = None,
    *,
    kind: NativeLibraryKind = "cpu",
    environ: Mapping[str, str] | None = None,
    require_device_symbols: bool = False,
) -> ctypes.CDLL:
    """Load a preflighted library or fail before any native computation."""

    report = inspect_native_library(
        path,
        kind=kind,
        environ=environ,
        require_device_symbols=require_device_symbols,
    )
    if not report.usable:
        raise NativeLibraryError(report.describe_failure())
    assert report.path is not None  # guarded by ``report.usable``
    try:
        return ctypes.CDLL(str(report.path))
    except OSError as exc:  # pragma: no cover - race after the preflight
        raise NativeLibraryError(
            f"could not load native library {report.path}: {exc}"
        ) from exc


__all__ = [
    "NATIVE_ABI_VERSION",
    "NativeABICheck",
    "NativeLibraryError",
    "NativeLibraryKind",
    "NativeLibrarySelection",
    "NativeLibraryReport",
    "CORE_NATIVE_SYMBOLS",
    "CUDA_DEVICE_SYMBOLS",
    "native_library_environment",
    "inspect_native_library",
    "load_native_library",
    "resolve_native_library",
    "select_native_library",
]
