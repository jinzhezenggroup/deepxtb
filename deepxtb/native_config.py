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

NativeLibraryKind = Literal["cpu", "cuda"]

_ENVIRONMENT_NAMES: dict[NativeLibraryKind, str] = {
    "cpu": "DEEPXTB_XTBLOOM_LIBRARY",
    "cuda": "DEEPXTB_XTBLOOM_CUDA_LIBRARY",
}
_LEGACY_CPU_ENVIRONMENT = "XTBLOOM_LIBRARY"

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
    load_error: str | None = None

    @property
    def usable(self) -> bool:
        """Whether the requested bridge symbols can be loaded."""

        return self.load_error is None and not self.missing_symbols

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serializable diagnostics."""

        return {
            "backend": self.kind,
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
        if self.load_error:
            details.append(self.load_error)
        if self.missing_symbols:
            details.append(
                "missing required symbols: " + ", ".join(self.missing_symbols)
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
    only loads the shared object, checks exported symbol names, and records
    hashes for reproducibility. CUDA device symbols are optional unless the
    caller explicitly requests the device evaluator.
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

    try:
        library = ctypes.CDLL(str(selection.path))
    except OSError as exc:
        return NativeLibraryReport(
            path=selection.path,
            kind=kind,
            header_path=resolved_header,
            library_sha256=_sha256(selection.path),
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
    errors = [header_error] if header_error else []
    return NativeLibraryReport(
        path=selection.path,
        kind=kind,
        header_path=resolved_header,
        library_sha256=_sha256(selection.path),
        header_sha256=header_hash,
        required_symbols=required,
        missing_symbols=missing,
        optional_cuda_symbols=optional,
        missing_optional_cuda_symbols=missing_optional,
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
