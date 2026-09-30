"""Explicit discovery and diagnostics for xTBloom native libraries.

The native bridge is a research adapter and must never guess a developer
checkout. This module keeps the supported environment contract in one place
for the bridge and command-line smoke tools.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

NativeLibraryKind = Literal["cpu", "cuda"]

_ENVIRONMENT_NAMES: dict[NativeLibraryKind, str] = {
    "cpu": "DEEPXTB_XTBLOOM_LIBRARY",
    "cuda": "DEEPXTB_XTBLOOM_CUDA_LIBRARY",
}
_LEGACY_CPU_ENVIRONMENT = "XTBLOOM_LIBRARY"


class NativeLibraryError(FileNotFoundError):
    """Raised when an explicitly requested native library cannot be selected."""


@dataclass(frozen=True)
class NativeLibrarySelection:
    """Resolved native library path and the configuration source it used."""

    path: Path
    kind: NativeLibraryKind
    source: str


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


__all__ = [
    "NativeLibraryError",
    "NativeLibraryKind",
    "NativeLibrarySelection",
    "native_library_environment",
    "resolve_native_library",
    "select_native_library",
]
