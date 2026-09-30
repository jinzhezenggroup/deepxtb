from __future__ import annotations

from pathlib import Path

import pytest

from deepxtb import (
    NativeLibraryError,
    native_library_environment,
    resolve_native_library,
    select_native_library,
)


def test_resolves_canonical_environment_path(tmp_path: Path) -> None:
    library = tmp_path / "libxtbloom.so"
    library.touch()

    selection = select_native_library(
        kind="cpu", environ={"DEEPXTB_XTBLOOM_LIBRARY": str(library)}
    )

    assert selection.path == library.resolve()
    assert selection.source == "DEEPXTB_XTBLOOM_LIBRARY"
    assert native_library_environment("cpu") == "DEEPXTB_XTBLOOM_LIBRARY"


def test_explicit_path_must_agree_with_environment(tmp_path: Path) -> None:
    first = tmp_path / "first.so"
    second = tmp_path / "second.so"
    first.touch()
    second.touch()

    with pytest.raises(NativeLibraryError, match="conflicting"):
        resolve_native_library(
            first,
            kind="cpu",
            environ={"DEEPXTB_XTBLOOM_LIBRARY": str(second)},
        )


def test_cpu_keeps_legacy_environment_alias(tmp_path: Path) -> None:
    library = tmp_path / "legacy.so"
    library.touch()

    selection = select_native_library(
        kind="cpu", environ={"XTBLOOM_LIBRARY": str(library)}
    )

    assert selection.path == library.resolve()
    assert selection.source == "XTBLOOM_LIBRARY"


def test_cuda_requires_the_cuda_environment_name(tmp_path: Path) -> None:
    library = tmp_path / "libxtbloom-cuda.so"
    library.touch()

    assert resolve_native_library(
        kind="cuda", environ={"DEEPXTB_XTBLOOM_CUDA_LIBRARY": str(library)}
    ) == library.resolve()

    with pytest.raises(NativeLibraryError, match="DEEPXTB_XTBLOOM_CUDA_LIBRARY"):
        resolve_native_library(kind="cuda", environ={})


def test_missing_explicit_path_reports_the_resolved_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.so"

    with pytest.raises(NativeLibraryError, match=str(missing)):
        resolve_native_library(missing, environ={})
