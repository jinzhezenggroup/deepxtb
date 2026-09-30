from __future__ import annotations

import json
from pathlib import Path

import pytest

import deepxtb.native_config as native_config
from deepxtb import (
    NativeLibraryError,
    inspect_native_library,
    load_native_library,
    native_library_environment,
    resolve_native_library,
    select_native_library,
)
from deepxtb.native_config import CORE_NATIVE_SYMBOLS, CUDA_DEVICE_SYMBOLS
from deepxtb.native_doctor import main as native_doctor_main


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


class _FakeLibrary:
    def __init__(self, symbols: tuple[str, ...]) -> None:
        for symbol in symbols:
            setattr(self, symbol, object())


def test_cpu_preflight_accepts_core_and_reports_cuda_as_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library_path = tmp_path / "libxtbloom.so"
    library_path.touch()
    fake = _FakeLibrary(CORE_NATIVE_SYMBOLS)
    monkeypatch.setattr(native_config.ctypes, "CDLL", lambda _: fake)

    report = inspect_native_library(library_path)

    assert report.usable
    assert report.missing_symbols == ()
    assert report.missing_optional_cuda_symbols == CUDA_DEVICE_SYMBOLS
    assert report.library_sha256 is not None
    assert load_native_library(library_path) is fake


def test_preflight_reports_missing_required_symbol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library_path = tmp_path / "libxtbloom.so"
    library_path.touch()
    missing = CORE_NATIVE_SYMBOLS[-1]
    fake = _FakeLibrary(
        tuple(symbol for symbol in CORE_NATIVE_SYMBOLS if symbol != missing)
    )
    monkeypatch.setattr(native_config.ctypes, "CDLL", lambda _: fake)

    report = inspect_native_library(library_path)

    assert not report.usable
    assert report.missing_symbols == (missing,)
    with pytest.raises(NativeLibraryError, match=missing):
        load_native_library(library_path)


def test_cuda_device_preflight_requires_device_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library_path = tmp_path / "libxtbloom-cuda.so"
    library_path.touch()
    fake = _FakeLibrary(CORE_NATIVE_SYMBOLS)
    monkeypatch.setattr(native_config.ctypes, "CDLL", lambda _: fake)

    report = inspect_native_library(
        library_path, kind="cuda", require_device_symbols=True
    )

    assert not report.usable
    assert report.missing_symbols == CUDA_DEVICE_SYMBOLS


def test_doctor_emits_machine_readable_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    library_path = tmp_path / "libxtbloom.so"
    library_path.touch()
    fake = _FakeLibrary(CORE_NATIVE_SYMBOLS)
    monkeypatch.setattr(native_config.ctypes, "CDLL", lambda _: fake)

    assert native_doctor_main(["--library", str(library_path), "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["usable"] is True
    assert payload["library_path"] == str(library_path.resolve())
    assert payload["missing_symbols"] == []
