from __future__ import annotations

import ctypes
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
from deepxtb.native_config import (
    CORE_NATIVE_SYMBOLS,
    CUDA_DEVICE_SYMBOLS,
    NATIVE_ABI_VERSION,
)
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


class _FakeInitializer:
    def __init__(
        self, expected_size: int, *, size_delta: int = 0, api_version: int
    ) -> None:
        self.expected_size = expected_size
        self.size_delta = size_delta
        self.api_version = api_version

    def __call__(self, pointer: object, _size: int) -> int:
        header = ctypes.cast(
            pointer, ctypes.POINTER(ctypes.c_uint32 * 2)
        ).contents
        header[0] = self.expected_size + self.size_delta
        header[1] = self.api_version
        return 0


class _FakeLibrary:
    def __init__(
        self,
        symbols: tuple[str, ...],
        *,
        size_delta: int = 0,
        api_version: int = NATIVE_ABI_VERSION,
    ) -> None:
        abi_initializers = {
            init_symbol: ctypes.sizeof(struct_type)
            for _, init_symbol, struct_type in native_config._CPU_ABI_SPECS
        }
        for symbol in symbols:
            if symbol in abi_initializers:
                setattr(
                    self,
                    symbol,
                    _FakeInitializer(
                        abi_initializers[symbol],
                        size_delta=size_delta,
                        api_version=api_version,
                    ),
                )
            else:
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
    assert report.compatibility_error is None
    assert report.missing_symbols == ()
    assert report.abi_mismatches == ()
    assert all(check.valid for check in report.abi_checks)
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


def test_preflight_rejects_abi_size_and_version_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library_path = tmp_path / "libxtbloom.so"
    library_path.touch()
    fake = _FakeLibrary(
        CORE_NATIVE_SYMBOLS,
        size_delta=8,
        api_version=NATIVE_ABI_VERSION + 1,
    )
    monkeypatch.setattr(native_config.ctypes, "CDLL", lambda _: fake)

    report = inspect_native_library(library_path)

    assert not report.usable
    assert report.abi_mismatches == tuple(
        name for name, _, _ in native_config._CPU_ABI_SPECS
    )
    with pytest.raises(NativeLibraryError, match="ABI mismatches"):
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
    assert payload["abi_mismatches"] == []
    assert all(check["valid"] for check in payload["abi_checks"])


@pytest.mark.parametrize(
    ("kind", "require_device_symbols"),
    [("cpu", False), ("cuda", False), ("cuda", True)],
)
def test_known_unsafe_build_is_rejected_before_any_native_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    require_device_symbols: bool,
) -> None:
    """The exact crashing binary cannot bypass the gate through backend mode."""

    library_path = tmp_path / "renamed-library.so"
    library_path.write_bytes(b"portable provenance fixture, never loaded")
    unsafe_hash = (
        "9628d0bd097f62e9696f51f5a549ec7f33ae9191a59dd390aa0116363bb1b2cf"
    )
    monkeypatch.setattr(native_config, "_sha256", lambda _: unsafe_hash)
    load_calls: list[str] = []

    def forbidden_load(path: str) -> None:
        load_calls.append(path)
        pytest.fail("known unsafe builds must be rejected before ctypes.CDLL")

    monkeypatch.setattr(native_config.ctypes, "CDLL", forbidden_load)
    report = inspect_native_library(
        library_path, kind=kind, require_device_symbols=require_device_symbols,
        environ={},
    )
    assert not report.usable
    assert report.library_sha256 == unsafe_hash
    assert report.path == library_path.resolve()
    assert report.load_error is None
    assert report.abi_checks == () and report.abi_mismatches == ()
    assert report.missing_symbols == ()
    assert report.missing_optional_cuda_symbols == ()
    message = report.describe_failure()
    assert unsafe_hash in message
    assert "https://github.com/jinzhezenggroup/deepxtb/issues/114" in message
    assert "docs/native-cpu-reference.md" in message
    assert "symbol and ABI probes NOT RUN" in message
    assert report.as_dict()["compatibility_error"] == report.compatibility_error
    with pytest.raises(NativeLibraryError, match="known unsafe"):
        load_native_library(
            library_path, kind=kind, require_device_symbols=require_device_symbols,
            environ={},
        )

    # A JSON doctor report carries the same reason without loading the binary.
    monkeypatch.delenv("DEEPXTB_XTBLOOM_LIBRARY", raising=False)
    monkeypatch.delenv("DEEPXTB_XTBLOOM_CUDA_LIBRARY", raising=False)
    monkeypatch.delenv("XTBLOOM_LIBRARY", raising=False)
    arguments = ["--library", str(library_path), "--kind", kind, "--json"]
    if require_device_symbols:
        arguments.append("--require-device-symbols")
    assert native_doctor_main(arguments) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["usable"] is False
    assert payload["library_sha256"] == unsafe_hash
    assert payload["compatibility_error"] == report.compatibility_error
    assert payload["abi_checks"] == []
    arguments.remove("--json")
    assert native_doctor_main(arguments) == 1
    assert "compatibility_error: known unsafe" in capsys.readouterr().out
    assert load_calls == []
