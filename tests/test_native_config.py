from __future__ import annotations

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.portable


@pytest.fixture
def native_plugin_source() -> str:
    """Load the repository fixture for isolated pytester subprocesses."""

    return Path(__file__).with_name("conftest.py").read_text(encoding="utf-8")


def test_missing_native_library_skips_in_ordinary_mode(
    pytester, native_plugin_source: str, tmp_path: Path
) -> None:
    pytester.makeconftest(native_plugin_source)
    pytester.makepyfile(
        test_native="""
def test_requires_cpu_library(native_cpu_library):
    raise AssertionError('the unavailable native test should not run')
"""
    )

    result = pytester.runpytest(
        "--native-library", str(tmp_path / "missing-libxtbloom.so"), "-q", "-rs"
    )

    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(
        ["*native_cpu library does not exist or is not a file*"]
    )


def test_require_native_turns_missing_library_into_failure(
    pytester, native_plugin_source: str, tmp_path: Path
) -> None:
    pytester.makeconftest(native_plugin_source)
    pytester.makepyfile(
        test_native="""
def test_requires_cpu_library(native_cpu_library):
    raise AssertionError('the unavailable native test should not run')
"""
    )

    result = pytester.runpytest(
        "--native-library",
        str(tmp_path / "missing-libxtbloom.so"),
        "--require-native",
        "-q",
    )

    assert result.ret != 0
    result.stdout.fnmatch_lines(
        ["*native_cpu library does not exist or is not a file*"]
    )


def test_cpu_environment_path_is_injected_into_native_fixture(
    pytester,
    native_plugin_source: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    library = tmp_path / "libxtbloom.so"
    library.touch()
    monkeypatch.setenv("DEEPXTB_XTBLOOM_LIBRARY", str(library))
    pytester.makeconftest(native_plugin_source)
    pytester.makepyfile(
        test_native=f"""
from pathlib import Path


def test_requires_cpu_library(native_cpu_library):
    assert native_cpu_library == Path({str(library)!r}).resolve()
"""
    )

    result = pytester.runpytest("-q")

    result.assert_outcomes(passed=1)
