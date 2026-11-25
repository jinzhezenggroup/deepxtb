"""Capability-gated configuration for native integration tests.

The test suite never guesses a developer checkout path.  Native libraries are
selected explicitly through pytest options or the documented environment
variables, and ordinary development skips unavailable capabilities while an
explicit acceptance run fails closed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import pytest
import torch

_NativeKind = Literal["cpu", "cuda"]

_OPTION_NAMES: dict[_NativeKind, str] = {
    "cpu": "native_library",
    "cuda": "native_cuda_library",
}
_ENV_NAMES: dict[_NativeKind, str] = {
    "cpu": "DEEPXTB_XTBLOOM_LIBRARY",
    "cuda": "DEEPXTB_XTBLOOM_CUDA_LIBRARY",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register explicit native-library and fail-closed test options."""

    group = parser.getgroup("deepxtb native")
    group.addoption(
        "--native-library",
        dest="native_library",
        metavar="PATH",
        help=(
            "CPU xTBloom research library for native_cpu tests; use with "
            "DEEPXTB_XTBLOOM_LIBRARY."
        ),
    )
    group.addoption(
        "--native-cuda-library",
        dest="native_cuda_library",
        metavar="PATH",
        help=(
            "CUDA xTBloom research library for native_cuda tests; use with "
            "DEEPXTB_XTBLOOM_CUDA_LIBRARY."
        ),
    )
    group.addoption(
        "--require-native",
        action="store_true",
        dest="require_native",
        help=(
            "Fail instead of skipping when a requested native library or CUDA "
            "runtime is unavailable."
        ),
    )


def _configured_value(config: pytest.Config, kind: _NativeKind) -> str | None:
    option = config.getoption(_OPTION_NAMES[kind])
    environment = os.environ.get(_ENV_NAMES[kind])

    # Keep the older generic CPU alias usable while making the canonical ENV01
    # variable explicit in the help text and documentation.  CUDA deliberately
    # has its own variable so a CPU and CUDA build cannot be confused.
    if kind == "cpu" and not environment:
        environment = os.environ.get("XTBLOOM_LIBRARY")

    if option and environment:
        option_path = Path(option).expanduser().resolve()
        environment_path = Path(environment).expanduser().resolve()
        if option_path != environment_path:
            pytest.fail(
                f"conflicting {kind} native library settings: "
                f"--native-{'' if kind == 'cpu' else 'cuda-'}library={option!r} "
                f"and {_ENV_NAMES[kind]}={environment!r}"
            )
    return option or environment


def _native_library(config: pytest.Config, kind: _NativeKind) -> Path:
    value = _configured_value(config, kind)
    label = f"native_{kind}"
    if kind == "cuda" and not torch.cuda.is_available():
        message = "native_cuda runtime unavailable: CUDA PyTorch is unavailable"
        if config.getoption("require_native"):
            pytest.fail(message)
        pytest.skip(message)
    if value is None:
        message = (
            f"{label} library unavailable; set {_ENV_NAMES[kind]} or pass "
            f"--native-{'' if kind == 'cpu' else 'cuda-'}library PATH"
        )
        if config.getoption("require_native"):
            pytest.fail(message)
        pytest.skip(message)

    path = Path(value).expanduser()
    if not path.is_file():
        message = f"{label} library does not exist or is not a file: {path}"
        if config.getoption("require_native"):
            pytest.fail(message)
        pytest.skip(message)
    return path.resolve()


@pytest.fixture(scope="session")
def native_cpu_library(request: pytest.FixtureRequest) -> Path:
    """Return the configured CPU library or skip/fail according to the mode."""

    return _native_library(request.config, "cpu")


@pytest.fixture(scope="session")
def native_cuda_library(request: pytest.FixtureRequest) -> Path:
    """Return the configured CUDA library or skip/fail according to the mode."""

    return _native_library(request.config, "cuda")


@pytest.fixture(scope="session")
def native_cuda_runtime(request: pytest.FixtureRequest) -> bool:
    """Require a CUDA-capable PyTorch runtime with acceptance-mode semantics."""

    if torch.cuda.is_available():
        return True
    message = "native CUDA runtime unavailable: CUDA PyTorch is unavailable"
    if request.config.getoption("require_native"):
        pytest.fail(message)
    pytest.skip(message)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Keep new Python regressions in portable CI unless native-marked."""

    native_markers = ("native_cpu", "native_cuda", "native_cpu_cuda")
    for item in items:
        if not any(item.get_closest_marker(name) for name in native_markers):
            item.add_marker(pytest.mark.portable)
