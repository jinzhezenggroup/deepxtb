"""Preflight one xTBloom native library without running an SCC calculation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .native_config import inspect_native_library


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        choices=("cpu", "cuda"),
        default="cpu",
        help="requested native backend (default: cpu)",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="shared library; defaults to the canonical backend environment variable",
    )
    parser.add_argument(
        "--header",
        type=Path,
        default=None,
        help="optional published xTBloom header to hash for provenance",
    )
    parser.add_argument(
        "--require-device-symbols",
        action="store_true",
        help="require CUDA device-model upload/gradient symbols as well as CPU symbols",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit one JSON object instead of human-readable diagnostics",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a fail-closed native dependency preflight."""

    args = _parser().parse_args(argv)
    report = inspect_native_library(
        args.library,
        kind=args.kind,
        header_path=args.header,
        require_device_symbols=args.require_device_symbols,
    )
    payload = report.as_dict()
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(f"status: {'usable' if report.usable else 'invalid'}")
        for key in (
            "backend",
            "library_path",
            "library_sha256",
            "header_path",
            "header_sha256",
            "required_symbols",
            "abi_checks",
            "abi_mismatches",
            "compatibility_error",
            "load_error",
            "missing_symbols",
            "optional_cuda_symbols",
            "missing_optional_cuda_symbols",
        ):
            print(f"{key}: {payload[key]}")
    return 0 if report.usable else 1


if __name__ == "__main__":
    raise SystemExit(main())
