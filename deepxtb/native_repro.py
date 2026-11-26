"""Repeat native CPU pytest checks in isolated processes, preserving failures.

This diagnostic does not establish native-library safety or replace the tests'
scientific acceptance criteria. Run it from a Git checkout in a prepared,
locked environment, on an allocated compute node where required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Sequence
from xml.etree import ElementTree

_RAGGED_TEST = (
    "tests/test_backend.py::test_scc_batch_step_combines_ragged_member_graphs"
)
_JUNIT_PREFIX = "deepxtb_native_repro"
_ENVIRONMENT = (
    "XTBLOOM_CPU_ISA", "OMP_NUM_THREADS", "OMP_DYNAMIC", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "MKL_THREADING_LAYER", "MKL_INTERFACE_LAYER",
    "LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "CUDA_HOME",
    "DEEPXTB_XTBLOOM_LIBRARY", "DEEPXTB_XTBLOOM_CUDA_LIBRARY", "XTBLOOM_LIBRARY",
    "PYTHONPATH", "PYTHONHASHSEED", "PYTEST_ADDOPTS", "PYTEST_PLUGINS",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "MALLOC_PERTURB_", "GLIBC_TUNABLES",
    "SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
    "LC_ALL", "LANG",
)
_GDB_SIGNAL = re.compile(r"received signal (SIG[A-Z0-9]+)")
_GDB_COMMANDS = """set disable-randomization off
set pagination off
run
thread apply all bt
info sharedlibrary
if $_isvoid($_exitcode)
  info proc mappings
  x/12i $pc
  info registers
end
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_identity(cwd: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(cwd), *args], stderr=subprocess.PIPE, text=True,
        ).strip()

    root = Path(git("rev-parse", "--show-toplevel"))
    status = git("status", "--porcelain", "--untracked-files=normal")
    lock = root / "uv.lock"
    if not lock.is_file():
        raise ValueError("the source checkout must contain uv.lock")
    patch = subprocess.check_output([
        "git", "-C", str(root), "diff", "HEAD", "--binary", "--no-ext-diff",
        "--no-textconv",
    ])
    untracked = subprocess.check_output([
        "git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z",
    ]).decode().split("\0")
    untracked_python = [
        {"path": name, "sha256": _sha256(root / name)}
        for name in untracked if name.endswith(".py") and (root / name).is_file()
    ]
    return {
        "root": str(root), "git_sha": git("rev-parse", "HEAD"),
        "dirty": bool(status), "git_status": status,
        "lock_sha256": _sha256(lock),
        "tracked_diff_sha256": hashlib.sha256(patch).hexdigest(),
        "untracked_python": untracked_python,
        "reproducibility": (
            "dirty-not-fully-reproducible" if status else "clean-git-checkout"
        ),
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _pytest_command(library: Path, selection: str) -> list[str]:
    targets = ["tests"] if selection == "native_cpu" else [_RAGGED_TEST]
    return [
        sys.executable, "-m", "pytest", *targets, "-m", "native_cpu",
        "--require-native",
        "--native-library", str(library), "-q", "-rs",
    ]


def _pytest_outcome(path: Path, *, selection: str) -> dict[str, Any]:
    """Require pytest's call-phase pass statistics, not just a zero exit."""

    counts = None
    error = None
    try:
        root = ElementTree.parse(path).getroot()
        suites = [root] if root.tag == "testsuite" else (
            list(root.findall("testsuite")) if root.tag == "testsuites" else []
        )
        if not suites:
            raise ValueError("JUnit report has no pytest test suites")
        counts = dict.fromkeys(("tests", "errors", "failures", "skipped"), 0)
        for suite in suites:
            for name in counts:
                value = int(suite.attrib[name])
                if value < 0:
                    raise ValueError(f"negative JUnit {name} count")
                counts[name] += value
        counts["passed"] = counts["tests"] - sum(
            counts[name] for name in ("errors", "failures", "skipped")
        )
        if any(counts[name] for name in ("errors", "failures", "skipped")):
            raise ValueError("pytest reported errors, failures or skipped tests")
        if counts["passed"] <= 0:
            raise ValueError("pytest reported no passed test calls")
        cases = [case for suite in suites for case in suite.findall("testcase")]
        if counts["passed"] != len(cases) or any(
            case.find(outcome) is not None for case in cases
            for outcome in ("skipped", "failure", "error")
        ):
            raise ValueError("JUnit call counts do not match passed test cases")
        if selection == "ragged":
            filename, name = _RAGGED_TEST.split("::")
            classname = (
                f"{_JUNIT_PREFIX}." + filename.removesuffix(".py").replace("/", ".")
            )
            if not any(
                case.get("name") == name and case.get("classname") == classname
                for case in cases
            ):
                raise ValueError(f"requested native test did not pass: {_RAGGED_TEST}")
    except (OSError, ElementTree.ParseError, KeyError, ValueError) as exc:
        error = f"cannot verify executed pytest passes: {exc}"
    return {"counts": counts, "error": error}


def _kill_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _run_process(
    command: list[str], *, cwd: Path, timeout: float,
    stdout: Path, stderr: Path, debugger: bool,
    environment_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    timed_out = False
    error = None
    returncode = None
    with stdout.open("wb") as out, stderr.open("wb") as err:
        try:
            process = subprocess.Popen(
                command, cwd=cwd, stdout=out, stderr=err, start_new_session=True,
                env={**os.environ, **environment_overrides}
                if environment_overrides else None,
            )
        except OSError as exc:
            error = str(exc)
        else:
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_process_group(process)
                returncode = process.returncode
            except BaseException:
                _kill_process_group(process)
                raise
    reported_signal = None
    if debugger:
        for log in (stdout, stderr):
            with log.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    match = _GDB_SIGNAL.search(line)
                    if match:
                        reported_signal = match.group(1)
    process_signal = None
    if returncode is not None and returncode < 0:
        try:
            process_signal = signal.Signals(-returncode).name
        except ValueError:
            process_signal = str(-returncode)
    status = "TIMEOUT" if timed_out else (
        "PASS" if returncode == 0 and not reported_signal and not error else "FAIL"
    )
    return {
        "status": status, "returncode": returncode, "signal": process_signal,
        "debugger_reported_signal": reported_signal, "timed_out": timed_out,
        "error": error, "elapsed_seconds": time.monotonic() - started,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--selection", choices=("ragged", "native_cpu"),
                        default="ragged")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="wall-clock seconds per child process (default: 120)")
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory; existing paths are refused")
    parser.add_argument("--gdb", action="store_true",
                        help="run each pytest child under GDB and retain backtraces")
    parser.add_argument(
        "--artifact", type=Path, action="append", default=[], metavar="PATH",
        help="hash a build manifest/header/shim/provider; may be repeated",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Return nonzero on the first failure, signal, timeout or setup error."""

    parser = _parser()
    args = parser.parse_args(argv)
    if os.name != "posix":
        parser.error("this native CPU diagnostic requires POSIX process groups")
    if args.repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--repeat and --timeout must be positive and finite")
    library = args.library.expanduser().resolve()
    if not library.is_file():
        parser.error(f"native library does not exist or is not a file: {library}")
    output = args.output.expanduser().absolute()
    if output.exists():
        parser.error(f"refusing to overwrite existing output: {output}")
    debugger = shutil.which("gdb") if args.gdb else None
    if args.gdb and debugger is None:
        parser.error("--gdb requested but gdb is unavailable on PATH")
    cwd = Path.cwd().resolve()
    try:
        source = _source_identity(cwd)
        library_hash = _sha256(library)
        artifacts = []
        for path in args.artifact:
            resolved = path.expanduser().resolve()
            if not resolved.is_file():
                raise ValueError(
                    f"artifact does not exist or is not a file: {resolved}"
                )
            artifacts.append({"path": str(resolved), "sha256": _sha256(resolved)})
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(f"cannot establish source/library provenance: {exc}")
    pending_junit = output / "pytest.junit.xml"
    command = [
        *_pytest_command(library, args.selection),
        "--rootdir", source["root"],
        "--junit-prefix", _JUNIT_PREFIX, "--junitxml", str(pending_junit),
    ]
    debugger_commands = output / "gdb-commands.txt" if debugger else None
    if debugger:
        command = [
            debugger, "--nx", "--batch", "--return-child-result",
            "--command", str(debugger_commands), "--args", *command,
        ]
    environment_overrides = {"LC_ALL": "C", "LANG": "C"} if debugger else {}
    packages = {}
    for name in ("numpy", "torch", "pytest"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        output.mkdir(parents=True, exist_ok=False)
        if debugger_commands:
            debugger_commands.write_text(_GDB_COMMANDS, encoding="utf-8")
    except OSError as exc:
        parser.error(f"cannot prepare fresh output directory: {exc}")
    report: dict[str, Any] = {
        "format_version": 1, "status": "RUNNING", "source": source,
        "library": {"path": str(library), "sha256": library_hash},
        "artifacts": artifacts,
        "environment": {name: os.environ.get(name) for name in _ENVIRONMENT},
        "environment_overrides": environment_overrides,
        "runtime": {
            "python": sys.version, "executable": sys.executable,
            "hostname": platform.node(), "platform": platform.platform(),
            "packages": packages,
        },
        "cwd": str(cwd), "command": command, "selection": args.selection,
        "requested_repeats": args.repeat, "timeout_seconds": args.timeout,
        "debugger": debugger, "attempts": [],
        "debugger_commands_file": (
            debugger_commands.name if debugger_commands else None
        ),
        "scope": "bounded executed pytest passes; does not certify native SCC safety",
    }
    report_path = output / "report.json"
    _write_report(report_path, report)
    try:
        for index in range(1, args.repeat + 1):
            attempt: dict[str, Any] = {
                "index": index, "status": "RUNNING",
                "stdout": f"attempt-{index:04d}.stdout.txt",
                "stderr": f"attempt-{index:04d}.stderr.txt",
                "junit_xml": f"attempt-{index:04d}.junit.xml",
            }
            report["attempts"].append(attempt)
            _write_report(report_path, report)
            attempt.update(_run_process(
                command, cwd=cwd, timeout=args.timeout,
                stdout=output / attempt["stdout"],
                stderr=output / attempt["stderr"], debugger=bool(debugger),
                environment_overrides=environment_overrides,
            ))
            junit = output / attempt["junit_xml"]
            if pending_junit.is_file():
                pending_junit.replace(junit)
            attempt["pytest"] = _pytest_outcome(junit, selection=args.selection)
            if attempt["status"] == "PASS" and attempt["pytest"]["error"]:
                attempt["status"] = "FAIL"
            if attempt["status"] != "PASS":
                report["status"] = "FAIL"
                break
            _write_report(report_path, report)
        else:
            report["status"] = "PASS"
    except KeyboardInterrupt:
        report["status"] = "FAIL"
        report["error"] = "interrupted; current attempt is not a pass"
        _write_report(report_path, report)
        return 130
    except OSError as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
    _write_report(report_path, report)
    print(f"{report['status']}: {report_path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
