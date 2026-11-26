"""Portable fault injection for the native subprocess diagnostic only."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from deepxtb import native_repro

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")


@pytest.fixture
def diagnostic_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "source"
    root.mkdir()
    (root / "uv.lock").write_text("test lock identity\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "uv.lock"], check=True)
    subprocess.run([
        "git", "-C", str(root), "-c", "user.name=Diagnostic test",
        "-c", "user.email=diagnostic@example.invalid", "-c",
        "core.hooksPath=/dev/null", "commit", "-qm", "fixture",
    ], check=True)
    library = tmp_path / "libxtbloom.so"
    library.write_bytes(b"portable provenance fixture, never loaded")
    monkeypatch.chdir(root)
    return library


def _args(library: Path, output: Path) -> list[str]:
    return ["--library", str(library), "--output", str(output), "--repeat", "2"]


def test_repeated_processes_preserve_provenance_and_logs(
    diagnostic_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XTBLOOM_CPU_ISA", "baseline")
    monkeypatch.setenv("PRIVATE_TEST_SECRET", "never report this")
    monkeypatch.setattr(native_repro, "_pytest_command", lambda *_: [
        sys.executable, "-c",
        "import os,sys; print(os.getpid()); print('stderr retained',file=sys.stderr)",
    ])
    artifact = tmp_path / "header.h"
    artifact.write_bytes(b"public header identity")
    output = tmp_path / "results"
    assert native_repro.main([
        *_args(diagnostic_checkout, output), "--artifact", str(artifact),
        "--artifact", str(diagnostic_checkout),
    ]) == 0
    text = (output / "report.json").read_text()
    report = json.loads(text)
    assert report["status"] == "PASS"
    assert report["source"]["git_sha"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True,
    ).strip()
    assert report["source"]["dirty"] is False
    assert report["source"]["reproducibility"] == "clean-git-checkout"
    assert report["source"]["lock_sha256"] == hashlib.sha256(
        Path("uv.lock").read_bytes()
    ).hexdigest()
    assert report["library"]["sha256"] == hashlib.sha256(
        diagnostic_checkout.read_bytes()
    ).hexdigest()
    assert report["environment"]["XTBLOOM_CPU_ISA"] == "baseline"
    assert report["environment_overrides"] == {}
    assert report["artifacts"] == [
        {"path": str(artifact), "sha256": hashlib.sha256(
            artifact.read_bytes()
        ).hexdigest()},
        {"path": str(diagnostic_checkout), "sha256": report["library"]["sha256"]},
    ]
    assert set(report["runtime"]["packages"]) == {"numpy", "torch", "pytest"}
    assert all(report["runtime"]["packages"].values())
    assert "PRIVATE_TEST_SECRET" not in text and "never report this" not in text
    pids = []
    for attempt in report["attempts"]:
        assert attempt["returncode"] == 0 and attempt["status"] == "PASS"
        pids.append((output / attempt["stdout"]).read_text().strip())
        assert "stderr retained" in (output / attempt["stderr"]).read_text()
    assert len(pids) == 2 and len(set(pids)) == 2
    assert not (output / "report.json.tmp").exists()


def test_signal_failure_is_retained_and_stops_repetition(
    diagnostic_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_repro, "_pytest_command", lambda *_: [
        sys.executable, "-c",
        "import os,resource,signal; "
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
        "print('before signal',flush=True); os.kill(os.getpid(),signal.SIGSEGV)",
    ])
    output = tmp_path / "crash"
    assert native_repro.main(_args(diagnostic_checkout, output)) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    assert attempt["returncode"] == -signal.SIGSEGV
    assert attempt["signal"] == "SIGSEGV" and attempt["status"] == "FAIL"
    assert "before signal" in (output / attempt["stdout"]).read_text()


def test_timeout_kills_child_and_retains_partial_output(
    diagnostic_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_repro, "_pytest_command", lambda *_: [
        sys.executable, "-c",
        "import time; print('started',flush=True); time.sleep(60)",
    ])
    output = tmp_path / "timeout"
    assert native_repro.main([
        *_args(diagnostic_checkout, output), "--timeout", "0.5",
    ]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    assert attempt["status"] == "TIMEOUT" and attempt["timed_out"]
    assert attempt["signal"] == "SIGKILL"
    assert "started" in (output / attempt["stdout"]).read_text()


def test_gdb_signal_is_failure_even_if_debugger_returns_zero(
    diagnostic_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    debugger = tmp_path / "gdb"
    debugger.write_text(
        "#!/bin/sh\nprintf 'Program received signal SIGSEGV, Segmentation fault.\\n'\n"
        "printf 'locale=%s/%s\\n' \"$LC_ALL\" \"$LANG\"\n",
        encoding="utf-8",
    )
    debugger.chmod(0o755)
    monkeypatch.setattr(native_repro.shutil, "which", lambda _: str(debugger))
    monkeypatch.setenv("LC_ALL", "parent-locale")
    monkeypatch.setenv("LANG", "parent-language")
    output = tmp_path / "debugger"
    assert native_repro.main([*_args(diagnostic_checkout, output), "--gdb"]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    assert report["attempts"][0]["returncode"] == 0
    assert report["attempts"][0]["debugger_reported_signal"] == "SIGSEGV"
    assert report["environment_overrides"] == {"LC_ALL": "C", "LANG": "C"}
    assert os.environ["LC_ALL"] == "parent-locale"
    assert os.environ["LANG"] == "parent-language"
    assert "locale=C/C" in (
        output / report["attempts"][0]["stdout"]
    ).read_text()
    command = report["command"]
    assert "--return-child-result" in command
    assert "--nx" in command
    debugger_commands = output / report["debugger_commands_file"]
    assert command[command.index("--command") + 1] == str(debugger_commands)
    script = debugger_commands.read_text()
    assert "set disable-randomization off\n" in script
    assert "set pagination off\n" in script
    assert "thread apply all bt\ninfo sharedlibrary\n" in script
    assert (
        "if $_isvoid($_exitcode)\n  info proc mappings\n"
        "  x/12i $pc\n  info registers\nend\n"
    ) in script
    assert command[command.index("--args") + 1:] == native_repro._pytest_command(
        diagnostic_checkout, "ragged",
    )
    assert "--require-native" in command


def test_existing_output_is_never_overwritten(
    diagnostic_checkout: Path, tmp_path: Path,
) -> None:
    output = tmp_path / "previous-failure"
    output.mkdir()
    report = output / "report.json"
    report.write_text("original failure\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        native_repro.main(_args(diagnostic_checkout, output))
    assert error.value.code == 2
    assert report.read_text() == "original failure\n"


def test_missing_debugger_fails_before_creating_output(
    diagnostic_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_repro.shutil, "which", lambda _: None)
    output = tmp_path / "no-debugger"
    with pytest.raises(SystemExit) as error:
        native_repro.main([*_args(diagnostic_checkout, output), "--gdb"])
    assert error.value.code == 2 and not output.exists()


def test_missing_artifact_fails_before_creating_output(
    diagnostic_checkout: Path, tmp_path: Path,
) -> None:
    output = tmp_path / "missing-artifact"
    with pytest.raises(SystemExit) as error:
        native_repro.main([
            *_args(diagnostic_checkout, output),
            "--artifact", str(tmp_path / "absent-provider.so"),
        ])
    assert error.value.code == 2 and not output.exists()


def test_dirty_source_records_patch_and_untracked_python_hashes(
    diagnostic_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    Path("uv.lock").write_text("modified lock identity\n", encoding="utf-8")
    Path("untracked.py").write_text("# untracked source\n", encoding="utf-8")
    monkeypatch.setattr(native_repro, "_pytest_command", lambda *_: [
        sys.executable, "-c", "pass",
    ])
    output = tmp_path / "dirty"
    assert native_repro.main(_args(diagnostic_checkout, output)) == 0
    source = json.loads((output / "report.json").read_text())["source"]
    assert source["dirty"] is True
    assert source["reproducibility"] == "dirty-not-fully-reproducible"
    patch = subprocess.check_output([
        "git", "diff", "HEAD", "--binary", "--no-ext-diff", "--no-textconv",
    ])
    assert source["tracked_diff_sha256"] == hashlib.sha256(patch).hexdigest()
    assert source["untracked_python"] == [{
        "path": "untracked.py",
        "sha256": hashlib.sha256(Path("untracked.py").read_bytes()).hexdigest(),
    }]
