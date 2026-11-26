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

_PASSED_JUNIT = (
    '<testsuites><testsuite tests="1" errors="0" failures="0" skipped="0">'
    '<testcase classname="deepxtb_native_repro.tests.test_backend" '
    'name="test_scc_batch_step_combines_ragged_member_graphs"/>'
    '</testsuite></testsuites>'
)


def _protocol_child(program: str) -> list[str]:
    """Emit protocol evidence for a synthetic process-outcome fixture only."""

    return [
        sys.executable, "-c", "import sys; from pathlib import Path; "
        f"{program}; Path(sys.argv[-1]).write_text({_PASSED_JUNIT!r})",
    ]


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
    monkeypatch.setattr(native_repro, "_pytest_command", lambda *_: _protocol_child(
        "import os,sys; print(os.getpid()); print('stderr retained',file=sys.stderr)",
    ))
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
        assert attempt["pytest"]["counts"]["passed"] == 1
        assert attempt["pytest"]["error"] is None
        assert (output / attempt["junit_xml"]).read_text() == _PASSED_JUNIT
        pids.append((output / attempt["stdout"]).read_text().strip())
        assert "stderr retained" in (output / attempt["stderr"]).read_text()
    assert len(pids) == 2 and len(set(pids)) == 2
    assert not (output / "report.json.tmp").exists()
    assert not (output / "pytest.junit.xml").exists()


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
        "printf 'locale=%s/%s\\n' \"$LC_ALL\" \"$LANG\"\n"
        "for argument do last=$argument; done\n"
        f"printf '%s' '{_PASSED_JUNIT}' > \"$last\"\n",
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
    assert report["attempts"][0]["pytest"]["counts"]["passed"] == 1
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
    assert command[command.index("--args") + 1:] == [
        *native_repro._pytest_command(diagnostic_checkout, "ragged"),
        "--rootdir", str(Path.cwd()),
        "--junit-prefix", native_repro._JUNIT_PREFIX,
        "--junitxml", str(output / "pytest.junit.xml"),
    ]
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
    monkeypatch.setattr(native_repro, "_pytest_command", lambda *_: _protocol_child(
        "pass",
    ))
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


@pytest.fixture
def real_pytest_checkout(
    diagnostic_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Run real pytest in a tiny repository, without native/SCC claims."""

    Path("pytest.ini").write_text("[pytest]\n")
    Path("tests").mkdir()
    Path("tests/test_backend.py").write_text(
        "import pytest\npytestmark = pytest.mark.native_cpu\n"
        "def test_scc_batch_step_combines_ragged_member_graphs():\n"
        "    assert 2 + 2 == 4\n"
    )
    Path("conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--require-native', action='store_true')\n"
        "    parser.addoption('--native-library')\n"
        "def pytest_configure(config):\n"
        "    config.addinivalue_line('markers', 'native_cpu: protocol fixture')\n"
        "    config.addinivalue_line('markers', 'portable: protocol fixture')\n"
    )
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    return diagnostic_checkout


@pytest.mark.parametrize("prefix", [None, "diagnostic.prefix"])
def test_actual_pytest_passes_have_retained_call_evidence(
    real_pytest_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    prefix: str | None,
) -> None:
    if prefix:
        monkeypatch.setenv("PYTEST_ADDOPTS", f"--junit-prefix={prefix}")
    output = tmp_path / "actual-passes"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "PASS" and len(report["attempts"]) == 2
    for attempt in report["attempts"]:
        assert attempt["pytest"] == {
            "counts": {"tests": 1, "passed": 1, "errors": 0,
                       "failures": 0, "skipped": 0},
            "error": None,
        }
        xml = (output / attempt["junit_xml"]).read_text()
        assert 'classname="deepxtb_native_repro.tests.test_backend"' in xml
    if prefix:
        assert report["environment"]["PYTEST_ADDOPTS"] == f"--junit-prefix={prefix}"
    command = report["command"]
    assert command[command.index("--junit-prefix") + 1] == "deepxtb_native_repro"
    assert not (output / "pytest.junit.xml").exists()


@pytest.mark.parametrize("source", ["environment", "project"])
@pytest.mark.parametrize("option", ["--collect-only", "--co", "--setup-only"])
def test_nonexecution_modes_cannot_report_pass(
    real_pytest_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    source: str, option: str,
) -> None:
    if source == "environment":
        monkeypatch.setenv("PYTEST_ADDOPTS", option)
    else:
        import shlex

        Path("pytest.ini").write_text(f"[pytest]\naddopts = {option}\n")
        # rootdir does not select an ini file; the external library argument
        # can otherwise make pytest's initial config search miss this project.
        monkeypatch.setenv("PYTEST_ADDOPTS", shlex.join([
            "-c", str(Path("pytest.ini").resolve()),
        ]))
    output = tmp_path / "nonexecution"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    assert attempt["returncode"] == 0 and attempt["status"] == "FAIL"
    assert attempt["pytest"]["counts"]["tests"] == 0
    assert attempt["pytest"]["counts"]["passed"] == 0
    assert "no passed test calls" in attempt["pytest"]["error"]
    assert (output / attempt["junit_xml"]).is_file()


@pytest.mark.parametrize("include_pass", [False, True])
def test_skipped_pytest_calls_are_not_native_acceptance(
    real_pytest_checkout: Path, tmp_path: Path, include_pass: bool,
) -> None:
    Path("tests/test_backend.py").write_text(
        "import pytest\npytestmark = pytest.mark.native_cpu\n"
        "@pytest.mark.skip(reason='protocol fixture')\n"
        "def test_scc_batch_step_combines_ragged_member_graphs():\n    pass\n"
        + ("def test_passed():\n    assert True\n" if include_pass else "")
    )
    output = tmp_path / "skipped-calls"
    assert native_repro.main([
        *_args(real_pytest_checkout, output), "--selection", "native_cpu",
    ]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    assert attempt["returncode"] == 0
    assert attempt["pytest"]["counts"]["passed"] == int(include_pass)
    assert attempt["pytest"]["counts"]["skipped"] == 1
    assert "skipped tests" in attempt["pytest"]["error"]


@pytest.mark.parametrize("damage", ["missing", "malformed"])
def test_missing_or_malformed_junit_cannot_report_pass(
    real_pytest_checkout: Path, tmp_path: Path, damage: str,
) -> None:
    operation = "path.unlink()" if damage == "missing" else (
        "path.write_text('<truncated')"
    )
    Path("conftest.py").write_text(Path("conftest.py").read_text() + (
        "from pathlib import Path\n"
        "def pytest_unconfigure(config):\n"
        "    path = Path(config.getoption('xmlpath'))\n"
        f"    {operation}\n"
    ))
    output = tmp_path / "damaged-junit"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    assert attempt["returncode"] == 0 and attempt["status"] == "FAIL"
    assert attempt["pytest"]["error"]
    assert (output / attempt["junit_xml"]).exists() == (damage == "malformed")


@pytest.mark.parametrize("replacement_marker", ["portable", "native_cpu"])
def test_deselected_ragged_target_cannot_be_replaced_by_another_pass(
    real_pytest_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    replacement_marker: str,
) -> None:
    Path("tests/test_replacement.py").write_text(
        "import pytest\n"
        f"@pytest.mark.{replacement_marker}\n"
        "def test_replacement():\n    assert True\n"
    )
    monkeypatch.setenv(
        "PYTEST_ADDOPTS",
        f"--deselect={native_repro._RAGGED_TEST} tests/test_replacement.py",
    )
    output = tmp_path / "replacement"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    attempt = report["attempts"][0]
    if replacement_marker == "native_cpu":
        assert attempt["returncode"] == 0
        assert attempt["pytest"]["counts"]["passed"] == 1
        assert "requested native test did not pass" in attempt["pytest"]["error"]
    else:
        assert attempt["returncode"] != 0
        assert attempt["pytest"]["counts"]["passed"] == 0


def test_environment_marker_cannot_replace_native_selection(
    real_pytest_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "-m portable")
    output = tmp_path / "marker-selection"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["environment"]["PYTEST_ADDOPTS"] == "-m portable"
    command = report["command"]
    selector = command.index("-m", command.index("pytest") + 1)
    assert command[selector + 1] == "native_cpu"
    for attempt in report["attempts"]:
        assert attempt["status"] == "PASS"
        assert attempt["pytest"]["counts"]["passed"] == 1


def test_same_named_ragged_case_in_another_module_cannot_replace_target(
    real_pytest_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested = Path("nested/tests")
    nested.mkdir(parents=True)
    (nested / "test_backend.py").write_text(
        "import pytest\npytestmark = pytest.mark.native_cpu\n"
        "def test_scc_batch_step_combines_ragged_member_graphs():\n"
        "    assert True\n"
    )
    monkeypatch.setenv(
        "PYTEST_ADDOPTS",
        f"--deselect={native_repro._RAGGED_TEST} --import-mode=importlib "
        "nested/tests/test_backend.py",
    )
    output = tmp_path / "same-name-replacement"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 1
    report = json.loads((output / "report.json").read_text())
    attempt = report["attempts"][0]
    assert report["status"] == "FAIL" and len(report["attempts"]) == 1
    assert attempt["returncode"] == 0
    assert attempt["pytest"]["counts"]["passed"] == 1
    assert "requested native test did not pass" in attempt["pytest"]["error"]


def test_environment_rootdir_cannot_hide_the_requested_native_case(
    real_pytest_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    Path("tests/test_backend.py").write_text(
        "from pathlib import Path\nimport pytest\n"
        "pytestmark = pytest.mark.native_cpu\n"
        "def test_scc_batch_step_combines_ragged_member_graphs():\n"
        "    Path('requested-sentinel').write_text('requested case executed')\n"
    )
    nested = Path("nested/tests")
    nested.mkdir(parents=True)
    (nested / "test_backend.py").write_text(
        "import pytest\npytestmark = pytest.mark.native_cpu\n"
        "def test_scc_batch_step_combines_ragged_member_graphs():\n"
        "    assert True\n"
    )
    monkeypatch.setenv(
        "PYTEST_ADDOPTS", "--rootdir=nested --import-mode=importlib "
        "--deselect=::test_scc_batch_step_combines_ragged_member_graphs "
        "nested/tests/test_backend.py",
    )
    output = tmp_path / "altered-rootdir"
    assert native_repro.main(_args(real_pytest_checkout, output)) == 0
    report = json.loads((output / "report.json").read_text())
    command = report["command"]
    assert command[command.index("--rootdir") + 1] == str(Path.cwd())
    assert Path("requested-sentinel").read_text() == "requested case executed"
    assert report["status"] == "PASS" and len(report["attempts"]) == 2
    for attempt in report["attempts"]:
        assert attempt["status"] == "PASS"
        assert attempt["pytest"]["counts"]["passed"] == 2
