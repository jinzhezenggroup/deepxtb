"""Native runtime acceptance after ordinary process-environment relocation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_CHILD_SCRIPT = r"""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from deepxtb import DeepXTBDPA4Model, NativeSCCBridge, StructureInput

if os.name == "posix":
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

library = Path(sys.argv[1]).resolve()
# Ensure setenv owns a heap vector before the provider borrows environ. An
# untouched exec-time stack vector could remain readable after its first copy.
prefix = f"DEEPXTB_ISSUE114_{os.getpid()}_"
os.environ[f"{prefix}bootstrap"] = "before-native-provider-load"
host_environ = ctypes.c_void_p.in_dll(ctypes.CDLL(None), "environ")
structure = StructureInput(
    np.array([1, 1]),
    np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    charge=0.0,
    multiplicity=1,
)
model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
with torch.no_grad():
    for parameter in model.parameters():
        parameter.zero_()
print(json.dumps({
    "library": str(library),
    "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    "configuration": "H2, 1.4 bohr, Q=0, M=1, nonperiodic GFN2, T=0, CPU FP64",
}), flush=True)
bridge = NativeSCCBridge(
    model, library_path=library, native_backend="cpu", cpu_threads=1,
    electronic_temperature=0.0, max_scc_iterations=250,
    charge_tolerance=1e-8, energy_tolerance=1e-10,
    projection_mode="native-shell",
)
try:
    warmup = bridge.baseline_singlepoint(structure)
    assert np.isfinite(warmup.energy)
    assert warmup.metadata["scc_converged"] is True
    print(json.dumps({
        "phase": "warmup", "energy_hartree": warmup.energy,
        "metadata": warmup.metadata,
    }, sort_keys=True), flush=True)

    # setenv may relocate its pointer array. A native runtime must not retain
    # borrowed pointers into that old storage across ordinary environment edits.
    initial_environment_count = len(os.environ)
    before_environment = host_environ.value
    for index in range(512):
        key = f"{prefix}{index}"
        assert key not in os.environ
        os.environ[key] = f"task-owned-environment-value-{index}"
    after_environment = host_environ.value
    assert after_environment != before_environment, "environment did not relocate"
    # Own every buffer; exercise allocator reuse without touching native data.
    # Keep them alive through the subsequent solves and context destruction.
    pointer_size = ctypes.sizeof(ctypes.c_void_p)
    heap_buffers = [
        ctypes.create_string_buffer(
            b"\xa5" * ((initial_environment_count + offset + 1) * pointer_size)
        )
        for offset in range(513)
    ]
    print(json.dumps({
        "phase": "environment-relocated", "variables_added": 512,
        "before_environ": before_environment, "after_environ": after_environment,
        "heap_buffers": len(heap_buffers),
        "heap_bytes": sum(ctypes.sizeof(value) for value in heap_buffers),
    }), flush=True)
    for index in range(3):
        result = bridge.baseline_singlepoint(structure)
        print(json.dumps({
            "phase": "after-relocation", "repeat": index + 1,
            "energy_hartree": result.energy, "metadata": result.metadata,
        }, sort_keys=True), flush=True)
        assert np.isfinite(result.energy)
        assert result.metadata["scc_converged"] is True
        assert abs(result.energy - warmup.energy) <= 1e-10
finally:
    bridge.close()
print("ENVIRONMENT_RELOCATION_SCC_COMPLETED", flush=True)
"""


@pytest.mark.native_cpu
def test_cpu_scc_survives_environment_relocation_and_shutdown(
    native_cpu_library: Path,
) -> None:
    """Finite SCC results count only if context and interpreter teardown succeed."""

    root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            [sys.executable, "-u", "-c", _CHILD_SCRIPT, str(native_cpu_library)],
            cwd=root, capture_output=True, text=True, timeout=40, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            "native environment-relocation child timed out after 40 seconds\n"
            f"stdout:\n{exc.stdout!r}\nstderr:\n{exc.stderr!r}"
        )
    assert result.returncode == 0, (
        f"native child exited {result.returncode}; finite energies before a crash "
        "or a rejected library are not native acceptance\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert "ENVIRONMENT_RELOCATION_SCC_COMPLETED" in result.stdout, (
        f"child did not complete real SCC and close its context\n{result.stdout}"
    )
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
