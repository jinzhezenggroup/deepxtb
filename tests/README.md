# DeepXTB test surfaces

The suite separates portable Python evidence from native xTBloom integration.
An ordinary test run skips unavailable native capabilities; skipped native tests
are never reported as native passes.

## Portable core

Portable tests use the `portable` marker. `tests/test_core.py` exercises the
Python/model/training core without a private xTBloom shared library or CUDA
device; the marked fake/public adapter and capability-configuration tests cover
the test harness without native dependencies.

```bash
pytest tests -m portable -q -rs
```

## Native integration

Native tests are marked by capability:

- `native_cpu` requires the explicitly selected CPU xTBloom research library;
- `native_cuda` requires the explicitly selected CUDA xTBloom research library
  and a CUDA-capable PyTorch runtime;
- `native_cpu_cuda` requires the CPU xTBloom library and a CUDA-capable PyTorch
  runtime for CUDA NN / CPU SCC tests. GPU-only descriptor identity tests use
  the same runtime fixture without loading a native library.

The canonical ENV01 settings are:

```bash
export DEEPXTB_XTBLOOM_LIBRARY=/path/to/cpu/libxtbloom.so
export DEEPXTB_XTBLOOM_CUDA_LIBRARY=/path/to/cuda/libxtbloom.so
```

Equivalent pytest options select the path. Conflicting option and environment
values fail closed instead of guessing:

```bash
pytest -m native_cpu --native-library /path/to/cpu/libxtbloom.so
pytest -m native_cuda --native-cuda-library /path/to/cuda/libxtbloom.so
pytest -m native_cpu_cuda --native-library /path/to/cpu/libxtbloom.so
```

Without a configured, existing library, marked tests skip with an explicit
reason. Add `--require-native` to make an acceptance run fail instead:

```bash
pytest -m native_cpu --require-native --native-library /path/to/cpu/libxtbloom.so
pytest -m native_cuda --require-native --native-cuda-library /path/to/cuda/libxtbloom.so
pytest -m native_cpu_cuda --require-native --native-library /path/to/cpu/libxtbloom.so
```

The test fixture passes the selected path to `NativeSCCBridge`; it does not
guess a developer checkout or silently substitute `ToyBackend`. The production
dependency doctor/discovery contract remains owned by issue #62. CUDA
availability or compile-only evidence is not CUDA runtime validation.

During collection, tests without a `native_cpu`, `native_cuda`, or
`native_cpu_cuda` marker are classified as portable. This includes later
bundle, manifest, descriptor, ownership, and training regressions, so adding a
new Python-only test module does not silently remove it from the CI gate.
Tests that need native support must declare the appropriate native marker and
use the capability fixture.

A reproducible positive/negative gate sequence, pinned supported-library
identity, and the recorded CPU acceptance results are in
[Portable and native CPU test acceptance](../docs/native-test-acceptance.md).

For intermittent native process failures, `python -m deepxtb.native_repro`
repeats the ragged fixture or the native CPU selection in separate required-native
processes and preserves signals, timeouts and logs. See
[the runtime diagnostic guide](../docs/native-runtime-diagnostics.md). The native
environment-growth regression also checks that the process exits normally,
including teardown; a finite SCC scalar alone does not pass that gate.

Issue #116 energy gates are `test_smooth_gpu.py`, `test_mixed_ao_gpu.py` and
`test_gpu_train_cli.py`. Run them in a GPU allocation with
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `--require-native` and the supported CPU
library. Missing CUDA must fail the required invocation. Their numerical and
training scope is recorded in [GPU energy validation](../docs/gpu-energy-validation.md).
