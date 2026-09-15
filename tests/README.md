# DeepXTB test surfaces

The suite separates portable Python evidence from native xTBloom integration.
An ordinary test run skips unavailable native capabilities; skipped native tests
are never reported as native passes.

## Portable core

`tests/test_core.py` exercises the Python/model/training core without a private
xTBloom shared library or CUDA device. The CI job also runs the fake/public
adapter tests in `tests/test_backend.py`, so a clean checkout checks both
portable modules and the native-test skip boundary.

```bash
pytest tests/test_core.py tests/test_backend.py -q -rs
```

## Native integration

Native tests are marked by capability:

- `native_cpu` requires the explicitly selected CPU xTBloom research library;
- `native_cuda` requires the explicitly selected CUDA xTBloom research library
  and a CUDA-capable PyTorch runtime.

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
```

Without a configured, existing library, marked tests skip with an explicit
reason. Add `--require-native` to make an acceptance run fail instead:

```bash
pytest -m native_cpu --require-native --native-library /path/to/cpu/libxtbloom.so
pytest -m native_cuda --require-native --native-cuda-library /path/to/cuda/libxtbloom.so
```

The test fixture passes the selected path to `NativeSCCBridge`; it does not
guess a developer checkout or silently substitute `ToyBackend`. The production
dependency doctor/discovery contract remains owned by issue #62. CUDA
availability or compile-only evidence is not CUDA runtime validation.
