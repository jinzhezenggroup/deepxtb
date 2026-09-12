# DeepXTB test surfaces

The test suite currently contains two different kinds of evidence that should
not be conflated.

## Portable core

`tests/test_core.py` is the current clean-checkout CI surface. It exercises the
Python/model/training core without requiring a private xTBloom shared library or
CUDA device.

Run it with:

```bash
pytest tests/test_core.py -q
```

The repository CI also runs Ruff and verifies that the installed package can be
imported from outside the source checkout.

## Native integration

`tests/test_backend.py` contains both fake/public-adapter tests and research
native CPU/CUDA integration tests. At the current baseline, several native
tests still use developer-specific xTBloom library paths in collection-time
`skipif` conditions.

Therefore:

- a normal green core CI run is **not** native CPU validation;
- skipped native tests are **not** passes;
- CUDA compile/availability is **not** CUDA runtime evidence;
- an explicit native-acceptance mode must not be advertised until the
  hard-coded paths are replaced by centralized library discovery and the tests
  are marked by capability.

The remaining work is tracked by issue #63: introduce explicit `native_cpu` and
`native_cuda` markers, centralize library discovery through the supported ENV01
contract, and add require-native modes that fail when requested infrastructure
cannot execute.
