# Portable and native CPU test acceptance

Issue #63 separates test eligibility from scientific capability. The existing
portable CI and native fixtures already implement this separation; this record
completes their explicit supported-library handoff. Recheck test counts when
using a newer source revision.

## Reproduce the gates

Prepare the project's locked development environment first. For a real installed
package check, use a dedicated environment with a normal, non-editable install:

```bash
uv sync --locked --extra dev --python 3.11 --no-editable
```

Run the following in the prepared environment, on an allocated compute node
where the local execution policy requires one. Do not install dependencies in
the test job. Portable tests intentionally exercise library-selection failures,
so clear native-library environment variables before running them:

```bash
unset DEEPXTB_XTBLOOM_LIBRARY DEEPXTB_XTBLOOM_CUDA_LIBRARY XTBLOOM_LIBRARY
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-sync ruff check deepxtb tests
uv run --locked --no-sync pytest tests -m portable -q -rs

venv=$(uv run --locked --no-sync python -c 'import sys; print(sys.prefix)')
(
  cd "${TMPDIR:-/tmp}"
  "$venv/bin/python" -I -c \
    'from pathlib import Path; import deepxtb, sys; p=Path(deepxtb.__file__).resolve(); print(p); assert p.is_relative_to(Path(sys.prefix).resolve()); assert "site-packages" in p.parts'
)
```

A nonexistent library must skip in ordinary development and fail in explicit
acceptance mode. This negative gate tests the real marked native test, not a
successful toy backend:

```bash
missing="${TMPDIR:-/tmp}/deepxtb-intentionally-missing-libxtbloom.so"
test ! -e "$missing"
uv run --locked --no-sync pytest \
  tests/test_backend.py::test_cpu_zero_model_reproduces_same_library_baseline \
  --native-library "$missing" -q -rs

set +e
uv run --locked --no-sync pytest \
  tests/test_backend.py::test_cpu_zero_model_reproduces_same_library_baseline \
  --require-native --native-library "$missing" -q -rs
missing_status=$?
set -e
test "$missing_status" -eq 1
```

Build the supported CPU library using the pinned
[CPU reference recipe](native-cpu-reference.md). Using that recipe's `library`
and `header` variables, run the positive gate separately:

```bash
uv run --locked --no-sync python -m deepxtb.native_doctor \
  --kind cpu --library "$library" --header "$header" --json
uv run --locked --no-sync pytest tests -m native_cpu \
  --require-native --native-library "$library" -q -rP
```

The doctor checks loading and ABI compatibility; only the final pytest command
executes the native SCC cases. Optional CUDA symbols in a CPU library do not
establish CUDA runtime support.

## Recorded acceptance: 2026-11-26

Source: `1521875be63e3d20a3f145d8ae8fb1b846c04979`.
The source was exported without independent remote edits into a dedicated WIP
snapshot, explicitly marked dirty/non-reproducible under the local WIP policy.
Environment preparation (Slurm job 2013) and tests (job 2014) ran in separate
bounded allocations on Linux x86-64 host `node4`. The fresh environment used
`uv sync --locked --extra dev --python 3.11 --no-editable --offline`.

Runtime identities: uv 0.12.13, Python 3.11.16, PyTorch 2.14.0+cu130, NumPy 2.4.6,
pytest 9.1.1. CUDA devices were hidden and PyTorch reported CUDA unavailable.
The installed-package check imported from the dedicated environment's
`site-packages`, outside the checkout and with isolated Python mode.
The public [main CI run](https://github.com/jinzhezenggroup/deepxtb/actions/runs/45762090845)
for the same source also passed its portable and installed-package gates.

Dependency identities:

| Item | Identity |
| --- | --- |
| Published xTBloom source | `2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`, v0.2.3, CPU build |
| Native header SHA-256 | `efa572b47ef0a5bcec797dd48d0845f70c2c23bfccba826d63115b46c4eabca0` |
| Native library SHA-256 | `aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73` |
| Lockfile Git-blob SHA-256 | `28a43c477e56a98670ecda73760432d6a2ff04ad622813b313adf13ee36b275e` |
| Exported CRLF lockfile SHA-256 | `2d118f623e427e223787f3250add3e6f84c8ef244852ddf93de97261c76f47cc` |

The two lockfile byte identities differ only through the checkout's Git newline
conversion; the exported file cleans to the exact tracked Git blob. The native
source archive's `node:` field and the header/library hashes were verified.

| Gate | Observed result |
| --- | --- |
| Ruff | PASS, all checks passed |
| Portable tests without native paths or CUDA runtime | PASS, 156 passed, 35 deselected |
| Installed-package import outside the checkout | PASS |
| Ordinary missing-library invocation | SKIP, 1 skipped with explicit nonexistent-library reason, exit 0 |
| Required missing-library invocation | PASS negative gate: 1 setup error, exit 1 as required |
| Supported-library doctor | PASS, ABI v1 checks valid, no missing required symbols |
| Supported-library native CPU tests | PASS, 32 passed, 159 deselected, no native skips, exit 0 |
| Optional pre-commit | UNAVAILABLE in the prepared environment |
| Slurm accounting | UNAVAILABLE, accounting storage disabled; captured job exit 0 |

The missing-library invocation's setup error is intentional and is preserved as
negative evidence. The ordinary skip and deselected native cases are not native
passes. Full native CUDA, hybrid CUDA-model tests, DPA4, periodic systems and
chemical accuracy are NOT RUN by this CPU QA acceptance. Numerical test results
remain scoped to their individual fixtures and do not certify a broader domain.

The real zero-model gate returned exactly matching H₂ energies:
`-0.9820171395651587 Hartree`, difference `0 Hartree`, callback SCC iterations
`4`. Its declared configuration is nonperiodic GFN2-xTB, neutral singlet H₂ at
1.4 bohr, zero electronic temperature, CPU FP64, one native thread, a zeroed
radial/native-shell spectrum model, 250 SCC iterations maximum, charge tolerance
`1e-8` and energy tolerance `1e-10 Hartree`. This is same-library baseline
agreement, not an independent chemical-accuracy oracle.
