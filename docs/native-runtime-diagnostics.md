# Native CPU runtime failures

A successful ABI doctor checks loading and initializer layouts. It does not
certify SCC runtime safety, provider isolation, or numerical derivatives. The
supported CPU reference is the pinned [OpenBLAS build](native-cpu-reference.md).
Other provider/build/runtime combinations require their own acceptance.

## Known incompatible build: issue #114

DeepXTB rejects the exact library SHA-256
`9628d0bd097f62e9696f51f5a549ec7f33ae9191a59dd390aa0116363bb1b2cf`
before loading it, regardless of its filename or requested backend. This
CPU/MKL research build passed the old initializer checks but produced real
SIGSEGV failures. The doctor returns `usable=false` and a
`compatibility_error` with the hash, issue and replacement build recipe;
symbol/ABI probes are **NOT RUN** for this rejected binary. Bridge construction
raises `NativeLibraryError` before creating a context or computing SCC.

This is a conservative restriction on one demonstrated incompatible build,
not a ban on MKL or on every build of the pinned xTBloom source. An unlisted
hash is not a safety certificate. Replacing a companion shim while retaining
the same main-library hash does not remove this restriction: a repaired
build needs an explicit dependency identity and renewed runtime acceptance.
There is no flag to bypass this gate in production calls.

The investigation, commands and negative results are recorded in
[issue #114](https://github.com/jinzhezenggroup/deepxtb/issues/114). It compares
published DeepXTB main `91cc8d4d25e2dbbbe5ea04b77720d1efb2b2a0c5` with the
original failing revision `90ec5d311879a6044081373499ac23df6307ca37`.
The dependency source is published xTBloom
`2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`, with public header SHA-256
`efa572b47ef0a5bcec797dd48d0845f70c2c23bfccba826d63115b46c4eabca0`.
No sibling worktree was patched or published.

## Repeat a native gate without losing a crash

Run from the root of the Git checkout being tested, in its prepared locked
development environment and on an allocated compute node where required.
Select the library and any provider dependencies explicitly. Existing library
environment variables must agree with `--library`; the diagnostic preserves
the environment rather than silently changing backend settings.

```bash
uv run --locked --no-sync python -m deepxtb.native_repro \
  --library "$CPU_LIBRARY" --output "$NEW_RESULTS_DIR" \
  --selection ragged --repeat 5 --timeout 60
```

`ragged` selects the original H2/H3 regression from #114. To include test-order
and environment-lifecycle effects, use `--selection native_cpu`. Every attempt
runs a fresh `python -m pytest ... --require-native` process. The diagnostic
stops at the first nonzero exit, signal or timeout, retains separate stdout
and stderr plus each attempt's JUnit XML, and atomically updates `report.json`
before and after each attempt. A zero exit is accepted only when pytest's
JUnit statistics verify at least one passed test call and no skipped, failed
or errored tests. Both selections enforce the `native_cpu` marker; the ragged
selection additionally requires its exact requested testcase to have passed,
so deselecting it and adding unrelated passing tests cannot replace the gate.
The command fixes a dedicated `deepxtb_native_repro` JUnit prefix to identify
that testcase unambiguously and fixes pytest's `--rootdir` to the Git checkout
root. These report/selection settings override configured JUnit prefixes or
root directories without changing scientific settings or the environment.
Collection-only, setup-only, all-skipped runs and missing or
malformed execution evidence are failures, including when options come from
`PYTEST_ADDOPTS` or project configuration. The report retains the counts and
validation error for each attempt; they cannot override a signal or timeout.
It refuses an existing output directory. A timeout kills the child's process
group, including a debugger inferior. `PASS` means the requested bounded pytest
calls passed and their processes exited normally; it does not establish
general native safety.

The report records source SHA/status, lockfile hash, tracked-diff hash,
untracked Python hashes, Python/package versions, library identity, exact
command and a named environment allowlist. Dirty source is explicitly marked
`dirty-not-fully-reproducible`; preserve its binary patch separately. Use a
clean commit for reproducible acceptance. Add repeatable `--artifact PATH`
options for the published header, retained build manifest, companion shim and
provider libraries. These options hash files and do not copy private binaries.

For native backtraces, add `--gdb`. GDB must be installed separately; the tool
does not install dependencies. It ignores GDB startup files, keeps ASLR enabled,
sets only the debugger child's locale to `C`, preserves its command file and
uses `--return-child-result`. A stopped signal is a failed diagnostic, not proof
that an untraced process necessarily crashes. At a live stop it records all
threads, library mappings, the PC instructions and registers. Compare with an
ordinary child process and preserve the original failure as separate evidence.
The relevant native fixture retains its physical settings and scientific gates;
this tool changes neither tolerances nor representations.

## Investigation and acceptance: 2026-11-26

The fault was localized to process-environment lifetime in the isolated MKL
namespace. GDB stopped in its private glibc `getenv+0xad`: the instruction
`cmp (%r12),%bp` read address `0x1`. Process mappings located that PC in the
second libc, rather than in a Python callback. The same stop occurred with
ASLR enabled and disabled. Continuing the stop reached Python's fatal SIGSEGV
handler. The original failing process from #114 remains negative evidence.

A separate short probe recovered the **already loaded** MKL shim with
`dlmopen(namespace, shim, RTLD_NOLOAD | RTLD_NOW)` and inspected its `environ`
variable with `ctypes.c_void_p.in_dll`. Initially the host and private pointers
were equal. After adding 512 task-owned variables, the host pointer moved but
the private pointer retained the old address. The unmodified control exited
139; updating only that private pointer to the current host value in a second
isolated diagnostic process produced exit 0 (Slurm job 2073). This intervention
is evidence about the cause, not a shipped repair. The production adapter does
not modify private libc state, environment variables or provider libraries.

The committed regression primes host `setenv` storage before loading the
provider, verifies actual host `environ` relocation, reuses heap storage, then
requires repeated strict SCC, context destruction **and normal interpreter
exit**. Applied as a new-test WIP overlay to unguarded published main, it
reported **FAIL**: all three post-relocation energies were finite and the
completion marker was printed, but the child exited `-11` (job 2074). This
rejects the established failure, rather than merely asserting that the new
compatibility check rejects a library. The same gate passes with the supported
OpenBLAS library in the clean acceptance run.

Runtime: Linux x86-64, glibc 2.35, GDB 12.1, uv 0.12.13, Python 3.11.16,
PyTorch 2.14.0+cu130, NumPy 2.4.6, pytest 9.1.1. The retained native build
record identifies Release, GCC 11.4.0, CMake 3.31.8 and MKL 2026.1 LP64
sequential isolation. CPU ISA was `baseline`; native, OpenBLAS and MKL thread
counts were 1. The root-cause probes used short isolated WIP processes, not a
formal benchmark. Initial archive-based snapshots had CRLF lockfile bytes
`2d118f623e427e223787f3250add3e6f84c8ef244852ddf93de97261c76f47cc`;
the clean Git checkout used the LF blob hash below. No dependency was changed.

Additional dependency fingerprints verified during investigation:

| Item | SHA-256 |
| --- | --- |
| External-energy header | `42c622ffead6f5c824f3f74de82deea4aa43481bb7befe06c972abd3a089aeb5` |
| MKL LP64 shim | `c842c7c7da6dcab1f2d39ea062e69fe5841a79bc1196da871eb64512346079ff` |
| MKL pthread TSS bridge | `d4b609b878815fe954cd704d45ce36026ed2d716cc6721a4f8fb0574b2166e2c` |
| MKL core | `02c986a95630d00eeb5fac5f0248c9b0791ac110323c689afe2fc68f6af70c67` |
| MKL Intel LP64 | `9e1a2f6e8f6e5fc961813d524a0ff96476cab20a511493d654af3fed558f3177` |
| MKL sequential | `fc69f8f8bf8488bea479acf880b4214037445484cd998c930921d2a8eac874fa` |
| Supported OpenBLAS CPU library | `aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73` |
| Clean project lockfile | `28a43c477e56a98670ecda73760432d6a2ff04ad622813b313adf13ee36b275e` |

Formal acceptance used clean DeepXTB commit
`d0d5c71567d95ab896914b32f106b3dc6f7b05f0`. A Git bundle transferred that
exact WSL commit into a new detached checkout. Separate Slurm environment
preparation (2075) used `uv sync --locked --extra dev --python 3.11 --offline`.
Checks (2076) used 2 CPUs, 8 GiB, a five-minute limit and no GPU allocation;
CUDA devices were hidden. The captured exit was 0 and the checkout stayed clean.

| Gate / command in the prepared environment | Observed result |
| --- | --- |
| `ruff check deepxtb tests` | PASS |
| `python -m pytest tests/test_native_repro.py tests/test_native_library_config.py -q` | PASS, 21 passed |
| `python -m pytest tests -m portable -q -rs` | PASS, 279 passed, 42 deselected; six existing force-cost warnings |
| `python -m pytest tests -m native_cpu --require-native --native-library "$OPENBLAS_CPU_LIBRARY" -q -rs` | PASS, 38 passed, 283 deselected, no native skips |
| Actual rejected library: JSON doctor and bridge construction | PASS rejection contract: normal error, correct hash and compatibility reason, no SCC |
| `native_repro`, OpenBLAS ragged selection, three fresh ordinary children | PASS, all three |
| `native_repro --gdb`, OpenBLAS ragged selection | PASS, real native process exits normally |
| `native_repro`, rejected library, three requested repeats | FAIL retained as expected; stops after first child exits 1 |
| Real GDB child normal exit / injected SIGSEGV | PASS diagnostic contract: normal exit 0 versus stopped SIGSEGV / debugger exit 255 |
| Optional pre-commit | UNAVAILABLE, not installed |
| Slurm accounting | UNAVAILABLE, storage disabled; captured process/job exit used instead |

The environment regression uses zero-correction neutral singlet H2 at 1.4 bohr,
nonperiodic GFN2, CPU FP64, zero temperature, one native thread, native-shell
spectrum settings, SCC cap 250, charge tolerance `1e-8`, and energy tolerance
`1e-10 Hartree`. The unguarded failing control returned four energies of
`-0.9820171395651587 Hartree`, each converged in four iterations, before its
interpreter crashed. The supported reference passed the same energy-invariance
and normal-exit gate. The asserted energy invariance is
`1e-10 Hartree`; its runtime-lifecycle claim is not a new derivative or chemical
accuracy claim. CUDA, DPA4, alternative MKL builds and a repaired upstream
isolation runtime were **NOT RUN** by this acceptance.
