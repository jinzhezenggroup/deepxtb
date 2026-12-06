# Issue #136: bounded SCC initial-state performance audit

This audit uses the original 10,250-frame model and the frozen 11 small test
molecules, one geometry per molecule. The cohort is not the later size-balanced
40-molecule holdout in PR #141. All numbers below are from real, uninstrumented
xTBloom CPU FP64 solves on n4 Slurm compute allocations. No training or label
generation was started for this audit.

## Frozen inputs and timing contract

- Model training code: `843e8f970d8fe9855f6d00f77a823e833b3559ab`;
  selected bundle manifest SHA-256
  `3014e3eae1df8b55fc5a109b266ca5ec9bb7ce4f0182a0c10d3a20505bb48148`.
- Geometry manifest SHA-256
  `be26a3194638c29ce2618488c54796894effd9bbbee0d4f7c892293083780e37`;
  label manifest SHA-256
  `2e1c9c84bb937fce55318582415f5ca514d84a65fd8936242763bad11a7a6940`.
- xTBloom fork source
  `3554cc064baed8f63b84e94d22e2c69010fa6376`; header SHA-256
  `98118da7869b5fae97abf0917419728466e0a0a842bd5826aaa529f1dfcc7c87`;
  shared-library SHA-256
  `91f9bd1ef1c6d13153cb3cd60d2902cbc21828d8b25762159cc8e1b17a215410`.
- Same ordered bohr geometry, neutral singlet H/C/N/O GFN2-xTB, zero electronic
  temperature, internal energy in Hartree, modified Broyden with history 8 and
  damping 0.4, 500-iteration cap, charge tolerance `1e-10`, energy tolerance
  `1e-12 Hartree`. Exact resolved settings are in each protocol JSON.
- One pinned CPU core, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`,
  `XTBLOOM_CPU_ISA=baseline`, two warmups per route per frame and ten measured
  repeats. Routes are cyclically interleaved. Structures and model weights are
  loaded before timing. The clock starts after pre-attempt CUDA synchronization
  where relevant; the native stage includes bridge validation, fresh context
  creation and destruction, SCC and owned result availability. The online stage
  includes feature preparation, inference, transfer and state construction.
  Disk writing is outside timing. The complete path is measured directly; its
  median is not constructed by adding separately measured medians.
- The strict same-state gate is absolute energy difference at most `1e-9`
  Hartree and each reduced v1 state component at most `1e-8`, with zero relative
  tolerance. The exported reduced state is shell charges, atom dipoles and atom
  quadrupoles. AO-density and force equivalence are not established.

## Same-job four-route result

Job `2858`, DeepXTB `1316527d6a0549ee1c9ab8d9938aad51406b90ff`,
`uv.lock` SHA-256
`501441a9d081265723f0fdbfeabbca8d8ed515b55ff42da9cfb283911e4ff6b8`,
Python 3.11.16, PyTorch 2.14.0+cu130, NVIDIA GeForce RTX 5090. The earlier
one-repeat smoke was job `2857`. All 440 measured route attempts passed and all
330 comparisons against default reached the same reduced state and energy.

| Route | Prediction median (ms) | Native median (ms) | Full median (ms) | SCC iterations |
| --- | ---: | ---: | ---: | --- |
| Default | — | 5.912 | 5.912 | 17–22 |
| Precomputed model state | excluded | 5.739 | 5.739 | 16–20 |
| Online CUDA FP64 model state | 1.438 | 5.750 | 7.194 | 16–20 |
| Precomputed converged state, diagnostic only | excluded | 2.572 | 2.572 | 2 |

Precomputed model state was faster in 110/110 paired attempts, with median
paired native/full difference **−0.256 ms** and 1–3 fewer iterations. Online
CUDA was slower in 110/110, with median paired full difference **+1.220 ms**.
The precomputed route is a diagnostic upper bound for this model state; its
prediction cost must be paid in real use. The converged-state route is an oracle
diagnostic and cannot be used as a performance claim.

The per-frame medians below are in milliseconds. Each cell has ten raw repeats;
`summary.json` also records each frame's p05, p95 and IQR, and `attempts.jsonl`
contains every attempt, iteration count, first residual, energy and final state.

| Frame | Default | Precomputed model | Online CUDA | Converged oracle |
| --- | ---: | ---: | ---: | ---: |
| `c1ccco1-0` | 5.780 | 5.408 | 6.885 | 2.589 |
| `cc#cc-0` | 3.982 | 3.874 | 5.307 | 1.968 |
| `ccc(=o)c-0` | 5.912 | 5.739 | 7.194 | 2.572 |
| `cncc-0` | 4.801 | 4.652 | 6.108 | 2.457 |
| `cocc(=o)o-0` | 6.298 | 6.082 | 7.543 | 2.523 |
| `nc(=o)cc(=o)o-0` | 7.474 | 7.219 | 8.694 | 2.675 |
| `o1ccocc1-0` | 7.082 | 6.618 | 8.094 | 2.879 |
| `o=cn(c)c-0` | 5.615 | 5.451 | 6.906 | 2.414 |
| `o=cncc(=o)n-0` | 8.330 | 7.791 | 9.239 | 2.860 |
| `occ(=o)o-0` | 4.478 | 4.205 | 5.640 | 1.883 |
| `occnc=o-0` | 7.162 | 6.491 | 7.958 | 2.699 |

Raw files on n4: `/home/bywen/code/deepxtb-wip/20261206-issue136-performance/results/four-route-11x10/`.
SHA-256: `protocol.json` `6fd83285d9375b6242c7ace1e5a908390396c4fdaba0d0fd580c7778654acf7e`,
`attempts.jsonl` `a2c42f9e7aa536331f25dedad81ef9b440e470184b5ec234476fb9b84ffade0e`,
`comparisons.jsonl` `050f734ba3c18b9adcde0d8547b205f683d0fc685f733fb447a79435fee27747`,
`summary.json` `3ce2499e91e932ae4fb8165e01dd5ea26ec1da2c7831e4fcc67b8c7493cc2842`.
The exact argv and execution, provider and Slurm identities are in `protocol.json`.

## CPU inference and the bounded optimization

Separate CPU-only Slurm job `2866` measured 1,100 PyTorch CPU FP64 predictions
without SCC: median 0.797 ms. This is a different job from `2858` and is not
subtracted from it. In paired job `2868`, the CPU PyTorch route took 0.824 ms
for prediction, 5.728 ms for the native call and 6.554 ms end to end (medians).
Default was 5.893 ms; all 110 CPU online attempts were slower.

The small-molecule `predict_cpu_numpy` method evaluates the same frozen FP64
weights with NumPy while retaining the existing strict `GFN2SCCState`
validation. It is explicit and inference-only; training still uses PyTorch.
Focused random-model tests compare Torch and NumPy on original and rotated
geometries with `atol=1e-10, rtol=0`. It refuses training mode, non-CPU models,
non-FP64 weights and unsupported chemistry.

The uninstrumented, same-protocol CPU paired replay on the optimization
candidate was job `2874`, DeepXTB
`659d517b74b4ae9fa4c347ea2324b482633b76d7`. It used the same 11 frames,
settings, thread pinning, 2 warmups and 10 interleaved repeats per route.
Prediction, native and full medians were **0.593 / 5.732 / 6.331 ms**; default
native/full medians were **5.906 / 5.906 ms**. The median paired full difference
was **+0.343 ms**: 12/110 model attempts were faster, 98/110 slower. All
110/110 passed strict convergence and same-state gates, with 1–3 fewer SCC
iterations. Maximum observed energy and reduced-state differences were
`5.69e-14` Hartree and `2.69e-10`, respectively. The measured prediction
improvement did not establish end-to-end acceleration on this cohort.

The final committed runner replay used job `2886`, DeepXTB
`17202520768b31c630118631df8942f303f7d4cd`, after a one-repeat smoke
in job `2885`. It interleaved default, precomputed model, precomputed oracle,
CPU PyTorch online and CPU NumPy online routes in one allocation. All 550
measured attempts passed; 440/440 non-default comparisons passed. Default,
CPU PyTorch online and CPU NumPy online full-path medians were **5.910,
6.579 and 6.333 ms**. CPU NumPy prediction and native medians were **0.597
and 5.729 ms**. The paired NumPy full-path difference was **+0.334 ms**:
10/110 faster and 100/110 slower. CPU PyTorch was slower in 110/110 pairs.
NumPy again saved 1–3 SCC iterations; maximum observed energy and reduced-state
differences were `5.69e-14` Hartree and `2.69e-10`. This is the final
post-change performance result; the earlier job `2874` is a supporting
diagnostic.

Job `2886` raw files on n4:
`/home/bywen/code/deepxtb-wip/20261206-issue136-performance/results/final-cpu-routes-11x10/`.
SHA-256: `protocol.json` `c0783263085c047c742444db1d211e00730c70327d1ad6e5bee4ca68ea6e5c48`,
`attempts.jsonl` `dcd8a781d3f69aa389639068d2d352d3a2b53194bdb6becbd80371e8a1dc4a5c`,
`comparisons.jsonl` `97dc60be4b17df940c4e4286fab17d214eff618676b650306364648467b9ce34`,
`summary.json` `1439c70623cf817d2b898dc87823ed9d5baaab1760287a91bd06a7a10733e084`.
The `protocol.json` records the exact command and identity; `summary.json`
includes each frame's latency distribution.

Job `2874` exploratory raw JSON on n4:
`/home/bywen/code/deepxtb-wip/20261206-issue136-performance/results/cpu-numpy-paired-11x10.json`,
SHA-256 `798c6efa4452536edecf949c7ef05e863d1c2e866449bf5f42c8a6e0d8c0374e`.
Its diagnostic script is retained beside the checkout as
`cpu_numpy_pair_only.py`, SHA-256
`530df41fee356fa3444eb2c0a661d3d0c6a719aedcbe04b080f2381b9b4900be`.
The corresponding CPU PyTorch paired raw JSON from job `2868` has SHA-256
`a3eb144940e9b936b6e18c08e2f52d888553f59fcd43414f2cbbb31e6e31782c`.

## Injection path and limits

The pinned fork's `stage_scc_initial_state` copies the packed state into a
vector and checks finiteness and charge after descriptor validation. Its GFN2
geometry refresh initializes the SAD multipole state and then copies the
external state over the shell charge, dipole and quadrupole arrays before the
first Hamiltonian. Python also validates the geometry and allocates result
buffers. These are source observations, not isolated timing measurements.
Because the precomputed model state makes the native call faster on every
paired attempt, there is no measured injected-call regression that warrants a
fork change or native instrumentation in this slice. Per-iteration and
first-iteration runtimes remain unavailable; the ABI exposes only the first
residual and total iteration count. The 11 small molecules cannot establish
performance on larger molecules or new chemical classes.

## Reproduction and validation status

The committed runner is `tools/benchmark_issue136_four_routes.py`; Slurm
wrappers are `scripts/slurm/issue136-four-route.sbatch` and
`scripts/slurm/issue136-cpu-routes.sbatch`. Set `EXPERIMENT_ROOT`,
`CODE_CHECKOUT`, `LIBRARY`, `HEADER`, `OUTPUT`, `CODE_COMMIT` and `FORK_COMMIT`,
then submit from n4 with an existing output-log directory:

```bash
sbatch --output="$LOG_DIR/four-route-%j.out" \
  --error="$LOG_DIR/four-route-%j.err" \
  --export=ALL,EXPERIMENT_ROOT="$EXPERIMENT_ROOT",CODE_CHECKOUT="$CODE_CHECKOUT",LIBRARY="$LIBRARY",HEADER="$HEADER",OUTPUT="$OUTPUT",CODE_COMMIT="$CODE_COMMIT",FORK_COMMIT="$FORK_COMMIT" \
  "$CODE_CHECKOUT/scripts/slurm/issue136-four-route.sbatch"
```

Use `issue136-cpu-routes.sbatch` in the same command for the final CPU replay;
its wrapper adds `--cpu-only` and does not request a GPU. The exact job `2886`
environment was `EXPERIMENT_ROOT=/home/bywen/code/deepxtb-wip/20261206-issue136-training`,
`CODE_CHECKOUT=/home/bywen/code/deepxtb-wip/20261206-issue136-performance/checkout-numpy`,
`LIBRARY=/home/bywen/code/xtbloom-howhere7-build/3554cc0-shared-install/lib/libxtbloom.so`,
`HEADER=/home/bywen/code/xtbloom-howhere7/include/xtbloom/xtbloom.h`,
`OUTPUT=/home/bywen/code/deepxtb-wip/20261206-issue136-performance/results/final-cpu-routes-11x10`,
`CODE_COMMIT=17202520768b31c630118631df8942f303f7d4cd`, and
`FORK_COMMIT=3554cc064baed8f63b84e94d22e2c69010fa6376`.

The original geometry, labels, bundle and previous diagnostics are read only;
the wrapper refuses an existing output directory or dirty checkout. For the
CPU paired replay, job `2874` used a CPU-only `srun --partition=main
--nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:05:00` allocation,
the same pinned library and the retained diagnostic script above.

At `659d517b74b4ae9fa4c347ea2324b482633b76d7`, n4 job `2870` passed Ruff
and 15 focused Python tests; job `2878` passed repository Ruff and 18 focused
tests with the real required native CPU library. Its first full-suite attempt
failed six unrelated library-configuration fixture tests because the explicit
`DEEPXTB_XTBLOOM_LIBRARY` environment variable conflicted with their deliberate
missing-library overrides. After removing that environment variable, job
`2879` passed the full ordinary suite: **484 passed, 87 skipped**. The skipped
native/CUDA surfaces are not counted as passes.
At `17202520768b31c630118631df8942f303f7d4cd`, job `2884` passed Ruff
and 15 focused model and bundle tests; the full native and repository suites
were already run on the same model code before the runner-only commit.
