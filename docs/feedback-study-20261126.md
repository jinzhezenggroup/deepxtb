# Fixed-budget CPU feedback smoke study, 2026-11-26

The experiment implemented for #96 completed all declared routes and seeds,
but does not resolve a feedback benefit. The mean frozen/self-consistent MAE
difference is approximately `6.60e-12 Hartree`, below the configured
`1e-10 Hartree` SCC energy stopping criterion. That criterion is not a rigorous
energy-error bound, and the molecule-group bootstrap excludes native numerical
uncertainty. Its positive interval must not be read as significant physical
improvement. There are only two held-out molecule groups and three seeds.

This is explicitly a **dirty/non-reproducible WIP smoke study** under the local
execution policy, rather than a formal clean-commit research reproduction.
The source manifests and archived predictions identify its exact bytes. At
that point a formal clean-commit run was NOT RUN; the later reproduction is
recorded below and preserves the original WIP identities. No hyperparameter,
tolerance, seed or split
was changed after observing these results; the native experiment was not
repeated to improve its errors.

## Protocol and observed errors

The unchanged 32-frame SPICE DES monomer subset uses 16 train, eight validation
and eight test frames. Whole molecule groups are disjoint. Models train
independently for two epochs, batch four, Adam learning rate `1e-4`, with seeds
`20261126`, `20261127`, `20261128`, and validation-only model selection. All
routes apply the same initial training-only element calibration once and keep
it fixed. The geometry-only model has 777 trainable parameters; frozen and
self-consistent models each have 993. All contain 1002 serialized parameters.

Mean common-success errors across the declared seeds, in Hartree:

| Route | Total MAE | Total RMSE | Per-atom MAE | Relative-conformer MAE |
| --- | ---: | ---: | ---: | ---: |
| Raw same-library xTB | 133.952759506 | 134.310238365 | 18.332528535 | 0.000833515285 |
| Initial calibrated baseline | 0.007372428434 | 0.007435176003 | 0.001035857429 | 0.000833515285 |
| Geometry-only | 0.012451793588 | 0.013113195412 | 0.001824005022 | 0.000833555619 |
| Frozen uncorrected-density | 0.012725277601 | 0.013286987925 | 0.001849357453 | 0.000833607121 |
| Self-consistent | 0.012725277594 | 0.013286987919 | 0.001849357452 | 0.000833607122 |

The raw total-energy zero differs greatly from the DFT reference; elemental
calibration accounts for most of that difference. These short learned models
do not improve the mean total-energy error over calibration. Relative energies
use the same lowest-reference conformer as anchor within each molecule.

Seed-level total-energy MAE, in Hartree:

| Seed | Geometry-only | Frozen | Self-consistent |
| --- | ---: | ---: | ---: |
| 20261126 | 0.020698389735 | 0.021112071919 | 0.021112071906 |
| 20261127 | 0.009577319072 | 0.009650825832 | 0.009650825825 |
| 20261128 | 0.007079671956 | 0.007412935052 | 0.007412935052 |

All routes have complete eight-frame coverage for all seeds, with no failed
SCC predictions. Seed standard deviations of MAE are approximately
`0.00725`, `0.00735`, `0.00735 Hartree`, respectively. The paired group-bootstrap
interval for frozen minus self-consistent MAE is
`[5.120644649044455e-12, 8.074133954020605e-12] Hartree`. It resamples molecule
groups, not correlated conformers, and remains exploratory for two groups.

The supported conclusion is **insufficient evidence for feedback benefit at
this fixed training budget and numerical resolution**. This does not establish
equivalence, chemical universality, novelty or broad model accuracy. A larger
preselected molecular study and independently justified convergence evidence
would be needed for a more precise effectiveness claim; that is not achieved
by retuning this held-out smoke set.

## Execution and identities

Slurm job `2040` ran on `node4`, CPU FP64, two allocated CPUs, 4 GiB memory,
five-minute hard limit and 270-second application timeout. Runtime was
Python 3.11.16, PyTorch 2.14.0+cu130, NumPy 2.4.6 and uv 0.12.13, with one
PyTorch/native/OpenBLAS thread. No CUDA computation was requested.

Physics/model settings: nonperiodic GFN2-xTB, neutral singlets, zero electronic
temperature/internal energy, bohr/Hartree, radial 16 channels plus condition
features (geometry width 19), cutoff 8 bohr, hidden width eight, output scale
0.01, smooth V2 charge orders `[1,2,3,4]`, even spin powers `[2,4,6,8]`, scale
four, active-AO native-shell projection width four. SCC cap 500 iterations,
charge tolerance `1e-8` and energy tolerance `1e-10 Hartree`. Reference labels
are the frozen #70 DFT total energies, not formation energies.

| Identity | Value |
| --- | --- |
| WIP source base | `fbdf8342429344c445cc80d8f673b096aff1b8bb` |
| Experiment runner SHA-256 | `9c8d65866a50d2c446da70f6cff04133741971e529e4bafa17340a166950c424` |
| Runner Git blob available in | `8953a36835905283d29e2406a354e8314e2ed7e1` |
| Resolved protocol hash | `db0ca0a3e81bcd6e1dc5d61783549cbd889f4c1752b76f36684d2205d9bfa9ee` |
| Dataset hash | `294a3df7e8acfcfcfd6b69178d3511f456412dfdc310bb9acd634cfa6bca5f71` |
| Native published source | `2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3` |
| Native library SHA-256 | `aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73` |
| Native header SHA-256 | `efa572b47ef0a5bcec797dd48d0845f70c2c23bfccba826d63115b46c4eabca0` |
| uv.lock Git-blob SHA-256 | `28a43c477e56a98670ecda73760432d6a2ff04ad622813b313adf13ee36b275e` |
| Original report SHA-256 | `75359b6b58be2c93837b5c30186d774063a587f1bcb0be3d935dcf79ec744c26` |

The command sequence is documented in [the runner guide](feedback-experiment.md).
Nine independent-process reloads reproduced all 72 saved energy/status rows
exactly; maximum absolute energy difference was zero. Separate-process offline
evaluation reproduced the complete original report JSON. Slurm `2041` only
aggregated saved JSON metrics and did not rerun native SCC.

The experiment used 608 native SCC solves and 7676 iterations, including eight
independent baseline solves and excluding the separate reload-verification
replays. Summed three-seed route wall times were approximately geometry 4.37 s,
frozen 3.29 s and self-consistent 18.73 s. These are feasibility observations,
not a performance benchmark.

The original artifacts retain the original source/protocol hashes. Later fixes
only expose exact snapshot solve counts to the force-aware trainer's shared
observer; they do not change energies, models, seeds or the study protocol.
Their integration checks are distinct from this immutable smoke record. The
captured exit code was zero. Slurm accounting and optional pre-commit are
UNAVAILABLE in the prepared environment. CUDA, DPA4, forces, finite-temperature
and periodic systems were NOT RUN by this study.

## Formal clean-commit reproduction

After publication authorization, the same fixed scientific protocol was run
from published commit `60354715587b0c51a25002c2f42d8300a444f1b2` in a dedicated
detached Git worktree. Every model run recorded that exact commit with
`dirty=false`. The original WIP records above remain unchanged. Review fixes
reject modified dataset bytes, inconsistent failed-run status, unfitted or
changed calibration, and invalid comparator heads; they do not change the
scientific seeds, split, model budget or numerical settings.

The dedicated non-editable environment was prepared in Slurm 2059 with:

```bash
uv sync --locked --extra dev --python 3.11 --no-editable --offline \
  --reinstall-package deepxtb
```

No dependencies were installed in the subsequent test or experiment jobs.
The canonical lock and pinned native-library hashes are the same as above.
Execution used Linux host `node4`, two allocated CPUs, 4 GiB memory, five-minute
Slurm limits, one native/PyTorch/OpenBLAS thread and no requested GPU.

- **PASS**, Slurm 2061: `ruff check deepxtb tests`; 260 portable tests with
  40 native deselected; 37 real native CPU tests with 263 other cases
  deselected, using `pytest tests -m native_cpu --require-native` and the
  explicitly selected pinned library. Captured exit 0.
- **PASS**, Slurm 2062: all 11 frozen-input cases, including three actual
  native CPU fixtures. Baseline, repeated-density and lifetime comparisons
  use `rel=0` / `rtol=0` with their unchanged absolute thresholds. Multi-step
  parameter differences retain errors approximately `1.93e-10`, `1.73e-11`,
  `1.01e-12`. Captured exit 0.
- **PASS**, Slurm 2063: three seeds, nine independently trained models and all
  72 held-out predictions, with full coverage and no failures. Nine separate
  reload processes reproduced all energies and statuses exactly, maximum
  absolute energy difference zero. Separate-process offline evaluation
  reproduced the complete new report JSON. Captured exit 0.

The source identity is intentionally different from the WIP protocol hash.
New immutable output identities:

| Identity | Value |
| --- | --- |
| Published clean source | `60354715587b0c51a25002c2f42d8300a444f1b2` |
| Formal resolved protocol hash | `73deed0738dfcf6534c26e0b8c969409166ec3158858dfa21d7718f92a04c6af` |
| Formal report SHA-256 | `b3b322a796ddff5eb1354f98b14e91294ac66e4599985a8dc662194ff0924a64` |
| Verification summary SHA-256 | `8961547dfe8abf5a6e62449ea4bdda72378d6c7e6efe4ac065e898473a8e97eb` |

All per-seed errors, baseline values, the paired group contrast and the
insufficient-evidence conclusion above were reproduced. The new report
explicitly includes failed-run status and independent-baseline costs; those
additive report fields do not alter the original WIP artifact. The clean
reproduction is a reproducibility gate with a fixed budget, not a new tuning
trial or evidence of general feedback effectiveness. The original study's
small-sample and numerical-resolution limitations still apply.
