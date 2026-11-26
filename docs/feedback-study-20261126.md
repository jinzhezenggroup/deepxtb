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
The source manifests and archived predictions identify its exact bytes. A
formal clean-commit run is NOT RUN. No hyperparameter, tolerance, seed or split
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
