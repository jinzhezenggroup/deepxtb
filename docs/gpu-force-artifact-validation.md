# GPU NN forces and saved-model workflow

Issue [#116](https://github.com/jinzhezenggroup/deepxtb/issues/116), Slice C,
extends the radial/smooth V2 CUDA FP64 NN with CPU FP64 SCC to optional force
supervision and explicit GPU saved-model prediction. The physical domain is
nonperiodic, zero-temperature GFN2-xTB, H/C/N/O neutral singlets, with bohr,
Hartree and Hartree/bohr units. The [energy acceptance](gpu-energy-validation.md)
records the preceding A/B implementation and its independent evidence.

## Force and artifact contracts

Both force forward modes retain the established complete-SCC parameter
derivative. `finite_difference` uses corrected SCC energies for forward forces
and backward parameter derivatives. `native` retains the native stationary
forward force and uses the same complete-SCC differences for its parameter
backward. Each force-evaluated training frame costs `2 + 6 * natom` solves:
one central corrected solve, one callback-disabled baseline and six displaced
corrected solves per atom. Force weight zero avoids all displaced solves.
Mixed and force-only objectives use checked CUDA updates; missing labels,
unconverged SCC, failed stencils and nonfinite updates stop the run.

Safe inference bundles keep portable JSON metadata and numeric NPZ tensors.
The existing format/version retains its CPU SCC backend contract; NN placement
is an explicit runtime choice. `load_radial_inference_bundle(path, device="cuda")`
requires available CUDA and the bounded FP64 smooth V2 active-AO configuration.
An unavailable or incompatible device fails without CPU fallback. CPU FP32/FP64
and legacy spectrum energy bundles keep their existing contract. GPU tensor
serialization copies values to host storage without moving the live model.

Prediction selects NN placement independently with `--nn-device`. The default
remains CPU for compatibility. Optional `--forces`, `--force-mode` and
`--finite-difference-step` declare force work explicitly. Raw and calibrated
baselines use callback-disabled CPU SCC; no NN runs on those routes and their
forces coincide because elemental offsets are constant. Learned forces use the
declared forward mode. A prediction frame requests one raw baseline plus the
learned route's solves; force prediction therefore costs `3 + 6 * natom`.

New V2 prediction records bind requested/actual execution, representation,
precision, force modes/steps and actual work to their identities. Offline
evaluation also accepts historical V1 energy records. Requested forces must
be finite real arrays with exactly `(natom, 3)` shape. Coverage, route failures,
energy and force metrics are explicit; metrics remain conditional on successful
labeled frames, with common-success comparisons. Unlabeled or unrequested
force errors are not fabricated. Calibration always uses the initial
training-only table, independently of subsequently learned constants.

## Commands

Run inside an allocated compute node after preparing the committed locked
environment and the [published CPU reference library](native-cpu-reference.md).
Use a new output path for every command that writes artifacts.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XTBLOOM_CPU_ISA=baseline
uv run --locked --no-sync python -m tools.import_spice_des_monomers \
  --first-per-group --output outputs/spice-force-v1
uv run --locked --no-sync python -m deepxtb.train_cli examples/spice_force_gpu.json \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" --output outputs/gpu-force-run
uv run --locked --no-sync python -m deepxtb.predict_cli \
  --bundle outputs/gpu-force-run/best --manifest outputs/spice-force-v1/manifest.json \
  --partition test --calibration outputs/gpu-force-run/initial_calibration.json \
  --nn-device cuda --forces --force-mode native \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" --output outputs/gpu-force-predictions.jsonl
uv run --locked --no-sync python -m deepxtb.eval_cli \
  --manifest outputs/spice-force-v1/manifest.json --partition test \
  --predictions outputs/gpu-force-predictions.jsonl --output outputs/gpu-force-report.json
```

The last two commands are separate processes. Offline evaluation performs no
native computation or model fitting and can reproduce a saved report without
GPU/native availability. Force-only training sets energy weight zero and a
positive force weight in the same versioned training configuration.

## Predetermined numerical gates

The GPU force checks reuse the CPU reference tolerances unchanged. CO at
2.13 bohr and H2O at O=(0,0,0), H=(1.81,0,0), H=(-0.45,1.75,0) use neutral
singlets, internal energies and zero temperature. The numerical matrix covers
both forward modes, charge/energy SCC tolerance pairs `(1e-8,1e-10)` and
`(1e-10,1e-12)` with cap 500, coordinate steps `1e-3`, `3e-4`, `1e-4` bohr,
and independently re-solved parameter steps `3e-3`, `1e-3`, `3e-4`.

Native forward agreement uses absolute `1e-11`; finite-difference forward and
coordinate checks use `5e-6 Hartree/bohr`. Force-loss parameter directional
errors must satisfy `1e-8 + 3e-3*max(abs(AD),abs(FD))`. Final coordinate error
must be no larger than `max(first_error,5e-8)` and final mixed error no larger
than `max(first_error,1e-8)`. Default deployed polynomial orders and mixed AO
counts are represented; coarse rejected candidates and every numerical row
are retained. Cross-process GPU prediction parity uses absolute `1e-9` for
energy and same-mode forces, with exact metadata/count/split identities.

## Execution evidence

Clean published commit `da0db2eb9939ec6bf6ab9f22a2cb93d1bafc25b2` passed
the final acceptance in Slurm job 2103 on compute node `node4`. The captured
process exit was zero and the checkout remained clean. Subsequent evidence
documentation does not change the tested production code or tests. The
allocation used partition `main`, one `gpu:5090:1`, one task, four CPU cores,
8 GiB memory and a 30-minute limit. Earlier jobs 2095, 2097 and 2102 passed
focused integration, native-forward smoke and corrected failure-fixture checks.

The locked environment used uv 0.12.13, Python 3.11.16, PyTorch 2.14.0+cu130,
NumPy 2.4.6, CUDA runtime 13.0, an RTX 5090 and driver 580.178.04. The
`uv.lock` SHA-256 was
`28a43c477e56a98670ecda73760432d6a2ff04ad622813b313adf13ee36b275e`.
CPU SCC used the published OpenBLAS reference from xTBloom source
`2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`, ABI v1, library SHA-256
`aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73`.
No native library or dependency changes were required.

The final suite used the prepared environment and the variables declared above:

```bash
validation_cpu_library="$DEEPXTB_XTBLOOM_LIBRARY"
unset DEEPXTB_XTBLOOM_LIBRARY DEEPXTB_XTBLOOM_CUDA_LIBRARY XTBLOOM_LIBRARY
.venv/bin/ruff check deepxtb tests
.venv/bin/python -m pytest tests -m 'portable or native_cpu or native_cpu_cuda' \
  --require-native --native-library "$validation_cpu_library" -q -s --tb=short \
  -o junit_family=xunit1 --basetemp=runs/pytest-clean-2 \
  --junitxml=runs/final-tests.xml
export DEEPXTB_XTBLOOM_LIBRARY="$validation_cpu_library"
```

Passing the library explicitly keeps fake-library isolation tests independent
of the real native runtime. The subsequent training/prediction commands use
the real library explicitly. All project execution occurred inside the Slurm
compute allocation, with no dependency installation in the validation job.

| Evidence | Result |
| --- | --- |
| Ruff | PASS |
| Combined final suite | PASS: 498 tests, no skips, 853.85 seconds |
| Portable / native CPU / CPU-SCC-with-CUDA-NN surfaces | PASS: 417 / 38 / 43 tests |
| Native CUDA SCC tests | NOT RUN: 3 deliberately deselected; a separate capability |
| Force-loss parameter directions / coordinate checks | PASS: 144 / 24 comparisons |
| Hidden GPU with `--require-native` | PASS rejection control: 13 fixture setup errors, expected exit 1 |
| Optional pre-commit / Slurm accounting | UNAVAILABLE: not installed / accounting disabled |

The numerical model used seed 20261126, 19 geometry features, 16 radial
features, hidden/electronic widths 8, output scale 0.1, smooth scale 4 and
charge/spin orders 1 through 4. All declared forward and derivative gates
passed without changing tolerances. Maximum absolute force-loss directional
errors, across molecules,
SCC settings, parameter branches and parameter steps, were:

| Coordinate step (bohr) | Native forward | Full-SCC-difference forward |
| --- | --- | --- |
| `1e-3` | `7.8066142e-12` | `2.3550723e-10` |
| `3e-4` | `7.3223035e-12` | `2.1167115e-11` |
| `1e-4` | `7.2975925e-12` | `6.6909408e-12` |

The native-forward error reaches a stable plateau; the difference-forward
error decreases. The maximum coordinate error at `1e-4` was
`5.7625587e-10 Hartree/bohr`. Every step and SCC setting is retained, including
the coarser results.

The real-data workflows reused the frozen SPICE source and molecule-grouped
split from [the starter-data contract](../reference_sets/spice_des_monomers_v1/README.md).
The energy run used all 32 frames, split 16/8/8, and two epochs. The four force runs used
the deterministic `--first-per-group` eight-frame subset, split 4/2/2, and
one epoch with batch size 2. Training groups were `c`, `co`, `cn`, `cc(=o)n`;
validation groups `o`, `c=c`; untouched test groups `cco`, `cc#n`. Seed was
20261126, learning rate `1e-4`, model output scale 0.01, and the SCC settings
were charge/energy tolerances `(1e-8,1e-10)`, cap 500. Mixed runs used
energy/force weights `1/0.1`; force-only runs used `0/0.1`. Both force forward modes used the
complete-SCC parameter backward with step `1e-4 bohr`. Calibration used only
training labels; selection used the weighted validation MSE.

Every run reported actual NN device `cuda:0`, CPU SCC and FP64 precision.
All 26 active gradient parameters remained on CUDA. The energy run completed
8 checked optimizer steps; each force run completed 2. Geometry, electronic
and fitting branch parameter-change norms were nonzero in all five runs.
Training and validation coverage, and raw/calibrated/learned test coverage,
were 100%, with no SCC or prediction failures.

| Run | Training-run native solves | Test-prediction solves | Training-run seconds | Best epoch |
| --- | --- | --- | --- | --- |
| Energy only | 112 | 24 | 15.93 | 2 |
| Mixed, native | 232 | 96 | 78.11 | 1 |
| Force only, native | 232 | 96 | 81.82 | 1 |
| Mixed, difference | 232 | 96 | 80.07 | 1 |
| Force only, difference | 232 | 96 | 81.49 | 1 |

Training-run counts/times include calibration, training and validation after
configuration preflight; they exclude process startup and separate test
prediction/parity calls. Individual records retain SCC iterations and solve
counts; test-route records report 13 or 14 central SCC iterations for the
energy run and 14 for the force runs. The tiny-run times are observations, not a scaling
benchmark.

The following are total-energy RMSE in Hartree and Cartesian-component force
RMSE in Hartree/bohr. Force validation/test have 27/45 labeled components.
Energy-only force metrics were not requested.

| Run | Validation energy | Validation force | Test learned energy | Test learned force |
| --- | --- | --- | --- | --- |
| Energy only | 0.0209693022 | Not requested | 0.0156965916 | Not requested |
| Mixed, native | 0.0232918912 | 0.00310842274 | 0.0209693307 | 0.00505473545 |
| Force only, native | 0.0241629522 | 0.00310841162 | 0.0224548800 | 0.00505473662 |
| Mixed, difference | 0.0232918912 | 0.00310842225 | 0.0209693307 | 0.00505473539 |
| Force only, difference | 0.0241629522 | 0.00310841117 | 0.0224548800 | 0.00505473654 |

| Held-out baseline | Energy-run energy RMSE | Force-run energy RMSE | Force-run force RMSE |
| --- | --- | --- | --- |
| Raw xTB | 134.310238365 | 134.310300559 | 0.00505486406 |
| Initial training-only calibrated xTB | 0.00743517600 | 0.00895288659 | 0.00505486406 |

The large raw energy offset reflects the differing reference energy zeros;
the initial calibration is retained separately from learned constants.
Learned test energy error exceeds the calibrated baseline in these runs.
The tiny force differences do not establish a general accuracy benefit.

All five best bundles reloaded in separate processes with explicit CUDA NN
placement. Direct versus separate-process maximum energy and same-mode force
differences were exactly zero, within the predetermined absolute `1e-9`
gate; metadata, actual counts and splits matched exactly. Offline evaluation
ran with GPU hidden and the native-library environment unset and reproduced
the saved metrics. The force-set dataset/split SHA-256 identities were
`a4e5936da68fc7be5c1e237c4d1143b75aae00be5ecab09c105066e55c132a78` /
`ef1bf13b27e9612e8554a7464bd278c96c0b43d8acf591ef2bd08e639515513c`;
the 32-frame identities were
`294a3df7e8acfcfcfd6b69178d3511f456412dfdc310bb9acd634cfa6bca5f71` /
`b2701c2d0e814236d26020038bce6034093a937fce7759990503059c9131efa6`.

Initial clean job 2098 was FAIL: 490 passed and 8 failed. Two injected-loss
fixtures attempted to mutate a frozen result object; six fake-library tests
inherited the real native-library environment. The correction used an
immutable result copy and explicit library isolation. Production code and
numerical tolerances were unchanged; all 144 numerical directions had already
passed in that failed run. Job 2102 passed the affected 19 checks before the
full clean rerun. Original failed logs are retained alongside the final logs.
Raw logs, XML, all numerical rows, scripts, identities, resolved configs,
safe bundles, predictions and reports are retained on n4 with a second local
evidence copy. Private libraries and datasets are excluded from that backup
and no binary or run artifacts are committed.

## Limits

Full-SCC differences are an expensive small-system reference, not scalable
analytic mixed response. Native CUDA SCC/device evaluation, FP32 or mixed
precision CUDA NN, full DPA4/SeZM, periodic/finite-temperature systems,
multi-GPU, exact optimizer resume and broad accuracy or feedback-benefit
claims remain outside scope. The frozen tiny SPICE split checks the workflow;
no accuracy improvement is required or inferred.
