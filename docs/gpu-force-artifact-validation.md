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

Required numerical and clean published-source workflow acceptance are pending.
The presence of this implementation or a finite gradient is not a pass.

## Limits

Full-SCC differences are an expensive small-system reference, not scalable
analytic mixed response. Native CUDA SCC/device evaluation, FP32 or mixed
precision CUDA NN, full DPA4/SeZM, periodic/finite-temperature systems,
multi-GPU, exact optimizer resume and broad accuracy or feedback-benefit
claims remain outside scope. The frozen tiny SPICE split checks the workflow;
no accuracy improvement is required or inferred.
