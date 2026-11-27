# GPU NN energy training with CPU SCC

Issue [#116](https://github.com/jinzhezenggroup/deepxtb/issues/116), Slices A/B,
extends the existing trainer to a CUDA FP64 neural network with CPU FP64 SCC.
The representation remains radial geometry, `pdm-smooth-trace-v2` and
`native-shell-active-ao-v2`. This is a bounded nonperiodic, zero-temperature
GFN2 energy reference for H/C/N/O neutral singlets. It does not imply that
native SCC executes on GPU.

`execution.nn_device` selects `cuda`, `cuda:N`, or explicit `cpu` reference
execution. `execution.scc_backend` must be `cpu`. Omitted execution requires
CUDA; absent hardware and unsupported requests fail before updates. Resolved
configuration and run identity separately record requested/actual NN and SCC
placement, precision and GPU/PyTorch/CUDA identity. The optimizer checks active
parameter and gradient placement before every update.

The fixed-density feedback comparison remains an explicitly recorded CPU
reference study. Historical study configs without placement retain that CPU
route; an explicit GPU study request is rejected before computation. Saved
offline CPU predictions remain evaluable under their original metadata contract.

## Required gates and declared tolerances

Use the [published OpenBLAS CPU build](native-cpu-reference.md), the committed
lockfile, and an allocated compute node with CUDA PyTorch. For example:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XTBLOOM_CPU_ISA=baseline
uv run --locked --no-sync pytest \
  tests/test_smooth_gpu.py tests/test_mixed_ao_gpu.py tests/test_gpu_train_cli.py \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q -s
```

The fixture requires actual CUDA runtime availability. A skipped, absent or
failed backend cannot pass this required gate. The tests retain these distinct
forms of evidence:

- Independent NumPy unpadded spectral oracle for polynomial smooth traces;
  padding independence, inactive-column derivatives, atom ordering and
  alpha/beta exchange. CPU/GPU FP64 math uses `atol=1e-12, rtol=1e-10`.
- Density-direction differences at `1e-4`, `3e-5`, `1e-5`, with the CPU
  reference tolerance `atol=3e-7, rtol=3e-5` and stable-error behavior.
- Same-weight CO/H2O CPU/GPU energy agreement within `1e-9 Hartree` and
  gradient agreement at `atol=1e-10, rtol=1e-7`. Ragged CUDA density leaves
  survive subsequent solves and context teardown; storage padding is inert.
- Independently re-solved electronic, fitting and geometry parameter
  directions for CO and H2O, at steps `3e-3`, `1e-3`, `3e-4`, `1e-4`. Both
  charge/energy SCC tolerance pairs `(1e-8,1e-10)` and `(1e-10,1e-12)` use a
  500-iteration cap. Every step must satisfy
  `abs(AD-FD) <= 1e-8 + 2e-3*max(abs(AD),abs(FD))`; smaller steps must improve
  the error or remain within the predeclared `2e-10` plateau.
- Same-library zero-correction energies, strict insufficient-iteration and
  invalid-target rejection, and checked ragged energy updates on CUDA.
- Frozen first-source-record-per-group SPICE command acceptance: 4 training,
  2 validation, 2 untouched test groups; one epoch, one batch update, seed
  20261126. Training-only initial calibration and validation-only selection
  require 16 native solves and no force stencils. Module hooks observe actual
  CUDA NN forward/backward, and checked optimizer steps report CUDA gradients.

The native geometries are CO at 2.13 bohr, and H2O at O=(0,0,0),
H=(1.81,0,0), H=(-0.45,1.75,0), all neutral singlets. Energies are internal
energies in Hartree; coordinates are bohr; electronic temperature is zero.
The stationary energy graph supplies first parameter derivatives only, not
general density, coordinate or higher derivatives.

## Runtime evidence

On 2026-11-26, clean detached published commit
`c4f31fa781ce3fef68722ac9f71af242106a6bd9` passed the required gates on n4
Slurm compute node `node4`. Environment preparation was job 2090, GPU smoke
and hidden-device rejection were job 2091, and final validation/training was
job 2092. Captured process exits were zero and the checkout remained clean.

The environment used uv 0.12.13, Python 3.11.16, PyTorch 2.14.0+cu130,
CUDA runtime 13.0, an RTX 5090 and driver 580.178.04. The committed lockfile
SHA-256 was
`28a43c477e56a98670ecda73760432d6a2ff04ad622813b313adf13ee36b275e`.
The published xTBloom/OpenBLAS CPU reference library SHA-256 was
`aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73`;
its source/build/header identities follow the linked CPU recipe.

```bash
ruff check deepxtb tests
pytest tests -m 'portable or native_cpu or native_cpu_cuda' \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q -s \
  -o junit_family=xunit1 --junitxml=runs/clean-gates.xml
python -m tools.import_spice_des_monomers --output outputs/spice-des-v1
python -m deepxtb.train_cli examples/spice_energy_gpu.json \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" --output outputs/gpu-energy-run
```

All commands used the prepared locked environment inside the compute
allocation, with the environment variables declared above.

| Evidence | Result |
| --- | --- |
| Ruff | PASS |
| Final combined suite | PASS: 365 tests, no skips; 3 native CUDA SCC tests deselected |
| Portable regressions | PASS: 315 tests |
| CPU native / CPU-SCC-with-CUDA-NN surfaces | PASS: 38 / 12 tests, including 11 new GPU energy/math tests |
| Required-GPU smoke | PASS: 4 tests |
| Hidden CUDA devices with `--require-native` | PASS rejection control: 3 fixture failures, exit 1 as required |
| Optional pre-commit / Slurm accounting | UNAVAILABLE: not installed / accounting disabled |

All 48 native GPU energy derivative comparisons passed their declared gates.
The maximum absolute directional error over both molecules, both SCC settings
and all three branches at each step was:

| Parameter step | Maximum absolute error |
| --- | --- |
| `3e-3` | `6.7995e-8` |
| `1e-3` | `7.5547e-9` |
| `3e-4` | `6.8172e-10` |
| `1e-4` | `8.0731e-11` |

The unchanged 32-frame GPU example completed two epochs, 112 native solves and
8 checked CUDA optimizer updates with a recorded training-run wall time of
15.63 seconds (excluding process startup and configuration preflight).
Parameters and active gradients remained on `cuda:0`; CPU SCC remained FP64.
Both epochs retained 16/16 training and 8/8 validation coverage; the 8 test
frames were not used for fitting or model selection. Electronic, fitting and
geometry branch parameter-change norms were `0.0101667`, `0.0096260` and
`0.0110877`. Epoch 2 was selected with validation energy RMSE
`0.0209693 Hartree`. This is training-path evidence, not a comparison with
held-out baselines or a performance/accuracy claim.

Earlier WIP job 2088 failed 15 software regressions: the new device-check
argument broke historical feedback-evaluation calls, and a GPU rejection test
expected an unwrapped exception from the ragged wrapper. Both were corrected;
job 2089 passed all 315 portable tests and the affected GPU failure gate before
the clean final run. No numerical tolerance was relaxed. Raw logs, XML,
individual numerical rows, run identities and selected artifacts are retained
on n4 and in a second local evidence copy; private native binaries are excluded.

## Boundary of the recorded A/B slice

At the recorded A/B commit, `best`/`last` were CPU inference artifacts exported
from separate CPU copies, with the live model and optimizer on CUDA. GPU
reconstruction, prediction, held-out workflow and force objectives remained
Slice C; GPU forces were rejected before dispatch. The current
[Slice C force/artifact contract](gpu-force-artifact-validation.md) adds those
bounded capabilities with separate evidence. Existing CPU force references
retain their own evidence and solve-count contract.

Native CUDA SCC/device evaluator certification, FP32/mixed precision,
full DPA4/SeZM, periodic/finite-temperature systems, scalable analytic mixed
response, multi-GPU training, exact optimizer resume, broad chemical accuracy
and feedback-benefit claims are outside these slices. The tiny-data command
acceptance is a pipeline check, not an accuracy improvement claim.
