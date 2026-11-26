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

Required numerical and native tests are pending the recorded acceptance run.
Preliminary setup or software checks are not numerical derivative evidence.

## Remaining scope

The `best`/`last` safe bundles are CPU inference artifacts exported from separate
CPU copies. The live model and optimizer remain on CUDA. GPU bundle
reconstruction, prediction, held-out artifact workflow, force-only and mixed
energy/force GPU training remain #116 Slice C. GPU force training fails before
native dispatch until its derivatives are validated. Existing CPU force
references retain their own evidence and solve-count contract.

Native CUDA SCC/device evaluator certification, FP32/mixed precision,
full DPA4/SeZM, periodic/finite-temperature systems, scalable analytic mixed
response, multi-GPU training, exact optimizer resume, broad chemical accuracy
and feedback-benefit claims are outside these slices. The tiny-data command
acceptance is a pipeline check, not an accuracy improvement claim.
