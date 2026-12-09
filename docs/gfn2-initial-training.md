# Geometry-only GFN2 SCC initial-state predictor

This experimental path trains on strict, uncorrected, converged reduced-state
labels from [the v1 label artifact](gfn2-state-labels.md). It is independent of
the DeepXTB energy-correction network and does not read SCC densities or a
default initial guess at inference time. The native consumer remains the
bounded [CPU FP64 state I/O entry](gfn2-scc-state.md).

## Input, output and loss

`GeometricInitialStateModel` accepts one neutral H/C/N/O singlet with ordered
elements and positions in bohr. It predicts shell charges in native H:s and
C/N/O:s,p order, then atom-centered Cartesian dipoles and quadrupoles in v1
order. Shell charges are projected to zero total charge. Relative distances
feed scalar weights; weighted relative vectors and dyads produce dipoles and
quadrupoles that transform with rigid rotations. The model has O(natom²)
pairwise work and has not been validated for large molecules.

Training verifies the complete planned label manifest before fitting, then keeps
only geometry and row metadata resident. It reloads and hashes each strict
`PASS` state when needed. `FAIL` rows and counts remain in the output report.
The train, validation and test partitions remain whole-molecule disjoint.
The three squared-error blocks are shell charge, dipole Euclidean norm and
quadrupole Frobenius norm. Off-diagonal quadrupole entries receive weight two.
Each block is divided by its RMS scale fitted on **training labels only**
(floor `1e-8` in its physical unit), then the three normalized losses are
averaged. Validation selects the best epoch. The test partition is scored once
after selection and is not used for tuning.

The training loop samples whole frames with a seeded CPU sampler. A batch may
contain different atom counts: the model forwards one frame at a time, averages
their normalized losses, and performs one CUDA FP64 Adam update. This avoids
padding and keeps the autograd graph bounded by `--batch-size`. The old 16-frame
training loss is reproduced with `--batch-size 16 --no-shuffle`; the indexed
loader uses the same block normalization as the eager loader. A different batch
size changes the optimization trajectory and is bound to the checkpoint.

## GPU training and artifact

On an allocated GPU compute node with a clean exact Git checkout, the locked
environment and immutable geometry/label artifacts, run:

```bash
uv run --locked --no-sync python -m deepxtb.initial_state_train \
  GEOMETRY/manifest.json LABELS/manifest.json \
  --output OUTPUT --code-commit "$(git rev-parse HEAD)" \
  --device cuda:0 --epochs 100 --seed 17 \
  --batch-size 16 --checkpoint-every 100 \
  --expected-library-sha256 LIBRARY_SHA256 \
  --expected-source-commit XTBLOOM_SOURCE_COMMIT
```

The command requires an actual CUDA model with FP64 parameters. It writes
`history.json` and `best/manifest.json` plus `best/weights.npz`. The JSON
records geometry and label identities, frozen split hash, label provenance,
training-only scales, code commit, seed, optimization, lockfile hash, Python,
host and observed GPU/runtime identity. The bundle loader validates all tensor names, shapes, dtype,
finiteness and file hashes without `torch.load` or pickle.

The run also writes `latest.json` and immutable checkpoint files. The pointer
is replaced atomically after a complete checkpoint is published and includes
its SHA-256. Checkpoints contain model, Adam state, CPU/CUDA RNG states,
sampler state and permutation, current epoch/cursor/update count, history and
best validation state. Resume with the same arguments and output directory plus
`--resume`. The code commit, geometry and label manifest identities, split,
native provenance, lockfile, scales and optimization settings must match.
The checkpoint uses `torch.load(weights_only=True)` for trusted locally
generated state; do not load an untrusted checkpoint. A forced interruption
after an epoch can be rehearsed with `--stop-after-epoch N`. A crash between
checkpoints replays work after the last published pointer. The held-out test
partition is read only after best-validation selection.

`execution` reports actual optimizer updates, CUDA FP64 model/gradient/moment
checks, GPU name, elapsed training time, frame throughput and peak allocated
CUDA memory. These measurements are specific to the actual input and device;
the 32-frame fixture does not size a 10,000-frame run.

For a new unlabeled structure, write a JSON object containing
`atomic_numbers`, `positions_bohr`, `charge` and `multiplicity`, then run:

```bash
uv run --locked --no-sync python -m deepxtb.initial_state_predict \
  --bundle OUTPUT/best/manifest.json --structure-json NEW.json \
  --output PREDICTION --device cuda:0
```

The output contains a geometry-bound `state.npy` and manifest. It does not
perform native SCC. It records the neutral-singlet charge and multiplicity.
Before native use, compare the label provenance library SHA, source commit and
SCC settings with the actual `NativeSCCBridge` library and configuration. Then
load the bundle and call
`bundle.model.predict(structure)` to obtain a `GFN2SCCState` for that exact
structure, then pass it to `NativeSCCBridge.gfn2_scc_state_singlepoint`.

Offline state error is distinct from SCC acceleration. Default SAD-state
error is `UNAVAILABLE` because the pinned native API does not export the
pre-SCC default state. Native convergence, same-state checks and end-to-end
timing belong to [the paired evaluation protocol](learned-scc-initial-state-evaluation.md).

The measured 1,090-frame CUDA FP64 pilot, epoch-boundary restart comparison,
held-out block errors and resource extrapolation for Issue #136 are recorded
in [the pilot report](issue136-gpu-pilot.md).

## Experimental local equivariant architecture

The historical `baseline-v1` model remains the default and its source and
bundle format are preserved for replay. An opt-in `local-equivariant-v1`
candidate (`LocalEquivariantInitialStateModel`) addresses four structural
limitations observed in `baseline-v1`:

- unit direction vectors and traceless unit dyads with a smooth cosine cutoff
  envelope (`--cutoff`, default `10.0` bohr) instead of unnormalized
  displacements without distance decay;
- multi-layer `L=0,1,2` Cartesian equivariant message passing and on-site
  scalar/vector/tensor coupling (`--num-layers`, default `3`) so dipoles and
  quadrupoles use multi-hop chemical environments rather than 0-hop raw pairs;
- fixed local aggregation scaling rather than `1 / (natom - 1)` global
  averaging;
- strictly symmetric, traceless atomic quadrupoles by construction, matching
  GFN2 v1 reduced-state labels.

Training also exposes opt-in `--grad-clip` and `--lr-schedule cosine` (default
`constant`, `grad_clip=None` so historical baseline runs remain unchanged).

```bash
uv run --locked --no-sync python -m deepxtb.initial_state_train \
  GEOMETRY/manifest.json LABELS/manifest.json \
  --output OUTPUT --code-commit EXACT_SHA \
  --device cuda:0 --architecture local-equivariant-v1 \
  --num-layers 3 --cutoff 10.0 --grad-clip 1.0 --lr-schedule cosine
```

Unit tests verify finiteness, charge conservation, traceless quadrupoles,
proper and improper `O(3)` equivariance, atom-permutation equivariance,
cutoff isolation and bundle reload. Accuracy and SCC speedup require real
held-out GPU training and paired native evaluation on n4.

### CPU inference backends (`local-equivariant-v1` / `local-equivariant-v2`)

An eval-mode CPU FP64 `LocalEquivariantInitialStateModel` or
`LocalEquivariantV2InitialStateModel` exposes three distinguishable CPU
inference surfaces:

- `predict(structure)`: reference PyTorch FP64 path;
- `predict_cpu_numpy(structure, precision="fp64"|"fp32")`: sparse-edge
  symmetric-6 NumPy path;
- `compile_cpu_native(precision="fp64"|"fp32")` /
  `predict_cpu_native(structure, precision="fp64"|"fp32")`: fused C++17 CPU
  kernel (`deepxtb/csrc/local_equivariant_infer.cpp`, with AVX2+FMA `6x16`
  packed micro-kernels, register-pinned edge-tile accumulation, and AVX2
  all-pairs screened electrostatics for `v2` when built with `-march=native`).

The C++17 kernel can be pre-built with `build_initial_state_kernel(...)`,
selected explicitly via `DEEPXTB_INITIAL_STATE_KERNEL_LIBRARY`, or built on
demand into a content-addressed cache when `auto_build=True`. When
`auto_build=False` and no compiled library is present, loading fails closed
without falling back to NumPy. Both `fp64` and `fp32` inner-kernel modes return
strict `float64` `GFN2SCCState` objects with exact `float64` zero-sum shell
charge projection.

## Experimental `local-equivariant-v2` (long-range screened electrostatics)

`local-equivariant-v2` (`LocalEquivariantV2InitialStateModel`) extends
`local-equivariant-v1` with:

- interleaved all-pairs `O(3)`-equivariant screened electrostatic physics layers
  predicting zero-sum latent monopole charges (`--lr-channels`, default `8`,
  split between unscreened Klopman-Ohno `1/r` and learnable Yukawa-screened
  channels) to compute smooth electrostatic potentials `Phi` (`L=0`), electric
  fields `E` (`L=1`), and strictly traceless electric-field gradients `grad(E)`
  (`L=2`), injected with scalar polarizability gates;
- learned positive capacitance-weighted shell-charge neutrality projection;
- batched padded GPU training (`forward_batch`) and opt-in
  `--block-loss-weights`, `--warmup-epochs`, and `--weight-decay`.
