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

Training reads the complete planned label manifest. Only strict `PASS` labels
enter optimization, while `FAIL` rows and counts remain in the output report.
The train, validation and test partitions remain whole-molecule disjoint.
The three squared-error blocks are shell charge, dipole Euclidean norm and
quadrupole Frobenius norm. Off-diagonal quadrupole entries receive weight two.
Each block is divided by its RMS scale fitted on **training labels only**
(floor `1e-8` in its physical unit), then the three normalized losses are
averaged. Validation selects the best epoch. The test partition is scored once
after selection and is not used for tuning.

## GPU training and artifact

On an allocated GPU compute node with a clean exact Git checkout, the locked
environment and immutable geometry/label artifacts, run:

```bash
uv run --locked --no-sync python -m deepxtb.initial_state_train \
  GEOMETRY/manifest.json LABELS/manifest.json \
  --output OUTPUT --code-commit "$(git rev-parse HEAD)" \
  --device cuda:0 --epochs 100 --seed 17 \
  --expected-library-sha256 LIBRARY_SHA256 \
  --expected-source-commit XTBLOOM_SOURCE_COMMIT
```

The command requires an actual CUDA model with FP64 parameters. It writes
`history.json` and `best/manifest.json` plus `best/weights.npz`. The JSON
records geometry and label identities, frozen split hash, label provenance,
training-only scales, code commit, seed, optimization, lockfile hash, Python,
host and observed GPU/runtime identity. The bundle loader validates all tensor names, shapes, dtype,
finiteness and file hashes without `torch.load` or pickle.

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
