# Reduced GFN2 SCC state labels

`deepxtb.state_labels` turns the unlabeled geometry cohort from #122 Slice A
into a provenance-bound label artifact. It runs one strict default solve per
frame through `NativeSCCBridge.gfn2_scc_state_singlepoint()` and keeps one
`PASS` or `FAIL` row for every planned frame. A failed native solve never
produces a state file and does not remove later frames from the schedule.

The label directory contains `manifest.json` and one little-endian FP64 NPY
file per successful frame. The manifest binds the geometry manifest and all
numeric arrays, frozen split IDs, ordered structure hashes, native library
SHA-256, native source commit, SCC settings, and the reduced-state layout.
Loading recomputes these identities before returning any labels.
The native source commit is a caller declaration; retain the matching build
record alongside the artifact. The library hash is computed from the actual
selected file. For comparisons, pass the expected library hash and commit to
`load_state_labels()` so a self-consistent artifact from another build cannot
silently enter the comparison. These hashes detect identity drift; they are
not proof of source-to-binary correspondence.

The packed state is xTBloom reduced state v1:

```
shell charges (e), atom dipoles (e*bohr), atom quadrupoles (e*bohr^2)
```

Shells follow native atom order (`s` for H, `s,p` for C/N/O). Dipole
components are `x,y,z`; quadrupoles are `xx,xy,yy,xz,yz,zz`. The artifact is
restricted to neutral, nonperiodic, restricted H/C/N/O GFN2-xTB at zero
electronic temperature on CPU FP64 with a fresh SCC start and no external
callback. It is a label artifact only; it does not train a predictor or claim
SCC acceleration.

Generation follows manifest order, uses the frozen train/validation/test IDs,
and rejects molecule groups or identical ordered geometries shared across
partitions. Every successful row records the observed SCC iteration count,
strict convergence status, energy in Hartree, and first native mixer residual.
The layout uses atom-centered Cartesian multipoles, so labels for a transformed
geometry require the matching transformation. Export does not augment or
rescale them, and it does not fit anything to validation/test frames.

Example (with the published fork-compatible library):

```bash
uv run --locked python -m deepxtb.state_labels \
  outputs/scc-geometries/manifest.json \
  --output outputs/scc-state-labels \
  --library /path/to/libxtbloom.so \
  --native-source-commit 3554cc064baed8f63b84e94d22e2c69010fa6376
```

The command exits nonzero when any planned frame has a retained `FAIL` row;
the manifest and all successful labels remain available for diagnosis. A
future predictor must preserve the same ordered state contract and test
rotation/translation behavior before these labels can be used for GPU
training.

```python
from deepxtb.state_labels import load_state_labels

labels = load_state_labels(
    "outputs/scc-state-labels/manifest.json",
    "outputs/scc-geometries/manifest.json",
    expected_source_commit="3554cc064baed8f63b84e94d22e2c69010fa6376",
    expected_library_sha256=library_sha256,
)
# records preserves every planned frame; states contains only successful rows.
assert len(labels.records) == sum(len(ids) for ids in labels.splits.values())
```

The portable tests use a fake bridge and exercise artifact integrity and
failure accounting only. Real native labels require execution with the pinned
state-I/O-capable CPU library. GPU predictor training, checkpoint reload,
equivariance and held-out solver measurements remain separate acceptance gates
under #122 and #123.
