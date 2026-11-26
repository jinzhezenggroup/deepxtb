# Matched CPU energy feedback experiment

Issue #96 builds on the owned baseline inputs in
[slice A](feedback-protocol.md). The experiment reuses the existing energy
trainer, checked updates, frozen molecular splits and safe head serialization.
It independently trains geometry-only, frozen uncorrected-density and
self-consistent comparators. Raw same-library xTB and training-only calibration
are separate baselines. Element offsets are held fixed and applied once in
every learned head. Geometry-only disables the electronic encoder and records
its smaller trainable parameter count; frozen and self-consistent capacities
match. Every route uses the same seed, shuffle order and declared budget.

The versioned scientific protocol and execution configuration declare three
seeds, two epochs, batch size four and no hyperparameter tuning. The earlier
pipeline smoke results were already visible; this is not a previously unseen
test set. All 32 preselected SPICE records and their disjoint molecule groups
are retained. Two held-out molecule groups and three seeds offer very limited
resolution, so this bounded experiment can support an insufficient-evidence
conclusion without implying equivalence or broad chemical accuracy.

## Run and replay

Prepare the locked environment and the pinned CPU native dependency using the
[CPU reference instructions](native-cpu-reference.md). Run these commands on a
compute node where required by the local execution policy:

```bash
uv run --locked --no-sync python -m tools.import_spice_des_monomers \
  --output outputs/spice-des-v1
uv run --locked --no-sync python -m deepxtb.feedback_experiment run \
  examples/feedback_experiment.json --library "$library" \
  --output outputs/feedback-study
uv run --locked --no-sync python -m deepxtb.feedback_experiment evaluate \
  outputs/feedback-study --output outputs/feedback-offline.json
uv run --locked --no-sync python -m deepxtb.feedback_experiment predict \
  outputs/feedback-study/20261126-frozen/best \
  --protocol outputs/feedback-study/protocol.json --library "$library" \
  --output outputs/feedback-fresh-process.jsonl
```

The output directory must be new. `protocol.json` and its hash are saved before
training or evaluation. Per-seed configurations, initial calibration, source,
library, lockfile and data identities, checked training metrics, model artifacts,
all expected prediction IDs and failures remain in that directory. A failed
route does not remove a baseline prediction or another seed. SCC solve counts,
iterations, snapshot reuse and wall time are recorded, including work spent on
failed routes; these observations are not a general performance benchmark.

`best/route.json` binds the route, calibration and protocol to a safe numeric
head in `best/head/`. Use the comparator loader or command above. The wrapper
root deliberately cannot be loaded as an ordinary SCC inference bundle. A
frozen head evaluated as a self-consistent model would be a different experiment.
Directly opening the nested internal head bypasses the comparator contract.

Offline evaluation checks IDs, structure fingerprints, strict SCC status,
state/settings and calibration provenance, seed/budget/split agreement, and
artifact hashes. It reports conditional metrics and a separate common-success
comparison. Baseline coverage is counted independently. Total and per-atom
MAE/RMSE, relative conformer energies anchored to the lowest-reference conformer,
seed variation and paired molecule-group uncertainty remain distinct. Missing
anchors make relative metrics unavailable for that group. Fewer than two common
test groups make the bootstrap interval unavailable. The group contrast weights
molecules equally; the ordinary energy MAE weights frames equally.

The report and complete run artifacts should be preserved together. Relocating
the dataset requires explicit restoration of its recorded path and identical
hashes. There is no test-informed retry or automatic hyperparameter search.
The interface is restricted to CPU FP64, nonperiodic GFN2-xTB, zero electronic
temperature, the saved radial geometry and smooth V2 native-shell descriptor.
Forces, CUDA, DPA4, finite-temperature derivatives and general feedback benefit
remain outside this experiment's claims.
