# Optional CPU force-supervision reference

Issue #74 extends the existing CPU training command with total-force labels;
it reuses #68's complete-SCC force parameter derivative. The command checks all
training/validation force labels before constructing a bridge, averages force
error over real Cartesian atom components, and selects best by the explicitly
weighted validation objective. Energy-only configurations retain their cheap
path. See the [example config](../examples/spice_force_cpu.json) and the
[training instructions](../README.md#configuration-driven-cpu-energy-training).

## Recorded checks, 2026-11-26

Implementation `f00f95e` was integrated with the published #73 replay fix
`59ed2b8` at `af5bafc23ec1ee8c508ff323dd99be586080b0d8`. The last change
affects configuration replay, not the underlying force derivative. Checks ran
on Linux host `node4` in Slurm CPU allocations (two CPUs, 4 GiB, five-minute
limits). Source was exported from Git with a recorded patch into isolated WIP
directories, using a prepared locked environment without installing or changing
dependencies. These are explicitly WIP/non-reproducible smoke records, not a
formal clean-checkout benchmark or a general chemical accuracy certification.

| Surface | Result |
| --- | --- |
| Ruff, final merged source, Slurm 2036 | PASS |
| Complete portable suite, Slurm 2036 | PASS, 185 passed; 36 native tests deselected |
| #68 real CPU force-gradient regressions, Slurm 2032 | PASS, 11 passed; 3 portable tests deselected |
| Mixed objective, full-SCC difference forward, Slurm 2025 | PASS, 4 train / 2 validation frames; 232 actual native solves |
| Force-only objective, native forward / full-SCC difference backward, Slurm 2033 | PASS, 232 actual native solves |
| Separate-process replay from saved mixed-force config, Slurm 2036 | PASS, identical first-update hash and best/last bundle hashes |
| Initial Ruff, Slurm 2017 | FAIL, 12 line-length errors, corrected before the passing runs |
| CUDA, DPA4, scalable analytic mixed response, broad chemical accuracy | NOT RUN |

Pre-commit is UNAVAILABLE in the prepared environment. Slurm accounting storage
is UNAVAILABLE; captured job exit files are 0 for the successful runs.

Portable integration includes force-only/mixed parameter updates, unchanged
element constants for the force-only gradient, missing training/validation
labels before bridge construction, padding invariance, zero force weight with
no force requests, rejected derivative metadata before updates, active-objective
model selection, and saved config replay for both schemas. Fake-SCC tests are
software evidence only. The inherited #68 native tests independently compare
force-loss parameter directions against re-solved differences at several
coordinate/parameter steps and two SCC tolerances, for CO/water and both force
forward modes; they also retain a rejected coarse step and failed-stencil gates.

## Real short-run configuration and outcomes

The frozen #70 SPICE DES monomer source is selected deterministically by
`--first-per-group`: the first source record of each of eight molecule groups,
preserving the original 4 train / 2 validation / 2 test assignment. No test
labels enter calibration, updates or model selection, and test metrics were
not computed for this force-training acceptance run. Initial elemental offsets
use training labels and the same-build uncorrected baseline only, rank 4/4.

Both runs use nonperiodic CPU FP64 GFN2-xTB; H/C/N/O neutral singlets; 0 K
internal energy; structures in bohr, total energies in Hartree, total forces
in Hartree/bohr; radial width 19, hidden width 8, smooth width 8, active-AO V2
projection width 4, descriptor scale 4, cutoff 8 bohr; seed 20261126; one
epoch, batch size 2, Adam learning rate 1e-4; SCC cap 500 and charge/energy
tolerances 1e-8 / 1e-10. They reuse the force parameter derivative certified by
#68, rather than claiming a new derivative oracle from the training smoke.

| Run | Weights E / F | Forward; coordinate step | Validation energy RMSE (Ha) | Validation force RMSE (Ha/bohr) | Wall time (s) |
| --- | --- | --- | ---: | ---: | ---: |
| Slurm 2025 | 1 / 0.1 | complete-SCC difference; 1e-4 bohr | 0.023291891188802386 | 0.0031084222455892924 | 21.81 |
| Slurm 2033 | 0 / 0.1 | native; 3e-4 bohr | 0.024162952214108732 | 0.0031084116228554002 | 22.54 |

Both runs have complete requested training/validation coverage, no SCC/update
failure, finite checked updates, and nonzero electronic/fitting/geometry
parameter changes. Each executes four initial-calibration baselines plus 228
training/validation solves, matching the planned 232; force work is
`2 + 6 * natom` per evaluated frame. These observations establish the short
command path, not predictive improvement or scalable force training.

Dependencies: Python 3.11.16, PyTorch 2.14.0+cu130, NumPy 2.4.6, uv 0.12.13;
CPU allocation and CPU model tensors throughout. Published xTBloom source
`2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`, ABI v1;
library SHA-256
`aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73`;
uv.lock SHA-256
`28a43c477e56a98670ecda73760432d6a2ff04ad622813b313adf13ee36b275e`;
frozen source records SHA-256
`ad3eadb9a1ee61459172b0cfd6a8d103d86df5d82ebdc70a5a60b43032ae89d4`.
Run artifacts retain dataset/split/config/model hashes and per-frame modes,
steps, convergence, solve counts, predictions and references. Local evidence
is kept outside Git under `runs/issue74/`; binary models are not committed.

The executed commands, in the prepared compute allocation with explicit
`UV_PROJECT_ENVIRONMENT` and native-library selection, were:

```bash
uv run --locked --no-sync ruff check deepxtb tests tools/import_spice_des_monomers.py
uv run --locked --no-sync pytest tests -m portable -q -rs --tb=short
uv run --locked --no-sync pytest tests/test_force_gradient_contract.py \
  -m native_cpu --require-native --native-library "$library" -q -rs --tb=short
uv run --locked --no-sync python -m tools.import_spice_des_monomers \
  --first-per-group --output outputs/spice-force-v1
uv run --locked --no-sync python -m deepxtb.train_cli examples/spice_force_cpu.json \
  --library "$library" --output outputs/force-run
uv run --locked --no-sync python -m deepxtb.train_cli \
  outputs/force-run/resolved_config.json \
  --library "$library" --output outputs/force-replay-run
```

The force-only smoke uses the same config with energy weight 0, forward mode
`native`, and coordinate step 3e-4 bohr. Both saved formats reconstruct the
limited radial CPU inference model; they do not promise optimizer resume or
an arbitrary external geometry callable.
