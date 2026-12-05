# Paired SCC initial-state evaluation protocol v1

## Offline verification and observed result

The raw-runner PR records each attempt and pair. To verify a copied raw directory independently and render a report, use its four files (`protocol.json`, `run.json`, `attempts.jsonl`, `pairs.jsonl`):

```bash
python -m deepxtb.initial_state_figures /path/to/raw-run --output /path/to/new-report
```

The offline command checks the recorded SHA-256 identities, frozen split and ordered schedule, every attempt and pair ID, native success fields, finite reduced-state blocks, and all pair differences reconstructed from the attempt rows. It rejects inconsistent pair summaries even if someone has recomputed the file hashes. It writes `summary.json`, `final-errors.csv`, and a paired iteration/time SVG for each molecule. Quartiles and p95 use linear interpolation. A failed attempt remains in planned coverage; unavailable measurements appear as blank CSV values. The SVGs show medians over same-state pairs and mark unavailable values. The raw files, rather than rounded display values, determine every gate.

The exact raw directory for this result is `/home/bywen/code/deepxtb-wip/20261205-issue123-raw/outputs/formal-0651ce7/` on n4. The offline command was run in a Slurm allocation against that directory. Its protocol digest is `af47a84d97cecfc7d2b5a2b67a60f64735d00bec56f969b6e96e733e24bf7a17`; raw attempt and pair file digests are `2df267e9088cb0a8f7bfff4f26e6f64015e0d1d08bb3f805c54acfa23c8774bd` and `bc41d431a511c5d6eda4bdb942678d957ba0dfb118c58f67b10d88f588547b24`.

For the frozen formal run on n4, Slurm job 2686, DeepXTB `0651ce78c576dc1f8058ff098ffcc44cf7868bd7`, and xTBloom fork `3554cc064baed8f63b84e94d22e2c69010fa6376` (library SHA-256 `91f9bd1ef1c6d13153cb3cd60d2902cbc21828d8b25762159cc8e1b17a215410`), the offline auditor returned `PASS`: 240 scheduled measured pairs, 240 same reduced-state pairs, zero failed or different-state pairs. The tested cohort is only eight frames from two held-out molecules, ethanol and acetonitrile. The GPU FP64 predictor ran on an RTX 5090; native SCC used CPU FP64 on one pinned core. All 240 learned attempts were slower end to end. In 120 pairs the learned start saved one SCC iteration; in 120 pairs it saved none. The median time across all measured attempts was 2.723 ms (default) and 4.483 ms (learned), with p95 3.214 and 4.533 ms. These numbers support no end-to-end acceleration for this cohort.

Per-frame maxima over 30 measured pairs are below. The columns are absolute energy differences in Hartree, and largest shell charge, dipole, and quadrupole component differences in e, e·bohr, and e·bohr². Each frame had 30 same-state pairs and zero failures. The predeclared gates were `1e-9 Hartree` and `1e-8` in each component's unit, with zero relative tolerance.

| Molecule / frame | Energy | Shell charge | Dipole | Quadrupole | Iteration delta median | Default / learned median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ethanol `cco-0` | 1.24e-14 | 4.60e-11 | 3.56e-11 | 3.66e-11 | -1 | 3.211 / 4.529 |
| ethanol `cco-12` | 5.33e-15 | 6.82e-11 | 4.65e-11 | 3.42e-11 | -1 | 3.179 / 4.503 |
| ethanol `cco-25` | 2.31e-14 | 4.42e-11 | 2.82e-11 | 2.27e-11 | 0 | 3.089 / 4.503 |
| ethanol `cco-37` | 1.24e-14 | 1.60e-11 | 1.11e-11 | 1.62e-11 | -1 | 3.176 / 4.494 |
| acetonitrile `cc#n-0` | 1.78e-15 | 6.30e-11 | 2.11e-11 | 2.72e-11 | 0 | 2.280 / 3.665 |
| acetonitrile `cc#n-12` | 5.33e-15 | 9.81e-11 | 1.28e-11 | 2.51e-11 | 0 | 2.295 / 3.690 |
| acetonitrile `cc#n-25` | 1.78e-15 | 2.54e-11 | 1.25e-11 | 5.14e-12 | -1 | 2.282 / 3.627 |
| acetonitrile `cc#n-37` | 1.78e-15 | 9.37e-11 | 1.40e-11 | 2.44e-11 | 0 | 2.295 / 3.695 |

![Ethanol paired iterations and time](figures/ethanol-pairs.svg)

![Acetonitrile paired iterations and time](figures/acetonitrile-pairs.svg)

The default and learned routes requested energy and the complete published reduced GFN2 v1 state, not forces or AO density. Their equivalence claim is limited to those outputs. The native API provided each attempt's first residual; per-iteration residual curves are `UNAVAILABLE`. Both oracle generation/replay diagnostics passed and remain excluded from timing aggregates. The model loading cost was measured separately; the paired interval includes prediction, transfer, native context creation and destruction, and SCC result availability. This was a pipeline check on molecules already visible in earlier project experiments, not a broad chemical generalization study.

The following protocol was fixed before collecting test results for [#123](https://github.com/jinzhezenggroup/deepxtb/issues/123). [#121](https://github.com/jinzhezenggroup/deepxtb/issues/121) supplied the native initial-state and observation contract. [#122](https://github.com/jinzhezenggroup/deepxtb/issues/122) supplied the reloaded FP64 predictor and its split and selection provenance.

## Frozen cohort and comparisons

Use all eight test geometries, in manifest split order, from the [SPICE DES monomers starter subset](../reference_sets/spice_des_monomers_v1/README.md). The molecule groups are ethanol (`cco-0`, `cco-12`, `cco-25`, `cco-37`) and acetonitrile (`cc#n-0`, `cc#n-12`, `cc#n-25`, `cc#n-37`). Use the frozen 16 training and eight validation frames for their existing purposes. Bind the materialized manifest/arrays, all split IDs and groups, each test structure digest, and the predictor's training and selection lineage to the run. Abort before evaluation on an identity mismatch or test molecule overlap with fitting, normalization, model selection or tuning. These groups exercise the pipeline at eight geometries. Published results from earlier DeepXTB experiments on these molecules are already visible.

Each pair uses identical ordered atoms and coordinates in bohr, neutral singlet nonperiodic GFN2-xTB, zero electronic temperature, internal energy in Hartree, one CPU thread and CPU FP64 SCC. Use the same exact native library, request flags, BLAS/ISA, thread placement and resolved SCC settings in both arms. SCC uses modified Broyden with history 8 and damping 0.4, cap 500, charge tolerance `1e-10` and energy tolerance `1e-12 Hartree` from the tighter [CPU reference settings](force-training-validation.md) exercised in the [force contract](../tests/test_force_gradient_contract.py). Freeze the exact setup in the run manifest before timing.

- `default` uses the released backend's fresh default initial state.
- `learned` runs the frozen predictor once per call on the geometry, elements, total charge and multiplicity, converts the output using the #121 contract and injects it into an independent native solve. The first timed profile uses CUDA FP64 for NN inference. A CPU FP64 inference profile, if run, uses its own paired default rows and report.
- `oracle` starts with the first manifest test frame in each group. Export a strict default solve's converged state and re-inject it in a new native context using the same settings. Run these two diagnostics after the timed evaluation. Record generation and replay as separate attempts with their source identity. Exclude oracle results from performance aggregates and model selection.

Run each attempt in a new context with no predecessor, including when repeating the same geometry. The released input contract must establish that the supplied state reaches the first native SCC step. Any diagnostic callback must observe state without changing the Hamiltonian or energy. Request energy and a comparable final electronic state. If forces are evaluated, use a separate profile with identical native force requests in both arms and the force gate below.

## Physical agreement

A pair is comparable only after both attempts converge with successful native status and finite requested outputs and both satisfy the same representation, basis, atom/channel order and electronic state checks. Compare final outputs at the same geometry using maximum absolute component differences and zero relative tolerance.

| Quantity | Absolute tolerance |
| --- | ---: |
| Total internal energy | `1e-9 Hartree` |
| Cartesian force, when requested | `1e-9 Hartree/bohr` |
| AO density, when exported in the same AO basis and channel convention | `1e-8` in the published AO-density convention |
| Native reduced state, if used for final comparison | `1e-8 e` for shell charge or spin, `1e-8 e·bohr` for dipole components and `1e-8 e·bohr²` for quadrupole components, for each component the published state contract includes |

Energy and force reuse the fixed absolute gates for native CPU SCC and GPU artifact replay in [#116](gpu-force-artifact-validation.md#predetermined-numerical-gates). The electronic-state limits are predeclared evaluation thresholds, independent of the solver's stopping criteria. They use the numerical scale of the existing `1e-8` charge tolerance, with two additional decimal orders requested from the solver. The same-path [repeated AO snapshot test](../tests/test_frozen_baseline.py) uses `1e-10` absolute as a repeatability gate. For different starts, compare the versioned final state actually exported by the backend, specify each field and unit in the manifest, and describe coverage accordingly. Require the complete declared comparable state for a same-state result. Apply the #121 electron-count and spin checks using the published conventions, including AO overlap where required.

Record valid convergence with any failed agreement check as `different_final_state` with the failing fields and deltas. This flags a possible branch change for diagnosis. If final state is unavailable, retain convergence and energy observations and mark state equivalence `unavailable`. No such pair qualifies for a same-state speed comparison. A failed oracle replay is retained as evidence without replacing either primary route.

## Timing and failures

Warm up each arm twice per frame in separate fresh contexts with the same measurement boundary and request profile. Then collect 30 measured pairs per frame. Alternate route order by frame ordinal plus repeat index, starting default-first at zero. Use the frozen frame order and the same exclusive compute allocation and CPU affinity throughout a profile, with serial attempts and no other workload on the inference device. Retain warmup status and durations separately. A warmup failure never removes a frame or changes the number or order of measured attempts.

Use a monotonic host clock (`perf_counter_ns`). Start with validated host coordinates and a loaded predictor, before creating the native context or performing route-specific work. Stop when the synchronous SCC call has returned and the requested results are available in owned host storage. The interval includes native context/setup and result copy for both arms. The learned route also includes geometry features, host-to-device transfer, one forward pass, device-to-host transfer, output validation and native initial-state construction. Synchronize CUDA before starting a learned measurement and complete all required CUDA work within its interval. Time process/setup and model load/device placement separately once and record what was cached. Do not cache per-frame features or predictions across attempts. Reporting and disk serialization take place after the timed interval. If residual tracking requires extra instrumentation, collect it in a separate diagnostic replay for both arms and label its timing separately.

**Pre-measurement amendment for the first native run:** `NativeSCCBridge.gfn2_scc_state_singlepoint` destroys its fresh native context before it returns. Its public return boundary cannot separate teardown from result ownership. Therefore this profile includes fresh-context destruction in both arms' timed interval. The protocol manifest must declare `native_context_destruction_included: true`. No result measured under this boundary may be described as excluding teardown. This amendment precedes the first timed cohort run.

Use instrumented wall time for ordinary stage timestamps where available. Label any device event durations with their clock and scope and keep them out of sums with overlapping host intervals. Retain primary measured wall time, including spent time to rejection or timeout, as the end-to-end observation. Record the workload, timeout, CPU/GPU identifiers, affinity, clock/synchronization boundaries and actual placement.

There are no retries or automatic fallback in the timed profile. Record invalid input, nonconvergence, native error, timeout, runner failure and results that never started; preserve process exit status and any partial output. A diagnostic retry follows the measured schedule and has a separate phase, parent attempt ID, reason and elapsed time. Runtime failures and physical disagreement stay in coverage denominators. Never promote an oracle or a later retry into the first-attempt comparison.

## Records and reporting

Freeze a versioned `protocol.json` before measurement, with expected groups, frame IDs and structure digests, actual split/artifact identities, model-selection lineage, execution and benchmark settings, representation and observation versions, tolerances, ordered schedule, and exact command. Save `run.json` with the protocol digest, executed DeepXTB commit and lock hash, xTBloom source/ABI/header/shared-library and provider identity, Python/PyTorch/accelerator runtime versions, machine and allocation, start/end timestamps and exit status. Save raw row digests in the report.

Write JSONL with one row per attempt and one paired summary row per scheduled pair. Use JSON `null` and an availability/reason field for missing values. Reject duplicate/unknown identifiers, configuration mismatches and nonfinite success values during offline evaluation.

| Record | Required fields |
| --- | --- |
| Attempt | `attempt_id`, `phase`, `profile`, `frame_id`, `group_id`, `structure_sha256`, `natom`, `charge`, `multiplicity`, `repeat`, `order`, `route`, `initial_state_source`, `initial_state_sha256` where available, `attempt_status`, `failure_stage`, `reason`, `parent_attempt_id`, `scc_attempts`, `native_status`, `scc_converged`, `scc_iterations`, `first_residual`, `residual_trace`, `energy_hartree`, `forces_hartree_per_bohr` if requested, `final_state` or its hashed artifact reference, `wall_ns`, optional stage durations. Residuals carry iteration, native kind, norm and unit. Run and protocol digests bind every row to its configuration. |
| Pair | `profile`, `frame_id`, `group_id`, `repeat`, both attempt IDs and outcomes, `comparison_status`, absolute maxima for energy, force and each state field, failure or unavailability reasons, default and learned iteration counts, their signed difference (learned minus default), both wall times and their ratio (default divided by learned). Pair outcomes and comparable metrics are derived offline from the attempt rows. |

Report scheduled and reached counts, per-route strict convergence and failure coverage, and same-state paired coverage, at attempt, frame and molecule levels. Show per-frame medians of paired iteration deltas and time ratios and per-arm median, IQR and p95 latency from the raw repeats, with the linear-interpolation quantile convention. Report all-attempt timing including failures alongside same-state paired timing. Use one per-frame summary for a within-molecule median and show both molecules explicitly. The 30 repeats measure timing variation on each frame. The chemical cohort contains two independent molecules. List equal or increased iteration counts, equal or slower measured performance, and every state mismatch or failure alongside positive outcomes.

Deliver paired iteration and wall-time plots by molecule, plus a final-error table with each frame's maximum observed differences across comparable executed attempts and all failure counts. If native residuals are available, plot the first manifest frame per molecule using the first paired diagnostic attempt and report the norm; leave missing series marked unavailable. Release the exact run and offline aggregation commands with the runner. Keep any offline prediction errors in a separate report.

The raw runner is invoked as follows from a clean exact checkout on a Slurm compute node, with the process pinned to one CPU core (`taskset -c CORE_ID`), `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `XTBLOOM_CPU_ISA=baseline`:

```text
python -m deepxtb.initial_state_pair GEOMETRY_MANIFEST LABEL_MANIFEST BUNDLE_MANIFEST \
  --library LIBXTBLOOM_SO --native-header XTBLOOM_H --output NEW_OUTPUT_DIRECTORY \
  --code-commit EXACT_DEEPXTB_SHA
```

`run.json` status `COMPLETE` means the scheduled runner finished; it does not mean every attempt converged or that the learned route is faster. `FAIL` records a runner or comparison failure and retains attempted and not-started rows where possible. The paired final-state comparison covers the published reduced GFN2 v1 state. AO-density equivalence is `UNAVAILABLE` on this route. Use same-state coverage and the full negative-result counts before making any performance claim.
