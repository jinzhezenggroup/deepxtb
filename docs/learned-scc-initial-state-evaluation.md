# Paired SCC initial-state evaluation protocol v1

## Offline row audit

Given a raw-runner directory containing `protocol.json`, `run.json`, `attempts.jsonl` and `pairs.jsonl`, independently verify every scheduled attempt and paired value and write machine-readable summaries:

```bash
python -m deepxtb.initial_state_report /path/to/raw-run --output /path/to/new-report
```

The command checks file identities, split isolation, schedule and IDs, native success fields, finite reduced-state components, and pair differences reconstructed from attempt rows. It writes `summary.json` and `final-errors.csv`; failed attempts remain in coverage and missing measurements are blank in CSV. A later #123 slice supplies plots and the interpretation report.

This protocol fixes the first evaluation for [#123](https://github.com/jinzhezenggroup/deepxtb/issues/123) before collecting test results. [#121](https://github.com/jinzhezenggroup/deepxtb/issues/121) supplies the native initial-state and observation contract. [#122](https://github.com/jinzhezenggroup/deepxtb/issues/122) supplies a reloaded FP64 predictor and its split and selection provenance. The raw-runner slice records native attempts; offline schema validation, plots and final interpretation remain separate deliverables.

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
