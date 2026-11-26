# Controlled energy feedback experiment (issue #96)

Slice A defines owned baseline inputs and the comparator contract. It does not
by itself establish learned accuracy or complete the issue's repeated-seed
research conclusion. The subsequent runner/report must reuse the existing
training and saved-prediction paths and bind the protocol, route, model and
dataset identities explicitly.

## Fixed question and protocol

The reviewable protocol is [feedback_protocol.json](../examples/feedback_protocol.json).
Freeze its byte hash and the exact source commit before running the comparators.
It retains the 32 SPICE DES starter frames and their whole-molecule splits,
three declared independent seeds, two epochs, batch size four and Adam learning
rate 1e-4. No tuning trials are permitted. Use the same training-only initial
offset table once per learned route, freeze those element constants, and retain
that table separately for the calibrated baseline. Validation selects the best
epoch; test labels never enter updates, offsets or selection.

Earlier one-seed pipeline results were already visible before this protocol:
the raw, calibrated and learned-SCC total MAEs were about 133.95, 0.00737 and
0.01523 Hartree. The protocol discloses that prior information. It does not claim
a previously unseen test set. There are only two held-out molecule groups; this
is a pipeline-sized experiment with limited resolution.

The five routes are:

| Route | Baseline and correction semantics |
| --- | --- |
| Raw | Same-build converged uncorrected GFN2-xTB. |
| Calibrated | Raw plus the initial training-only element offset table once. |
| Geometry only | Calibrated baseline plus an independently trained radial/conditional head; electronic encoder weights and biases are all zero and frozen. Its smaller trainable parameter count is reported. |
| Frozen baseline | Calibrated baseline plus an independently trained geometry/electronic head evaluated at **uncorrected** converged density and matching projection. No learned potential or learned energy enters baseline SCC. |
| Self consistent | Calibrated baseline plus the matched geometry/electronic head with its learned density potential fed into SCC and the stationary parameter-gradient contract from #67. |

The frozen and self-consistent routes have matching head capacity and seeds.
Each route has an independent optimizer and the same update/selection budget.
A same-checkpoint feedback toggle is only a secondary diagnostic. Geometry
only is an explicit branch suppression; it is not a capacity-matched proof that
electronic inputs are unnecessary.

## Owned uncorrected baseline inputs

`NativeSCCBridge.capture_baseline_snapshot(structure)` performs one real strict
CPU SCC solve using an observer callback. At every potential phase it leaves
the Hamiltonian unchanged, and at every energy phase it returns exactly zero
correction. It does not evaluate the NN. A final energy-phase callback copies
the raw density, spin density, shell projection, active AO counts and radial
geometry features. Unconverged results fail before a snapshot is returned.

The supported surface is CPU FP64, zero temperature, internal energy, radial
geometry and `pdm-smooth-trace-v2` / `native-shell-active-ao-v2`. The default
radial cutoff is six bohr. A safe bundle's explicitly reconstructed radial
callable carries its saved cutoff; arbitrary geometry callables are rejected.
The identity binds native library SHA-256, actual SCC settings, descriptor
parameters, projection width, radial settings and dtype. No private C pointer
or machine-specific library path is used as identity.

`FrozenBaselineSnapshot` stores numeric arrays in owned read-only memory and
returns copies of its JSON metadata/identity. Its density and projection remain
valid after another solve or bridge closure. `correction_energy(model,
structure, expected_identity=...)` computes an ordinary explicit parameter
graph at the fixed uncorrected inputs, including `model.element_constants`
exactly once. `total_energy(...)` adds only the raw snapshot energy. Neither
method runs SCC or provides coordinate/force derivatives.

`bridge.frozen_baseline_torch(..., snapshot=...)` exposes the same energy graph
with explicit route/mode and native solve counts. Omitting the snapshot captures
one; supplying a snapshot performs no native solve. Structures, molecular
states, dtype, representation and requested input identity must match exactly.
A detached corrected density or an ordinary `BackendResult` is not a snapshot
and has no accepted import route. This in-memory API is not a generic public
snapshot-file format; caller-created arrays with fabricated provenance are not
native evidence.

## Reload and reporting contract

A plain radial inference bundle is always an SCC model. Frozen/geometry routes
must not be silently served through the ordinary `predict_cli`. The experiment
runner must bind an explicit comparator sidecar to each internal head artifact,
including its route, protocol hash, calibration provenance and weight/config
hashes, and reject sidecar/model mismatches on reload. Reconstruct the same route
in a fresh process before comparing saved predictions.

Every requested frame, route and seed must appear, including failures. Report
total/per-atom energy errors, within-molecule relative energies, per-route
coverage, common-success comparisons, SCC iterations and native work/time.
Paired uncertainty uses whole molecule groups and seed variation; correlated
conformers are not independent replicates. With two test groups and three
seeds, broad effectiveness or equivalence is not resolved. Preserve all null,
negative and failed results and allow the conclusion `insufficient_evidence`.
Saved hashes and predictions must support offline table recomputation.

## Validation boundary

Portable tests check ownership, immutable storage, rejected incompatible
inputs, single-counted offsets and independent fixed-density parameter
differences. Native tests compare the zero observer against the callback-disabled
same-library baseline, prove the frozen/corrected inputs are distinct, retain
snapshots after solve/close, reject a one-iteration unconverged baseline and
check parameter differences at multiple step sizes. They are not accuracy,
force, CUDA, finite-temperature or DPA4 validation.
