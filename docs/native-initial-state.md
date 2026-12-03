# Native SCC initial-state boundary

The ordinary DeepXTB bridge still rejects `warm_start`; the public xTBloom
`FRESH`/`WARM` contract only reuses a compatible converged checkpoint from the
same context. A separate opt-in state-I/O entry is now available in the
published DeepXTB xTBloom fork. It accepts the versioned reduced GFN2 state
described below for the bounded CPU path. [Native bridge](../deepxtb/native_bridge.py)

## Published xTBloom behavior

The pinned xTBloom v0.2.3 and public `main` at `65b4b59` expose `FRESH` and
`WARM` in `xtbloom_compute_options_t`. `FRESH` builds the default SAD multipole
state. `WARM` consumes the previous fully converged compatible checkpoint from
the same context. A `WARM` request on the first call, after a change in topology
or compute policy, or after a failed or unconverged call returns
`XTBLOOM_STATUS_INVALID_ARGUMENT`. [Pinned C API](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/include/xtbloom/xtbloom.h#L512-L563) · [Public main C API](https://github.com/jinzhezenggroup/xtbloom/blob/65b4b59a4cadd407993dc43a5565102c397889f2/include/xtbloom/xtbloom.h#L514-L565)

The pinned CPU execution sequence is

```text
WARM  -> restore_warm_checkpoint()         ┐
FRESH -> initialize_sad_multipole_state()  ┘
         -> initialize_scc_driver_state_cpu()
         -> native SCC Hamiltonian and eigensolve
```

The CPU implementation selects one of those two initialization paths before
entering the SCC driver. The external-energy callback then receives a read-only
density and adds its potential after native Hamiltonian assembly. [CPU initialization](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/runtime/gfn2_cpu_execution.cpp#L1547-L1559) · [Callback order](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/model/gfn2/scc_driver.cpp#L3263-L3277)

The internal GFN2 mixer state contains spin-channel shell charges, atomic
dipoles and atomic quadrupoles. Atomic charge is reconstructed from shell
charge. A future import API must preserve the basis, shell, atom and spin
ordering and the valence-electron convention used by xTBloom.
[GFN2 mixer fields](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/model/gfn2/scc_mixer.cpp#L10-L31) · [Shell-to-atom reduction](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/model/gfn2/scc_driver.cpp#L2868-L2899)

`capture_baseline_snapshot()` captures owned uncorrected inputs after a strict
converged solve for the fixed-density correction graph. The snapshot has no
native import entry point. [Baseline snapshot contract](feedback-protocol.md#owned-uncorrected-baseline-inputs)

## Upstream handoff

The upstream proposal covers nonperiodic CPU FP64 GFN2-xTB and a versioned
reduced-state input containing those three mixer fields. The transaction would
validate shape, finite values, topology, order, charge and spin before copying
the state into the workspace. A matching converged-state export would supply
training labels and an oracle replay. A read-only first-step observation would
verify that the native Hamiltonian used the imported state. [xTBloom #570](https://github.com/jinzhezenggroup/xtbloom/issues/570)

## Published fork path

The fork commit
[`3554cc064baed8f63b84e94d22e2c69010fa6376`](https://github.com/howhere7/xtbloom/tree/3554cc064baed8f63b84e94d22e2c69010fa6376)
adds an opt-in synchronous C API for one nonperiodic, neutral restricted
H/C/N/O GFN2-xTB molecule on CPU FP64 at zero electronic temperature. DeepXTB
exposes it through
[`NativeSCCBridge.gfn2_scc_state_singlepoint()`](../deepxtb/native_bridge.py),
which creates a fresh context, imports an optional reduced state before the
first SCC step, exports the converged state, and reports the first mixer
residual. The state layout and limits are documented in
[`gfn2-scc-state.md`](gfn2-scc-state.md). The native default, converged-state
replay, perturbed-state, and failure gates were executed against the pinned
fork/library in [#129](https://github.com/jinzhezenggroup/deepxtb/pull/129).

This does not establish CUDA state I/O, finite-temperature or unrestricted
support, broader elements, learned-predictor quality, or SCC acceleration.
Those remain under [DeepXTB #122](https://github.com/jinzhezenggroup/deepxtb/issues/122)
and [DeepXTB #123](https://github.com/jinzhezenggroup/deepxtb/issues/123).
