# Native SCC and force capabilities

The validated reference is nonperiodic, zero-temperature GFN2-xTB with CPU
FP64 SCC and a CPU FP64 radial model. The GPU energy reference uses the same
CPU SCC with a CUDA FP64 radial/smooth V2 NN; its required numerical and training
gates are documented in [GPU energy validation](gpu-energy-validation.md).
The CPU reference build pins xTBloom
`2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3` and checks the base C ABI v1.
DeepXTB also needs the separate experimental external-energy extension from
that source revision. Use a shared library built from source with the
extension exports. The upstream install excludes the extension header.
[CPU build and library identity](native-cpu-reference.md) ·
[Native SCC initial-state boundary](native-initial-state.md) ·
[Pinned extension ABI](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/include/xtbloom/xtbloom_external_energy.h) ·
[Upstream install rules](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/CMakeLists.txt#L4931-L4936)

## Execution and derivatives

| Bridge and model placement | Corrected SCC and representation | Forward forces | Training derivatives and status |
| --- | --- | --- | --- |
| `cpu`, CPU model | CPU SCC and PyTorch callback. The verified force reference uses built-in radial geometry and `pdm-smooth-trace-v2` with `native-shell-active-ao-v2`. CPU tests also cover the native-shell spectrum. | `native` uses the stationary native force plus the callback's geometry and projection derivatives. `finite_difference` differences full corrected SCC energies. | **Validated in the CPU reference domain.** The first energy parameter derivative uses the stationary converged-state surrogate. Force-loss backpropagation in both forward modes uses the complete-SCC difference graph, with six displaced corrected solves per atom. |
| `cpu`, CUDA FP64 smooth V2 model | CPU SCC and CUDA NN forward/backward/updates, radial geometry and active-AO V2. Blocking transfers own retained density snapshots. | `native` stationary force or complete-SCC energy differences, explicitly selected. | **Bounded energy/force reference.** Both forward force modes retain complete-SCC finite-difference parameter backpropagation. H/C/N/O neutral singlets; explicit GPU reload/prediction and portable numeric artifacts. See the [Slice C gates and evidence](gpu-force-artifact-validation.md). |
| `cpu`, legacy CUDA spectrum model | CPU SCC and a CUDA PyTorch callback. AO inputs move to the model device, and the potentials return to the host. | Same callback algorithms. The historical hybrid fixture requests a native forward force. | **Experimental.** The fixture checks backward connectivity through a joint loss; numerical force derivatives for this configuration are unvalidated. |
| `cuda-host-staged` | A CUDA context routes synchronous corrected SCC through its CPU cache when a host callback is installed. Its uncorrected baseline uses a separate CPU context from the same loaded library, with the same GFN2, FP64 and SCC settings. PyTorch can run on CPU or CUDA. Asynchronous callback enqueue is unsupported. | Same callback algorithms. | **Experimental.** The fixture exercises the energy graph. Force derivatives are unvalidated. A missing CPU reference context or failed baseline rejects the pair. |
| `cuda-device` | Native CUDA SCC and device evaluator, with built-in radial geometry and diagonal native-shell projection. No Python callback in the SCC loop. | In `self_consistent`, `native` requests the device stationary force and `finite_difference` differences corrected CUDA SCC energies. The pinned native force code propagates overlap seeds through the integral reverse and adds explicit radial geometry derivatives. | **Experimental.** `device_training=True` enables native parameter-gradient download. The current force-training entry uses native analytic forward forces and a backward-only complete-SCC difference graph. It selects that forward path even when the bridge was constructed with `force_mode="finite_difference"`. There is no analytic mixed parameter-force derivative or current numerical certification for either CUDA force path. |

The CPU callback accepts the legacy native-shell eigenspectrum, the fixed
`deeptab` 108-function projection, and the smooth native-shell references with
their matching configurations. Smooth V1 requires a uniform AO count. Smooth
V2 uses each atom's active AO count and requires CPU SCC. It accepts a CPU model
or a homogeneous FP64 CUDA model. GPU force-loss derivatives use the separately
validated complete-SCC difference reference, with explicit mode/step/counts.
The CUDA device evaluator uses diagonal projected charge and spin values.
It rejects both smooth variants and custom geometry builders. Use
`projection_mode="native-shell"` and set `electronic_dim` to twice the
projection width, with widths from 1 to 32. The adapter uploads FP64
checkpoints and the fixtures below use
`.double()`. Alternative precision has no derivative-validation record here.
[DeepXTB bridge](../deepxtb/native_bridge.py) ·
[Pinned checkpoint layout](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/backends/cuda/external_energy_device_evaluator.cu#L73-L81) ·
[Pinned device descriptor](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/backends/cuda/external_energy_device_evaluator.cu#L251-L325) ·
[Pinned device force assembly](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/backends/cuda/gfn2_energy_force_execution.cu#L1424-L1505) ·
[Pinned context dispatch](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/api.cpp#L842-L872) ·
[Host-staged baseline regression](../tests/test_host_staged_baseline.py)

For host staging, `scc_backend="cpu-host-staged"` identifies the corrected
solve; `baseline_scc_backend="cpu"` identifies the callback-free reference.
`context_backend` and `baseline_context_backend` distinguish the CUDA and CPU
contexts. Paired results also retain baseline SCC convergence, status and
iteration counts. A callback-free diagnostic solve on this bridge uses the
same CPU reference context. CUDA device mode retains a CUDA baseline, reported
as `baseline_scc_backend="cuda"`.

Host staging requires `XTBLOOM_CPU_ISA=baseline` before bridge construction.
The pinned dependency's CUDA-context CPU cache uses baseline ISA, whereas an
explicit CPU context resolves its ISA from that environment variable (unset
means `auto`, which can select AVX2). The bridge rejects unset or other values
before loading a library; it does not change the process environment.
[Context ISA selection](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/runtime/backend.cpp#L80-L106) ·
[CPU ISA resolution](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/src/cpu_dispatch/features.cpp#L84-L92)

Strict parameter training requires zero electronic temperature for every
backend. A nonzero-temperature native energy is a Helmholtz free energy.
Finite-temperature force derivatives, full DPA4/SeZM and native CP-SCF are
outside the validated reference. The saved-model CLI currently reconstructs
the radial CPU energy path. [Stationary energy contract](https://github.com/jinzhezenggroup/deepxtb/pull/101) ·
[CPU bundle contract](../README.md#radial-cpu-inference-bundle)

## Validation evidence

For the pinned CPU build, set `DEEPXTB_XTBLOOM_LIBRARY` to the compatible
shared library and run the focused gates from the DeepXTB checkout.

```bash
uv run --locked --no-sync pytest tests/test_backend.py::test_cpu_zero_model_reproduces_same_library_baseline \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q -s
uv run --locked --no-sync pytest tests/test_stationary_contract.py tests/test_force_gradient_contract.py \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q -s
```

The published native runs used the CPU library SHA-256
`aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73`.
The zero model reproduces same-build neutral singlet H₂ energy. The force
contract compares neutral singlet CO and H₂O with re-solved SCC at multiple
coordinate and parameter steps and two SCC tolerance pairs. At a coordinate
step of `1e-4 bohr`, the maximum force-only directional parameter-gradient
error was `5.27e-12` for difference forward and `4.07e-12` for native forward
under the declared loss. The validation records specify the molecule
geometries, model, tolerances, units and solve counts.
[Zero model and build](native-cpu-reference.md#preflight-and-run-the-zero-correction-check) ·
[Mixed-element CPU projection validation](https://github.com/jinzhezenggroup/deepxtb/pull/98) ·
[Energy gradient validation](https://github.com/jinzhezenggroup/deepxtb/pull/101) ·
[Force gradient validation](https://github.com/jinzhezenggroup/deepxtb/pull/102)

The upstream extension PR reports real RTX 5090 smoke runs with a CUDA 12.9
build. It reports host staging, device SCC energy, analytic device force and
finite parameter-gradient tensors. The public report lacks the CUDA library
hash, exact run commands and independent force or mixed-derivative numerical
comparisons for reproducing those results with this DeepXTB revision.
Reproducible native CUDA SCC derivative certification is **UNAVAILABLE**.
[Upstream smoke record](https://github.com/jinzhezenggroup/xtbloom/pull/503) ·
[Earlier DeepXTB integration smoke](https://github.com/jinzhezenggroup/deepxtb/issues/63#issuecomment-7166812625)

On a GPU with an explicitly selected research build, the following commands
check integration with the current Python adapter. The CUDA-context tests use
neutral triplet H₂ at 1.4 bohr and zero electronic temperature with a radial
FP64 model. They request energy and check gradient connectivity. The hybrid
test uses neutral singlet H₂ at the same separation and temperature. It requests
forces as well and checks CUDA placement and a finite, nonzero gradient.
[Fixture source](../tests/test_backend.py) · [Native test gates](../tests/README.md)

```bash
uv run --locked --no-sync python -m deepxtb.native_doctor --kind cuda --require-device-symbols --json
XTBLOOM_CPU_ISA=baseline uv run --locked --no-sync pytest tests/test_backend.py tests/test_host_staged_baseline.py -m native_cuda \
  --require-native --native-cuda-library "$DEEPXTB_XTBLOOM_CUDA_LIBRARY" -q -rs
uv run --locked --no-sync pytest tests/test_backend.py -m native_cpu_cuda \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q -rs
```

Set `DEEPXTB_XTBLOOM_CUDA_LIBRARY` for either CUDA context route. The doctor
checks loadable symbols and the base ABI without running SCC. Configure both
the selected library and CUDA runtime for the marked tests. A skipped test,
successful ABI preflight or build alone provides no GPU runtime evidence.

The smooth V2 GPU energy gate uses a CPU library and CUDA PyTorch, independently
of either native CUDA context route:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --locked --no-sync pytest \
  tests/test_smooth_gpu.py tests/test_mixed_ao_gpu.py tests/test_gpu_train_cli.py \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q -s
```

This gate checks independent smooth-trace identities, CPU/GPU parity,
multi-step independently re-solved SCC energy derivatives, ragged retained
graphs, strict failures, and actual GPU NN forward/backward/optimizer execution.
See [the detailed scope and evidence](gpu-energy-validation.md). It does not
certify GPU forces or saved-model reconstruction/prediction by itself; those
use the separate [Slice C acceptance](gpu-force-artifact-validation.md).

## CPU provider runtime compatibility

The published OpenBLAS reference remains the supported CPU build. One exact
MKL research build is rejected before native loading after reproduced
SIGSEGV failures, despite valid initializer layouts. This restriction does not
classify every MKL build or certify unlisted libraries. See the
[runtime failure record and diagnostic command](native-runtime-diagnostics.md).
