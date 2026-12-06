# Reduced GFN2 SCC state

`NativeSCCBridge.gfn2_scc_state_singlepoint()` exchanges caller-owned v1
states with the xTBloom fork. Select a library built at
[`3554cc064baed8f63b84e94d22e2c69010fa6376`](https://github.com/howhere7/xtbloom/tree/3554cc064baed8f63b84e94d22e2c69010fa6376)
explicitly with `library_path` or `DEEPXTB_XTBLOOM_LIBRARY`. The fork restricts
this entry point to one nonperiodic, neutral H/C/N/O singlet with CPU FP64
GFN2-xTB at zero electronic temperature. Each call creates and destroys an
independent native context with a fresh mixer and no energy callback.

```python
from deepxtb import GFN2SCCState

# With a CPU NativeSCCBridge and a StructureInput in bohr:
default = bridge.gfn2_scc_state_singlepoint(structure)
replay = bridge.gfn2_scc_state_singlepoint(structure, initial_state=default.state)

# Pack an alternative state in the same order for this structure:
start = GFN2SCCState(structure, packed_values)
trial = bridge.gfn2_scc_state_singlepoint(structure, initial_state=start)
```

The immutable `values` vector contains `nsh + 9 * natom` FP64 values in this
order, with no padding:

| Block | Layout | Unit |
| --- | --- | --- |
| Shell charges | Atom order, then `s` for H and `s,p` for C/N/O | e |
| Atom-centered dipoles | Atom order, then `x,y,z` | e·bohr |
| Atom-centered quadrupoles | Atom order, then `xx,xy,yy,xz,yz,zz` | e·bohr² |

The layout and component scales follow the fork's [v1 C API](https://github.com/howhere7/xtbloom/blob/3554cc064baed8f63b84e94d22e2c69010fa6376/docs/user-guide/c-api.md#caller-supplied-gfn2-scc-state).
The shell charges must sum to zero within `1e-8 e`. The Cartesian components
refer to the axes of `structure.positions`. The Python state binds to the
ordered element sequence and exact bohr coordinates, including the order of
atoms with identical elements. To evaluate a rotated or permuted structure,
construct a state for that structure with correspondingly transformed values.

The result contains strict SCC energy and atomic charges, with optional native
forces when requested, the exported reduced state, and `first_residual_rms`.
The residual measures the first update from the state actually used to build
the first Hamiltonian, in the native mixer's component scales. A missing API,
incompatible state or failed SCC raises before returning a state. GPU NN
prediction, label artifacts and speed measurements are separate work.

## Experimental CUDA state I/O adapter

An explicit `NativeSCCBridge(native_backend="cuda-device")` can request the
same v1 state I/O on a fresh CUDA context. It accepts only zero-temperature
GFN2 energy and atomic-charge calculations for the restricted molecular domain
above; `request_forces=True` is rejected. The state input, ordered atomic
numbers, exported state and first residual remain **host** buffers. A CUDA
predictor therefore still transfers its packed state to the host before this
call, and the native library uploads it to the device. This adapter is not a
direct GPU tensor handoff.

The published fork revision linked above supports only CPU state I/O. A
CUDA-capable fork build is required for this experimental adapter; selecting
the published CPU-only state-I/O revision or a CUDA library that rejects state
I/O raises an error rather than running CPU SCC. Real CUDA state injection,
CPU/CUDA final-state parity and end-to-end speed remain **not validated**
until the fork extension and n4 Slurm evidence for [issue #143](https://github.com/jinzhezenggroup/deepxtb/issues/143)
are published. The result metadata records `context_backend="cuda"`,
`scc_backend="cuda"`, and `scc_state_io_memory_space="host"` when this route
actually returns a strict result.

Run the native acceptance on the selected CPU library:

```bash
pytest tests/test_initial_state.py --require-native --native-library "$library" -q -s
```
