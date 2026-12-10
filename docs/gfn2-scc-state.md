# Reduced GFN2 SCC state

`NativeSCCBridge.gfn2_scc_state_singlepoint()` exchanges caller-owned v1
states with upstream xTBloom (`xtbloom_compute_gfn2_scc`). Select a CPU library
built at
[`f66420b86e7f791ef992209a6a91b92400b1493f`](https://github.com/jinzhezenggroup/xtbloom/tree/f66420b86e7f791ef992209a6a91b92400b1493f)
or a newer pinned `main` commit explicitly with `library_path` or
`DEEPXTB_XTBLOOM_LIBRARY`. DeepXTB currently scopes this Python entry point to
one nonperiodic, neutral H/C/N/O singlet with CPU FP64 GFN2-xTB at zero
electronic temperature. Each call creates and destroys an independent native
context with a fresh mixer and no energy callback.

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

The layout and component scales match upstream xTBloom's [reduced GFN2 SCC state v1 C API](https://github.com/jinzhezenggroup/xtbloom/blob/f66420b86e7f791ef992209a6a91b92400b1493f/include/xtbloom/xtbloom.h).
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

Run the native acceptance on the selected CPU library:

```bash
pytest tests/test_initial_state.py --require-native --native-library "$library" -q -s
```
