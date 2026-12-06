# Issue #143: CUDA GFN2 initial-state evaluation

This is a **diagnostic-only** result for one RTX 5090, 11 small neutral H/C/N/O
singlet holdout geometries, and the existing 10,250-frame trained initial-state
model. It does not establish a speedup for larger molecules, batches, or another
GPU. No new model training was run for this evaluation.

## Frozen identities and method

- DeepXTB benchmark code: `127b860fe3694305e861c720fe46425c54f20bcf`.
- Published xTBloom fork code: `0bbc7d1b1ec5ff66fa7699d057b68193bc1f152d`;
  clean CUDA 12.9 / sm_120 build `libxtbloom.so` SHA-256
  `a47dd67ca7e926a6867aea04099c38463b1547279a7392c3e69eee62bb33f6a2`;
  header SHA-256 `d87f697a19bfb84733d284a611e3806f13733dcdab6b00da359bc871d8ffdf1c`.
- Frozen model bundle manifest SHA-256
  `3014e3eae1df8b55fc5a109b266ca5ec9bb7ce4f0182a0c10d3a20505bb48148`;
  geometry manifest `be26a3194638c29ce2618488c54796894effd9bbbee0d4f7c892293083780e37`;
  label manifest `2e1c9c84bb937fce55318582415f5ca514d84a65fd8936242763bad11a7a6940`.
- n4 Slurm job `2944`, one NVIDIA GeForce RTX 5090, driver `580.178.04`,
  one pinned CPU core, one BLAS thread, PyTorch FP64 CUDA prediction and native
  xTBloom FP64 SCC. Clean, locked DeepXTB environment used `uv.lock` SHA-256
  `501441a9d081265723f0fdbfeabbca8d8ed515b55ff42da9cfb283911e4ff6b8`.
- Zero electronic temperature; energy in Hartree, coordinates in bohr, GFN2-xTB
  internal energy and reduced-v1 shell charges, atomic dipoles, and quadrupoles.
  SCC uses 500 maximum iterations, charge tolerance `1e-10`, energy tolerance
  `1e-12`, and fresh contexts. Same-state gates are absolute energy `1e-9`
  Hartree and reduced-state component `1e-8`, with no relative tolerance.

The six routes interleave CPU or CUDA native SCC with default, precomputed
predicted, or online predicted starts. Each has two warmups and ten measured
repeats per frame. Full-path wall time starts after CUDA synchronization and
includes online prediction, its device-to-host transfer, a fresh native context,
state upload where applicable, SCC, output download and context teardown. It
excludes model load, precomputation, and disk output. All state I/O buffers use
HOST memory; this is not a direct GPU tensor handoff.

## Results

All six routes passed `110/110` measured attempts. All `440/440` same-backend
default/predicted pairs reached the same final reduced state; all `220/220`
CPU/CUDA default or online pairs passed the same-state gate. The maximum
CPU/CUDA difference was `3.55e-14` Hartree in energy and `1.11e-14` in one
reduced-state component. Oracle replay passed `22/22` attempts and `22/22`
same-backend state comparisons. These checks do not establish AO-density or
force equivalence.

| Route | Median full path (ms) | Median native section (ms) |
| --- | ---: | ---: |
| CPU default | 6.059 | 6.057 |
| CPU precomputed state | 5.785 | 5.784 |
| CPU online predicted state | 7.488 | 5.819 |
| CUDA default | 29.904 | 29.903 |
| CUDA precomputed state | 27.961 | 27.959 |
| CUDA online predicted state | 29.954 | 28.195 |

The median **paired** CUDA default minus CPU default time was `+23.506 ms`
(`0/110` CUDA attempts faster). CUDA online minus CPU online was `+22.667 ms`
(`0/110` faster). CUDA online minus CUDA default was `+0.207 ms`
(`50/110` faster). Online prediction itself had a median `1.729 ms` before
CUDA SCC. Thus, for this cohort and full-path timing boundary, running xTBloom
SCC on the GPU was slower than CPU SCC, and the learned start did not overcome
the cost.

The frozen protocol SHA-256 is
`c9cc10e45c91ca76d9292a0037facd6d768f97c1daa5f386c3484e0f5f0ebef1`;
the raw attempts SHA-256 is
`43264a0af9c46cb036846cba0242e80595b200e854adf97f13ab36014bd3ebbb`.
The full raw records and exact Slurm command are retained with the
[issue #143](https://github.com/jinzhezenggroup/deepxtb/issues/143)
validation checkpoint.
