# DeepXTB

**DeepXTB** is a research codebase for machine-learned electronic-structure acceleration and modeling on top of [xTBloom](https://github.com/jinzhezenggroup/xtbloom) (GFN2-xTB).

The primary focus of the current repository is **geometry-only SCC initial-state prediction**: training `O(3)`-equivariant neural networks to predict converged GFN2-xTB reduced electronic states (shell charges, atomic dipoles, and atomic quadrupoles) directly from molecular geometry, with fast CPU inference kernels and provenance-tracked native xTBloom evaluation.

> **Project status:** Research codebase. The initial-state prediction pipeline, models, and native xTBloom state I/O are currently scoped to **nonperiodic, neutral H/C/N/O singlets** under **CPU FP64 GFN2-xTB at zero electronic temperature**. Offline state accuracy does not imply end-to-end SCC speedup; broader chemical domains, charged/open-shell species, periodic systems, and full self-consistent energy correction models remain experimental or unvalidated.

---

## Key Features

- **Reduced GFN2 SCC State Contract (`GFN2SCCState`)**: Immutable, geometry-bound representation of xTBloom's v1 reduced state (`shell charges`, `atomic dipoles`, `atomic quadrupoles`) with strict charge-conservation and finiteness checks.
- **Equivariant Initial-State Architectures**:
  - `local-equivariant-v2` (`LocalEquivariantV2InitialStateModel`): Multi-layer `L=0,1,2` Cartesian `O(3)`-equivariant message passing with interleaved all-pairs screened electrostatic layers (Klopman-Ohno `1/r` + learnable Yukawa-screened latent monopoles), learned capacitance-weighted charge neutrality, and batched GPU training.
  - `local-equivariant-v1` (`LocalEquivariantInitialStateModel`): Local `L=0,1,2` Cartesian `O(3)`-equivariant message passing with smooth cosine cutoff and strictly symmetric, traceless quadrupoles.
  - `baseline-v1` (`GeometricInitialStateModel`): Historical pairwise baseline retained for replay and comparison.
- **Fast CPU Inference Backends**: Reference PyTorch FP64, sparse-edge NumPy (`fp64`/`fp32`), and a fused C++17 AVX2+FMA CPU kernel (`deepxtb/csrc/local_equivariant_infer.cpp`) that always returns strict `float64` `GFN2SCCState` objects with exact zero-sum shell charges.
- **Provenance-Tracked Data, Training & Evaluation**:
  - Versioned DATA01 geometry manifests (`deepxtb.scc_geometry`) with whole-molecule disjoint train/validation/test splits.
  - Strict native label generation (`deepxtb.state_labels` and resumable `deepxtb.state_label_shards`).
  - Safe, pickle-free portable model bundles (`manifest.json` + `weights.npz`).
  - Paired default-vs-learned native evaluation and offline auditing (`deepxtb.initial_state_pair`, `deepxtb.initial_state_figures`).

---

## Installation

DeepXTB requires **Python 3.11+**, NumPy, and PyTorch.

Using [`uv`](https://docs.astral.sh/uv/) with the locked environment:

```bash
uv sync --locked
```

Or with `pip` in an existing Python 3.11+ environment:

```bash
pip install -e ".[dev]"
```

### Native xTBloom Backend (Optional)

Pure-Python modeling, offline training, and portable tests run without the native library. Exporting real GFN2-xTB state labels or running paired native SCC evaluation requires a CPU shared library built from upstream [jinzhezenggroup/xtbloom](https://github.com/jinzhezenggroup/xtbloom) (commit `f66420b86e7f791ef992209a6a91b92400b1493f` or newer for the public v1 GFN2 SCC initial-state C ABI).

See [docs/native-cpu-reference.md](docs/native-cpu-reference.md) for the clean build procedure, then point DeepXTB to the compiled library and run the preflight check:

```bash
export DEEPXTB_XTBLOOM_LIBRARY=/path/to/libxtbloom.so
uv run --locked python -m deepxtb.native_doctor --kind cpu --json
```

---

## GFN2 SCC Initial-State Prediction

### 1. Reduced State Representation

For a neutral H/C/N/O singlet with `natom` atoms and `nsh` valence shells (`s` for H; `s, p` for C/N/O), `GFN2SCCState` packs `nsh + 9 * natom` `float64` values with no padding:

| Block | Layout | Unit | Physical Constraint |
| --- | --- | --- | --- |
| Shell charges | Atom order (`H: s`; `C/N/O: s,p`) | `e` | Sum to `0` (`abs(sum) <= 1e-8 e`) |
| Atomic dipoles | Atom order (`x, y, z`) | `e·bohr` | `O(3)` vector equivariant |
| Atomic quadrupoles | Atom order (`xx, xy, yy, xz, yz, zz`) | `e·bohr²` | Symmetric, traceless `O(3)` tensor equivariant |

Full API details are documented in [docs/gfn2-scc-state.md](docs/gfn2-scc-state.md).

### 2. Prepare Geometry Cohort & Export Native Labels

Freeze a whole-molecule-disjoint DATA01 geometry cohort from the starter SPICE DES monomer subset:

```bash
uv run --locked python -m tools.import_spice_des_monomers --output outputs/spice-v1
uv run --locked python -m deepxtb.scc_geometry outputs/spice-v1/manifest.json \
  --output outputs/scc-geometries
```

Export strict CPU FP64 converged reduced-state labels with the pinned xTBloom library:

```bash
uv run --locked python -m deepxtb.state_labels \
  outputs/scc-geometries/manifest.json \
  --output outputs/scc-state-labels \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" \
  --native-source-commit 3554cc064baed8f63b84e94d22e2c69010fa6376
```

For larger datasets, use the bounded, resumable shard exporter `python -m deepxtb.state_label_shards` (see [docs/gfn2-state-labels.md](docs/gfn2-state-labels.md)).

### 3. Train an Initial-State Model

Train on CUDA FP64 with whole-molecule disjoint validation selection and resumable checkpoints:

```bash
uv run --locked python -m deepxtb.initial_state_train \
  outputs/scc-geometries/manifest.json \
  outputs/scc-state-labels/manifest.json \
  --output outputs/initial-state-run \
  --code-commit "$(git rev-parse HEAD)" \
  --device cuda:0 \
  --architecture local-equivariant-v2 \
  --num-layers 3 --cutoff 10.0 --lr-channels 8 \
  --epochs 100 --batch-size 16 --seed 17 \
  --grad-clip 1.0 --lr-schedule cosine \
  --expected-library-sha256 "$LIBRARY_SHA256" \
  --expected-source-commit 3554cc064baed8f63b84e94d22e2c69010fa6376
```

Supported architectures via `--architecture`:
- `local-equivariant-v2`: Local `L=0,1,2` equivariant message passing + all-pairs screened electrostatics (`Phi`, `E`, traceless `grad(E)`) + capacitance-weighted neutrality projection.
- `local-equivariant-v1`: Local `L=0,1,2` equivariant message passing with smooth cosine cutoff.
- `baseline-v1`: Historical pairwise baseline (default for backwards compatibility).

Training writes `history.json`, atomic checkpoints (`latest.json` for `--resume`), and a portable safe bundle in `best/manifest.json` + `best/weights.npz` loaded without `torch.load` or pickle. See [docs/gfn2-initial-training.md](docs/gfn2-initial-training.md) for all training options and bundle guarantees.

### 4. Inference & Native xTBloom Warm-Start

#### Python API (with fast C++17 / NumPy / PyTorch CPU inference)

```python
import numpy as np
from deepxtb import (
    DeepXTBDPA4Model,
    NativeSCCBridge,
    StructureInput,
    load_initial_state_bundle,
)

# Water geometry in bohr
structure = StructureInput(
    atomic_numbers=np.array([8, 1, 1], dtype=np.int64),
    positions=np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.430, 1.107], [0.0, -1.430, 1.107]],
        dtype=np.float64,
    ),
)

bundle = load_initial_state_bundle("outputs/initial-state-run/best/manifest.json", device="cpu")

# 1. Reference PyTorch FP64 prediction
state = bundle.model.predict(structure)

# 2. Optional accelerated CPU inference (for local-equivariant-v1 / v2):
#    - Sparse-edge NumPy:   state = bundle.model.predict_cpu_numpy(structure, precision="fp64")
#    - Fused C++17 AVX2:    predictor = bundle.model.compile_cpu_native(precision="fp64")
#                           state = predictor.predict(structure)

# Inject the predicted initial state into a fresh native xTBloom GFN2-xTB solve
# (NativeSCCBridge requires a placeholder model owner; state I/O never evaluates it.)
bridge = NativeSCCBridge(
    DeepXTBDPA4Model(19, 2, hidden_dim=8).double(),
    native_backend="cpu",
    projection_mode="native-shell",
)
try:
    io_result = bridge.gfn2_scc_state_singlepoint(structure, initial_state=state)
    print(
        f"Energy: {io_result.result.energy:.10f} Ha, "
        f"SCC iterations: {io_result.result.metadata['scc_iterations']}"
    )
finally:
    bridge.close()
```

#### CLI Prediction

For an unlabeled structure JSON (`atomic_numbers`, `positions_bohr`, `charge`, `multiplicity`):

```bash
uv run --locked python -m deepxtb.initial_state_predict \
  --bundle outputs/initial-state-run/best/manifest.json \
  --structure-json structure.json \
  --output outputs/prediction \
  --device cpu
```

### 5. Paired Native Evaluation

To compare fresh default SCC starts against learned initial states under strict physical-agreement gates (identical converged energy and reduced state) and end-to-end wall-time accounting:

```bash
uv run --locked python -m deepxtb.initial_state_pair \
  outputs/scc-geometries/manifest.json \
  outputs/scc-state-labels/manifest.json \
  outputs/initial-state-run/best/manifest.json \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" \
  --native-header /path/to/xtbloom/include/xtbloom/xtbloom.h \
  --output outputs/paired-eval \
  --code-commit "$(git rev-parse HEAD)"

uv run --locked python -m deepxtb.initial_state_figures \
  outputs/paired-eval --output outputs/paired-report
```

See [docs/learned-scc-initial-state-evaluation.md](docs/learned-scc-initial-state-evaluation.md) for the full protocol, numerical tolerances, and recorded baseline observations.

---

## Experimental & In-Progress Components

DeepXTB also contains early research prototypes for **self-consistent neural-network energy corrections** coupled to xTBloom's SCC loop (including projected-density descriptors, radial reference models, and experimental native callback bridges). These components are **not** a complete or production-ready self-consistent ML-xTB model; see [DESIGN.md](DESIGN.md) and [docs/native-capabilities.md](docs/native-capabilities.md) for their current design notes and capability boundaries.

---

## Development & Testing

Run the portable test suite and linter without requiring the native xTBloom library:

```bash
uv run --locked pytest -q
uv run --locked ruff check deepxtb tests
```

To run native CPU acceptance tests for the GFN2 initial-state contract:

```bash
uv run --locked pytest tests/test_initial_state.py \
  --require-native --native-library "$DEEPXTB_XTBLOOM_LIBRARY" -q
```

---

## Documentation

| Topic | Document |
| --- | --- |
| Reduced GFN2 SCC state I/O contract | [docs/gfn2-scc-state.md](docs/gfn2-scc-state.md) |
| Native state label export & sharding | [docs/gfn2-state-labels.md](docs/gfn2-state-labels.md) |
| Initial-state models, GPU training & C++ CPU kernel | [docs/gfn2-initial-training.md](docs/gfn2-initial-training.md) |
| Paired native SCC evaluation protocol | [docs/learned-scc-initial-state-evaluation.md](docs/learned-scc-initial-state-evaluation.md) |
| GPU pilot report & sizing notes | [docs/issue136-gpu-pilot.md](docs/issue136-gpu-pilot.md) |
| Building the pinned CPU xTBloom library | [docs/native-cpu-reference.md](docs/native-cpu-reference.md) |
| Starter & pilot SPICE geometry reference sets | [reference_sets/spice_des_monomers_v1/README.md](reference_sets/spice_des_monomers_v1/README.md), [reference_sets/spice_des_initial_pilot_v1/README.md](reference_sets/spice_des_initial_pilot_v1/README.md) |
| Contribution workflow & validation rules | [CONTRIBUTING.md](CONTRIBUTING.md) |
