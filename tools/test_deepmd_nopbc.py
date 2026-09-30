"""Smoke-test DeepMD-kit's non-periodic example with the private DeepXTB bridge.

The DeepMD example stores coordinates in Angstrom and energies/forces in the
usual DeepMD eV/eV-per-Angstrom convention.  xTBloom's low-level API uses
bohr/Hartree, so this script performs only that explicit unit conversion and
does not modify the source dataset.  The default zeroed model is intentional:
it verifies that the CUDA device-side DeepXTB path reproduces the xTBloom
baseline while exercising the native SCC/device-model plumbing.  The
``--nonzero-model`` option additionally uses a seeded, small-amplitude random
correction to confirm that finite NN energy is injected into SCC.

Run this script on a GPU through Slurm, for example::

    srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
      --time=00:10:00 bash -lc \
      'LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH \
       PYTHONPATH=$DEEPXTB_ROOT \
       python $DEEPXTB_ROOT/tools/test_deepmd_nopbc.py'

The odd-electron C3H3O4 and C4H3O1 systems are assigned multiplicity 2;
the data files do not carry charge/multiplicity metadata, so this is an
explicit neutral-radical test assumption rather than a claim about the
original reference calculation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    NativeSCCBridge,
    StructureInput,
    resolve_native_library,
)

ANGSTROM_TO_BOHR = 1.8897259886
EV_TO_HARTREE = 1.0 / 27.211386245988
KELVIN_TO_HARTREE = 3.166808578545117e-6


def _atomic_numbers(system_dir: Path) -> np.ndarray:
    """Map DeepMD type indices through ``type_map.raw`` to atomic numbers."""

    type_indices = np.loadtxt(system_dir / "type.raw", dtype=np.int32)
    symbols = (system_dir / "type_map.raw").read_text().split()
    numbers = {"H": 1, "C": 6, "N": 7, "O": 8}
    try:
        type_numbers = np.asarray(
            [numbers[symbol] for symbol in symbols], dtype=np.int32
        )
    except KeyError as exc:
        raise ValueError(
            f"{system_dir.name}: this smoke test only maps H/C/N/O, got {symbols}"
        ) from exc
    if type_indices.ndim != 1:
        raise ValueError(f"{system_dir.name}: type.raw must be one-dimensional")
    if (
        type_indices.min(initial=0) < 0
        or type_indices.max(initial=0) >= type_numbers.size
    ):
        raise ValueError(f"{system_dir.name}: type.raw contains an invalid type index")
    return np.ascontiguousarray(type_numbers[type_indices], dtype=np.int32)


def _test_model(nonzero: bool) -> DeepXTBDPA4Model:
    """Return a deterministic zero or small-amplitude model for smoke tests."""

    torch.manual_seed(7)
    model = DeepXTBDPA4Model(
        geometry_dim=19,
        electronic_dim=2,
        hidden_dim=16,
        output_scale=1.0e-3 if nonzero else 1.0,
    )
    if not nonzero:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
    return model


def _one_frame(
    system_dir: Path,
    frame_index: int,
    *,
    library: str,
    max_scc_iterations: int,
    electronic_temperature: float,
    nonzero_model: bool,
) -> dict[str, object]:
    """Evaluate one frame and return JSON-serializable diagnostics."""

    atomic_numbers = _atomic_numbers(system_dir)
    coordinates = np.load(system_dir / "set.000/coord.npy", mmap_mode="r")
    reference_energy = np.load(system_dir / "set.000/energy.npy", mmap_mode="r")
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 * atomic_numbers.size:
        raise ValueError(
            f"{system_dir.name}: unexpected coord.npy shape {coordinates.shape}"
        )
    if frame_index < 0 or frame_index >= coordinates.shape[0]:
        raise IndexError(f"{system_dir.name}: frame {frame_index} is out of range")
    positions = np.asarray(
        coordinates[frame_index].reshape(atomic_numbers.size, 3), dtype=np.float64
    ) * ANGSTROM_TO_BOHR
    # xTBloom validates electron-count parity.  With neutral charge, an odd
    # number of electrons needs an odd number of unpaired electrons; doublet
    # is the minimal explicit choice for these metadata-free example files.
    multiplicity = 1 if int(atomic_numbers.sum()) % 2 == 0 else 2
    model = _test_model(nonzero_model)
    bridge = NativeSCCBridge(
        model,
        library_path=library,
        native_backend="cuda-device",
        max_scc_iterations=max_scc_iterations,
        charge_tolerance=1.0e-5,
        energy_tolerance=1.0e-7,
        electronic_temperature=electronic_temperature,
    )
    try:
        structure = StructureInput(
            atomic_numbers,
            positions,
            charge=0.0,
            multiplicity=multiplicity,
        )
        baseline = bridge._compute_native(
            structure, callback_enabled=False, request_forces=False
        )
        corrected = bridge._compute_native(
            structure, callback_enabled=True, request_forces=False
        )
    finally:
        bridge.close()
    return {
        "system": system_dir.name,
        "frame": frame_index,
        "natom": int(atomic_numbers.size),
        "charge": 0.0,
        "multiplicity": multiplicity,
        "reference_energy_eV": float(reference_energy[frame_index]),
        "reference_energy_Hartree": (
            float(reference_energy[frame_index]) * EV_TO_HARTREE
        ),
        "baseline_energy_Hartree": baseline.energy,
        "device_energy_Hartree": corrected.energy,
        "device_minus_baseline_Hartree": corrected.energy - baseline.energy,
        "scc_iterations": int(corrected.metadata["scc_iterations"]),
        "scc_converged": bool(corrected.metadata["scc_converged"]),
        "native_callback": bool(corrected.metadata["native_callback"]),
        "model": "seeded-small-amplitude" if nonzero_model else "zero",
        "callback_metadata": corrected.metadata["callback_metadata"],
    }


def main() -> int:
    """Parse arguments, run selected systems, and print one JSON result each."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="DeepMD data root; defaults to DEEPXTB_DEEPMD_DATA_ROOT",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="CUDA xTBloom library; defaults to DEEPXTB_XTBLOOM_CUDA_LIBRARY",
    )
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--max-scc-iterations", type=int, default=1000)
    parser.add_argument(
        "--nonzero-model",
        action="store_true",
        help="use seeded small-amplitude random weights instead of zero weights",
    )
    parser.add_argument(
        "--electronic-temperature",
        type=float,
        default=300.0,
        help=(
            "electronic temperature in kelvin; converted to k_B*T Hartree "
            "for the private bridge (300 K matches xTBloom's public default)"
        ),
    )
    parser.add_argument(
        "--system",
        action="append",
        dest="systems",
        help="system directory name; repeat to select a subset (default: all)",
    )
    args = parser.parse_args()
    data_root = args.data_root or (
        Path(os.environ["DEEPXTB_DEEPMD_DATA_ROOT"])
        if os.environ.get("DEEPXTB_DEEPMD_DATA_ROOT")
        else None
    )
    if data_root is None:
        parser.error(
            "set --data-root or DEEPXTB_DEEPMD_DATA_ROOT; refusing a "
            "developer-specific default path"
        )
    try:
        library = resolve_native_library(args.library, kind="cuda")
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    names = args.systems or ["C1H4O2", "C3H3O4", "C4H3O1"]
    failed = False
    for name in names:
        system_dir = data_root / name
        try:
            result = _one_frame(
                system_dir,
                args.frame,
                library=str(library),
                max_scc_iterations=args.max_scc_iterations,
                electronic_temperature=(
                    args.electronic_temperature * KELVIN_TO_HARTREE
                ),
                nonzero_model=args.nonzero_model,
            )
        except Exception as exc:  # Keep the other systems diagnostically useful.
            failed = True
            result = {
                "system": name,
                "frame": args.frame,
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        print(json.dumps(result, sort_keys=True), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
