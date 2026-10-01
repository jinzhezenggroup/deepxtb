"""Run a tiny end-to-end DeepXTB-SC training step on DeepMD ``nopbc`` data.

This is a training-plumbing smoke test, not a production fit.  It uses
different-size neutral structures, converts DeepMD's Angstrom/eV labels to
xTBloom's bohr/Hartree convention, fits elemental energy zeroes by least
squares against xTBloom baselines, evaluates real SCC callbacks, and performs
consecutive PyTorch optimizer updates.  A seeded random network is scaled
down by ``1e-3`` to keep the SCC iterate stable while exercising gradients
through the MLP branches.

The CUDA ``native_backend="cuda-device"`` evaluator trains energy objectives
with native parameter gradients.  Passing ``--force-training`` additionally
trains forces through complete device-SCC central differences; this is slower
than energy-only training but keeps every stencil energy on the CUDA path.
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
    fit_atomic_energy_offsets,
    resolve_native_library,
    scc_train_batch_step,
)

ANGSTROM_TO_BOHR = 1.8897259886
EV_TO_HARTREE = 1.0 / 27.211386245988
KELVIN_TO_HARTREE = 3.166808578545117e-6


def _load_frame(
    root: Path, name: str, frame: int
) -> tuple[StructureInput, float, np.ndarray]:
    """Load one DeepMD frame and convert its units to xTBloom conventions."""

    system_dir = root / name
    type_indices = np.loadtxt(system_dir / "type.raw", dtype=np.int32)
    symbols = (system_dir / "type_map.raw").read_text().split()
    symbol_to_number = {"H": 1, "C": 6, "N": 7, "O": 8}
    try:
        mapped = np.asarray(
            [symbol_to_number[symbol] for symbol in symbols], dtype=np.int32
        )
    except KeyError as exc:
        raise ValueError(f"unsupported element in {name}/type_map.raw") from exc
    atomic_numbers = np.ascontiguousarray(mapped[type_indices], dtype=np.int32)

    coordinates = np.load(system_dir / "set.000/coord.npy", mmap_mode="r")
    energies = np.load(system_dir / "set.000/energy.npy", mmap_mode="r")
    forces = np.load(system_dir / "set.000/force.npy", mmap_mode="r")
    if frame < 0 or frame >= coordinates.shape[0]:
        raise IndexError(f"{name}: frame {frame} is out of range")
    positions = (
        np.asarray(
            coordinates[frame].reshape(atomic_numbers.size, 3), dtype=np.float64
        )
        * ANGSTROM_TO_BOHR
    )
    reference_forces = (
        np.asarray(forces[frame].reshape(atomic_numbers.size, 3), dtype=np.float64)
        * EV_TO_HARTREE
        / ANGSTROM_TO_BOHR
    )
    multiplicity = 1 if int(atomic_numbers.sum()) % 2 == 0 else 2
    structure = StructureInput(
        atomic_numbers, positions, charge=0.0, multiplicity=multiplicity
    )
    return (
        structure,
        float(energies[frame]) * EV_TO_HARTREE,
        reference_forces,
    )


def main() -> int:
    """Run one ragged batch update and print machine-readable diagnostics."""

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
        help=(
            "xTBloom library; defaults to DEEPXTB_XTBLOOM_LIBRARY for CPU or "
            "DEEPXTB_XTBLOOM_CUDA_LIBRARY for CUDA backends"
        ),
    )
    parser.add_argument(
        "--native-backend",
        choices=("cpu", "cuda-host-staged", "cuda-device"),
        default="cpu",
        help=(
            "SCC backend for differentiable training; cuda-device force mode "
            "uses the --force-training stencil"
        ),
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=1,
        help="frame for C3H3O4 (C4H3O1 uses frame+3 by default)",
    )
    parser.add_argument(
        "--max-scc-iterations", type=int, default=1000
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2,
        help="number of consecutive optimizer updates (default: 2)",
    )
    parser.add_argument(
        "--fit-energy-offsets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "fit elemental reference-minus-baseline energy zeroes by least "
            "squares before training (default: enabled)"
        ),
    )
    parser.add_argument(
        "--force-training",
        action="store_true",
        help=(
            "include force labels in the objective; cuda-device uses a "
            "complete-SCC central-difference stencil"
        ),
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
    library_kind = "cpu" if args.native_backend == "cpu" else "cuda"
    try:
        library = resolve_native_library(args.library, kind=library_kind)
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.steps < 1:
        parser.error("--steps must be positive")

    names_and_frames = [("C3H3O4", args.frame), ("C4H3O1", args.frame + 3)]
    loaded = [
        _load_frame(data_root, name, frame)
        for name, frame in names_and_frames
    ]
    structures = [item[0] for item in loaded]
    targets = [item[1] for item in loaded]
    target_forces = (
        [item[2] for item in loaded]
        if args.native_backend != "cuda-device" or args.force_training
        else None
    )

    # Eight electronic inputs correspond to the four spherical s/p AOs per
    # atom in the CPU native-shell callback (charge and spin channels).
    torch.manual_seed(7)
    model = DeepXTBDPA4Model(
        geometry_dim=19, electronic_dim=8, hidden_dim=16, output_scale=1.0e-3
    ).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(1.0e-3)
    bridge = NativeSCCBridge(
        model,
        library_path=str(library),
        native_backend=args.native_backend,
        device_training=args.native_backend == "cuda-device",
        force_mode="native",
        max_scc_iterations=args.max_scc_iterations,
        charge_tolerance=1.0e-5,
        energy_tolerance=1.0e-7,
        electronic_temperature=300.0 * KELVIN_TO_HARTREE,
    )
    offset_fit = None
    if args.fit_energy_offsets:
        # Include all three compositions so the elemental table is identifiable
        # (C1H4O2, C3H3O4, and C4H3O1 span H/C/O counts).  Only one frame per
        # system is needed for this smoke test; production training should fit
        # on the complete training split or a representative stratified sample.
        offset_names_and_frames = [
            ("C1H4O2", args.frame),
            ("C3H3O4", args.frame),
            ("C4H3O1", args.frame + 3),
        ]
        offset_loaded = [
            _load_frame(data_root, name, frame)
            for name, frame in offset_names_and_frames
        ]
        baseline_energies = [
            bridge._compute_native(
                structure, callback_enabled=False, request_forces=False
            ).energy
            for structure, _, _ in offset_loaded
        ]
        offset_fit = fit_atomic_energy_offsets(
            [structure.atomic_numbers for structure, _, _ in offset_loaded],
            [target for _, target, _ in offset_loaded],
            baseline_energies,
        )
        if model.element_constants is None:  # pragma: no cover - constructor default
            raise RuntimeError("energy offset fitting requires element constants")
        with torch.no_grad():
            model.element_constants.zero_()
            for atomic_number, offset in offset_fit.as_dict().items():
                model.element_constants[atomic_number] = offset
    # Snapshot after deterministic zero-point initialization so the reported
    # parameter delta measures optimizer updates rather than calibration.
    before = [parameter.detach().clone() for parameter in model.parameters()]
    # The elemental fit makes the energy residual very small before the first
    # step; use a conservative rate so Adam does not make a large jump away
    # from an already calibrated zero point.
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-6)
    metrics_history: list[dict[str, float]] = []
    try:
        for _ in range(args.steps):
            metrics_history.append(
                scc_train_batch_step(
                    model,
                    bridge,
                    structures,
                    targets,
                    optimizer,
                    target_forces=target_forces,
                    force_weight=0.0 if target_forces is None else 0.1,
                )
            )
    finally:
        bridge.close()
    max_parameter_delta = max(
        float((parameter.detach() - initial).abs().max())
        for parameter, initial in zip(model.parameters(), before, strict=True)
    )
    gradient_l1 = sum(
        float(parameter.grad.detach().abs().sum())
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    result = {
        "systems": [name for name, _ in names_and_frames],
        "frames": [frame for _, frame in names_and_frames],
        "batch_size": int(metrics_history[-1]["batch_size"]),
        "metrics": metrics_history,
        "initial_total_loss": metrics_history[0]["total_loss"],
        "final_total_loss": metrics_history[-1]["total_loss"],
        "gradient_l1": gradient_l1,
        "max_parameter_delta": max_parameter_delta,
        "training_backend": f"{args.native_backend}-scc",
        "model_device": str(next(model.parameters()).device),
        "force_path": (
            "none-energy-only"
            if target_forces is None
            else "finite_difference_total_device_scc"
            if args.native_backend == "cuda-device"
            else "analytic_geometry_and_overlap_projection"
        ),
        "device_parameter_gradients": args.native_backend == "cuda-device",
        "energy_offset_fit": None
        if offset_fit is None
        else {
            "atomic_numbers": offset_fit.atomic_numbers.tolist(),
            "offsets_Hartree": offset_fit.offsets.tolist(),
            "rms_before_Hartree": offset_fit.rms_before,
            "rms_after_Hartree": offset_fit.rms_after,
            "rank": offset_fit.rank,
        },
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
