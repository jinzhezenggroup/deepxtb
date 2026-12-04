"""Predict one geometry-bound reduced GFN2 SCC state from an unlabeled structure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .backend import StructureInput
from .initial_state_bundle import load_initial_state_bundle
from .prediction import file_hash


def predict_unlabeled_structure(
    bundle_manifest: str | Path,
    structure_json: str | Path,
    output: str | Path,
    *,
    device: str = "cpu",
) -> Path:
    """Run one NN inference without labels or native SCC; save a v1 state."""

    structure_document = json.loads(Path(structure_json).read_text(encoding="utf-8"))
    if not isinstance(structure_document, dict) or set(structure_document) != {
        "atomic_numbers", "positions_bohr", "charge", "multiplicity",
    }:
        raise ValueError(
            "structure JSON requires atoms, bohr positions, charge and multiplicity"
        )
    structure = StructureInput(
        structure_document["atomic_numbers"], structure_document["positions_bohr"],
        charge=structure_document["charge"],
        multiplicity=structure_document["multiplicity"],
    )
    if structure.charge != 0 or structure.multiplicity != 1:
        raise ValueError("initial-state prediction requires a neutral singlet")
    source = Path(bundle_manifest)
    if source.is_dir():
        source = source / "manifest.json"
    bundle = load_initial_state_bundle(source, device=device)
    parameter = next(bundle.model.parameters())
    if parameter.dtype != torch.float64:
        raise ValueError("initial-state inference requires float64 model")
    state = bundle.model.predict(structure)
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    state_file = target / "state.npy"
    np.save(state_file, state.values.astype("<f8"), allow_pickle=False)
    result = {
        "format": "deepxtb.gfn2_initial_state_prediction", "version": 1,
        "state_version": state.state_version,
        "atomic_numbers": state.atomic_numbers.tolist(),
        "charge": structure.charge, "multiplicity": structure.multiplicity,
        "coordinate_sha256": state.coordinate_sha256,
        "state_sha256": state.state_sha256,
        "state_file": "state.npy", "state_file_sha256": file_hash(state_file),
        "bundle_manifest_sha256": file_hash(source),
        "training_identity": bundle.manifest["training_identity"],
        "actual_nn_device": str(parameter.device),
        "actual_nn_dtype": str(parameter.dtype).removeprefix("torch."),
        "native_scc_run": False,
    }
    path = target / "manifest.json"
    path.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--structure-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    path = predict_unlabeled_structure(
        args.bundle, args.structure_json, args.output, device=args.device
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
