from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepxtb import (
    GeometricInitialStateModel,
    LocalEquivariantInitialStateModel,
    StructureInput,
    load_initial_state_bundle,
    save_initial_state_bundle,
)
from deepxtb.initial_state_predict import predict_unlabeled_structure
from deepxtb.initial_state_train import _require_usable_partitions


def identity() -> dict:
    return {
        "geometry_identity": {
            "manifest_sha256": "a" * 64, "dataset_sha256": "b" * 64
        },
        "label_manifest_sha256": "c" * 64,
        "split_sha256": "d" * 64,
        "label_provenance": {"library_sha256": "e" * 64},
        "execution": {
            "requested_device": "cuda", "actual_device": "cuda:0",
            "actual_dtype": "float64", "native_scc_during_training": False,
        },
        "seed": 17,
        "normalization": {
            "source": "train_PASS_only", "block_rms": [1.0, 1.0, 1.0]
        },
    }


def test_bundle_round_trip_without_pickle(tmp_path: Path) -> None:
    model = GeometricInitialStateModel(hidden_dim=4, radial_centers=3)
    path = save_initial_state_bundle(
        model, tmp_path / "bundle", training_identity=identity(), validation_loss=0.25
    )
    loaded = load_initial_state_bundle(
        path.parent, expected_training_identity=identity()
    )
    document = json.loads(path.read_text())
    assert document["format"] == "deepxtb.geometric_gfn2_initial_state"
    assert loaded.manifest["dtype"] == "float64"
    for left, right in zip(
        model.state_dict().values(), loaded.model.state_dict().values(), strict=True
    ):
        torch.testing.assert_close(left, right)
    assert not list(tmp_path.rglob("*.pt"))


def test_local_equivariant_bundle_round_trip_keeps_format_separate(
    tmp_path: Path,
) -> None:
    model = LocalEquivariantInitialStateModel(
        hidden_dim=4, radial_centers=4, num_layers=2, cutoff=8.0
    )
    path = save_initial_state_bundle(
        model, tmp_path / "bundle", training_identity=identity(), validation_loss=0.15
    )
    document = json.loads(path.read_text())
    assert (
        document["format"]
        == "deepxtb.geometric_gfn2_initial_state_local_equivariant"
    )
    assert document["model_config"] == {
        "hidden_dim": 4,
        "radial_centers": 4,
        "num_layers": 2,
        "cutoff": 8.0,
    }
    loaded = load_initial_state_bundle(path, expected_training_identity=identity())
    assert isinstance(loaded.model, LocalEquivariantInitialStateModel)
    structure = StructureInput(
        np.array([8, 1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.3, 1.2, 0.0]]),
    )
    torch.testing.assert_close(
        model(structure).values, loaded.model(structure).values
    )


@pytest.mark.parametrize("mutation", ["weights", "identity", "extra"])
def test_bundle_rejects_tampering(tmp_path: Path, mutation: str) -> None:
    model = GeometricInitialStateModel(hidden_dim=4, radial_centers=3)
    path = save_initial_state_bundle(
        model, tmp_path / "bundle", training_identity=identity(), validation_loss=0.25
    )
    if mutation == "weights":
        weights = path.parent / "weights.npz"
        with np.load(weights, allow_pickle=False) as source:
            arrays = {name: source[name] for name in source.files}
        first = next(iter(arrays))
        arrays[first] = arrays[first].copy()
        arrays[first].flat[0] += 1.0
        np.savez_compressed(weights, **arrays)
    else:
        document = json.loads(path.read_text())
        if mutation == "identity":
            document["training_identity"]["seed"] = 18
        else:
            document["unexpected"] = True
        path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="hash|manifest"):
        load_initial_state_bundle(path.parent)


def test_bundle_requires_fp64(tmp_path: Path) -> None:
    model = GeometricInitialStateModel(hidden_dim=4, radial_centers=3).float()
    with pytest.raises(ValueError, match="float64"):
        save_initial_state_bundle(
            model, tmp_path / "bundle", training_identity=identity(),
            validation_loss=0.25,
        )


def test_missing_held_out_labels_cannot_be_reported_as_training_pass() -> None:
    dataset = SimpleNamespace(partitions={
        "train": (object(),), "validation": (object(),), "test": (),
    })
    with pytest.raises(ValueError, match="PASS test label"):
        _require_usable_partitions(dataset)


def test_bundle_rejects_unsupported_execution_device(tmp_path: Path) -> None:
    model = GeometricInitialStateModel(hidden_dim=4, radial_centers=3)
    path = save_initial_state_bundle(
        model, tmp_path / "bundle", training_identity=identity(), validation_loss=0.25
    )
    with pytest.raises(ValueError, match="cpu or cuda"):
        load_initial_state_bundle(path, device="meta")


def test_unlabeled_prediction_is_replayable_and_has_no_native_claim(
    tmp_path: Path,
) -> None:
    model = GeometricInitialStateModel(hidden_dim=4, radial_centers=3)
    bundle = save_initial_state_bundle(
        model, tmp_path / "bundle", training_identity=identity(), validation_loss=0.25
    )
    structure = tmp_path / "structure.json"
    structure.write_text(json.dumps({
        "atomic_numbers": [8, 1, 1],
        "positions_bohr": [[0, 0, 0], [1.4, 0, 0], [-0.3, 1.2, 0]],
        "charge": 0, "multiplicity": 1,
    }))
    output = predict_unlabeled_structure(bundle, structure, tmp_path / "prediction")
    document = json.loads(output.read_text())
    assert document["native_scc_run"] is False
    assert document["actual_nn_dtype"] == "float64"
    assert document["state_file_sha256"]
