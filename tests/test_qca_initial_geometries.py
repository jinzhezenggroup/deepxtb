from __future__ import annotations

import json

import pytest

from deepxtb.prediction import canonical_hash, file_hash, structure_hash
from deepxtb.reference_data import ReferenceFrame, save_reference_dataset
from tools.import_qca_initial_geometries import (
    _graph,
    _same_graph,
    _structure_fingerprint,
    verify_geometry_manifest,
)


def _molecule(symbols, edges):
    return {"symbols": symbols, "connectivity": edges}


def test_graph_duplicate_detected_after_atom_reordering() -> None:
    water = _graph(_molecule(["O", "H", "H"], [[0, 1, 1], [0, 2, 1]]), "water")
    reordered = _graph(
        _molecule(["H", "O", "H"], [[0, 1, 1], [1, 2, 1]]), "reordered"
    )
    peroxide = _graph(
        _molecule(["O", "O", "H", "H"],
                  [[0, 1, 1], [0, 2, 1], [1, 3, 1]]), "peroxide"
    )
    assert _same_graph(water, reordered)
    assert not _same_graph(water, peroxide)


def test_duplicate_structure_fingerprint_is_rigid_and_order_independent() -> None:
    first = ReferenceFrame.from_arrays(
        "a", "water", [8, 1, 1], [[0, 0, 0], [1, 0, 0], [0, 2, 0]],
        charge=0, multiplicity=1, method="geometry", source="fixture",
        source_version="1", position_unit="bohr", electronic_temperature=0,
    )
    second = ReferenceFrame.from_arrays(
        "b", "water", [1, 8, 1], [[3, 3, 0], [3, 2, 0], [1, 2, 0]],
        charge=0, multiplicity=1, method="geometry", source="fixture",
        source_version="1", position_unit="bohr", electronic_temperature=0,
    )
    assert _structure_fingerprint(first) == _structure_fingerprint(second)
    changed = ReferenceFrame.from_arrays(
        "c", "water", [8, 1, 1], [[0, 0, 0], [1, 0, 0], [0, 2.1, 0]],
        charge=0, multiplicity=1, method="geometry", source="fixture",
        source_version="1", position_unit="bohr", electronic_temperature=0,
    )
    assert _structure_fingerprint(first) != _structure_fingerprint(changed)


@pytest.mark.parametrize("edge", [
    [[0, 0, 1]], [[0, 2, 1]], [[0, 1, float("nan")]], [[0, 1, 1], [1, 0, 1]],
])
def test_graph_rejects_invalid_connectivity(edge) -> None:
    with pytest.raises(ValueError, match="connectivity"):
        _graph(_molecule(["O", "H"], edge), "bad")


def test_independent_reload_rejects_changed_array_bytes(tmp_path) -> None:
    frames = [
        ReferenceFrame.from_arrays(
            str(i), str(i), [8, 1, 1],
            [[0, 0, 0], [1 + i * 0.1, 0, 0], [0, 2, 0]],
            charge=0, multiplicity=1, method="geometry", source="fixture",
            source_version="1", position_unit="bohr", electronic_temperature=0,
        ) for i in range(3)
    ]
    splits = {"train": ["0"], "validation": ["1"], "test": ["2"]}
    metadata = {
        "purpose": "scc_initial_state_geometries",
        "source_selection": {"version": 1},
        "source_selection_sha256": canonical_hash({"version": 1}),
        "splits": splits, "split_sha256": canonical_hash(splits),
        "structure_sha256": {frame.frame_id: structure_hash(frame)
                              for frame in frames},
    }
    manifest = save_reference_dataset(frames, tmp_path / "data", metadata=metadata)
    document = json.loads(manifest.read_text())
    metadata["array_file_sha256"] = {
        row["frame_id"]: file_hash(manifest.parent / row["arrays"])
        for row in document["records"]
    }
    document["metadata"] = metadata
    manifest.write_text(json.dumps(document))
    assert verify_geometry_manifest(manifest) == metadata
    frame_path = manifest.parent / document["records"][0]["arrays"]
    frame_path.write_bytes(frame_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="array file hash mismatch"):
        verify_geometry_manifest(manifest)
