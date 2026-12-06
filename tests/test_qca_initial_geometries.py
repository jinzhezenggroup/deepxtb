from __future__ import annotations

import json

import pytest

from deepxtb.prediction import canonical_hash, file_hash, structure_hash
from deepxtb.reference_data import ReferenceFrame, save_reference_dataset
from tools.import_qca_initial_geometries import (
    _balanced_expansion_splits,
    _fine_balanced_expansion_splits,
    _graph,
    _same_graph,
    _structure_fingerprint,
    verify_geometry_manifest,
)


def test_fine_balanced_split_covers_each_large_test_atom_count() -> None:
    sizes = {}
    previous = {"train": [], "validation": [], "test": []}
    for size, total, n_val, n_test in [
        (9, 18, 2, 1), (12, 51, 3, 4), (14, 40, 6, 6),
    ]:
        groups = [f"small-{size}-{i}" for i in range(total)]
        sizes.update({group: size for group in groups})
        previous["validation"].extend(groups[:n_val])
        previous["test"].extend(groups[n_val:n_val + n_test])
        previous["train"].extend(groups[n_val + n_test:])
    for size, total in [
        (15, 25), (16, 25), (17, 12), (18, 13),
        (19, 11), (20, 4), (21, 4), (22, 2),
    ]:
        sizes.update({f"large-{size}-{i}": size for i in range(total)})
    result = _fine_balanced_expansion_splits(previous, list(sizes), sizes,
                                             "fixed-seed")
    assert result == _fine_balanced_expansion_splits(
        previous, list(reversed(sizes)), sizes, "fixed-seed"
    )
    assert [len(result[part]) for part in ("train", "validation", "test")] == [
        125, 40, 40,
    ]
    assert set(sum(result.values(), [])) == set(sizes)
    assert len(sum(result.values(), [])) == len(sizes)
    for part in ("validation", "test"):
        assert set(previous[part]) <= set(result[part])
        assert sum(sizes[group] <= 14 for group in result[part]) == 20
        assert sum(sizes[group] >= 15 for group in result[part]) == 20
    assert set(range(15, 23)) <= {sizes[group] for group in result["test"]}
    assert sum(sizes[group] == 22 for group in result["train"]) == 1
    assert sum(sizes[group] == 22 for group in result["validation"]) == 0
    sizes["large-22-0"] = 23
    with pytest.raises(ValueError, match="size cohorts changed"):
        _fine_balanced_expansion_splits(previous, list(sizes), sizes, "fixed-seed")


def test_balanced_expansion_preserves_old_holdouts_and_covers_large_sizes() -> None:
    previous = {
        "train": [f"small-{i}" for i in range(87)],
        "validation": [f"small-{i}" for i in range(87, 98)],
        "test": [f"small-{i}" for i in range(98, 109)],
    }
    sizes = {group: 12 for groups in previous.values() for group in groups}
    for size, count in [(15, 25), (16, 25), (17, 12), (18, 13),
                        (19, 11), (20, 4), (21, 4), (22, 2)]:
        sizes.update({f"large-{size}-{i}": size for i in range(count)})
    result = _balanced_expansion_splits(previous, list(sizes), sizes, "fixed-seed")
    assert result == _balanced_expansion_splits(previous, list(reversed(sizes)), sizes,
                                                "fixed-seed")
    assert [len(result[part]) for part in ("train", "validation", "test")] == [
        161, 22, 22,
    ]
    assert set(sum(result.values(), [])) == set(sizes)
    assert len(sum(result.values(), [])) == len(sizes)
    for part in ("validation", "test"):
        assert set(previous[part]) <= set(result[part])
        large = [sizes[group] for group in result[part] if group.startswith("large-")]
        assert (sum(15 <= size <= 16 for size in large),
                sum(17 <= size <= 18 for size in large),
                sum(19 <= size <= 22 for size in large)) == (6, 3, 2)
    sizes["large-22-0"] = 23
    with pytest.raises(ValueError, match="size cohorts changed"):
        _balanced_expansion_splits(previous, list(sizes), sizes, "fixed-seed")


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
