from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from deepxtb import load_reference_dataset, save_reference_dataset
from deepxtb.prediction import dataset_identity, structure_hash
from deepxtb.scc_geometry import prepare_geometry_cohort
from tools import import_spice_des_monomers as importer


def test_geometry_cohort_rebuilds_without_labels(tmp_path: Path) -> None:
    frames, metadata = importer.read_subset()
    source_manifest = save_reference_dataset(
        frames, tmp_path / "source", metadata=metadata
    )

    output = prepare_geometry_cohort(source_manifest, tmp_path / "geometry")
    dataset = load_reference_dataset(output)

    assert len(dataset) == 32
    assert dataset.metadata["splits"] == metadata["splits"]
    assert dataset.metadata["coverage"] == {
        "train": {"frames": 16, "molecules": 4},
        "validation": {"frames": 8, "molecules": 2},
        "test": {"frames": 8, "molecules": 2},
    }
    assert dataset.metadata["source_identity"] == dataset_identity(source_manifest)
    for frame, original in zip(dataset, frames, strict=True):
        assert frame.frame_id == original.frame_id
        assert frame.group_id == original.group_id
        assert frame.energy is None and frame.forces is None and frame.metadata == {}
        digest = structure_hash(frame)
        assert digest == structure_hash(original)
        assert dataset.metadata["structure_sha256"][frame.frame_id] == digest

    second = prepare_geometry_cohort(source_manifest, tmp_path / "repeat")
    assert dataset_identity(output) == dataset_identity(second)
    with pytest.raises(FileExistsError):
        prepare_geometry_cohort(source_manifest, output.parent)
    assert dataset_identity(output) == dataset_identity(second)


def test_geometry_cohort_rejects_non_target_electronic_state(tmp_path: Path) -> None:
    frames, metadata = importer.read_subset()
    frames[0] = replace(frames[0], charge=1, multiplicity=2)
    source_manifest = save_reference_dataset(
        frames, tmp_path / "source", metadata=metadata
    )
    with pytest.raises(ValueError, match="neutral H/C/N/O singlet"):
        prepare_geometry_cohort(source_manifest, tmp_path / "geometry")


@pytest.mark.parametrize("same_group", [True, False])
def test_rejects_molecule_or_geometry_leakage(tmp_path: Path, same_group: bool) -> None:
    frames, metadata = importer.read_subset()
    by_id = {frame.frame_id: frame for frame in frames}
    train = by_id[metadata["splits"]["train"][0]]
    test = by_id[metadata["splits"]["test"][0]]
    if same_group:
        changed = replace(test, group_id=train.group_id)
        message = "molecule group crosses splits"
    else:
        changed = replace(train, frame_id=test.frame_id, group_id=test.group_id)
        message = "identical ordered geometry crosses splits"
    source = save_reference_dataset(
        [changed if frame.frame_id == test.frame_id else frame for frame in frames],
        tmp_path / "source", metadata=metadata,
    )
    output = tmp_path / "geometry"
    with pytest.raises(ValueError, match=message):
        prepare_geometry_cohort(source, output)
    assert not output.exists()
