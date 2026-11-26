from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deepxtb import load_reference_dataset
from tools import import_spice_des_monomers as importer


def test_frozen_subset_materializes_and_reloads(tmp_path, monkeypatch):
    out = tmp_path / "spice"
    monkeypatch.setattr("sys.argv", ["import_spice_des_monomers", "--output", str(out)])
    assert importer.main() == 0
    dataset = load_reference_dataset(
        out / "manifest.json", require_energy=True, require_forces=True
    )
    assert len(dataset) == 32
    splits = dataset.metadata["splits"]
    assert {name: len(ids) for name, ids in splits.items()} == {
        "train": 16,
        "validation": 8,
        "test": 8,
    }

    # QCArchive record 94487281, QCSchema atom order and the first raw
    # dft total gradient component. DATA01 stores the opposite sign.
    water = next(frame for frame in dataset if frame.frame_id == "o-0")
    assert water.metadata["qcarchive_record_id"] == 94487281
    assert water.metadata["qcarchive_molecule_id"] == 87551626
    assert water.group_id == "o"
    assert water.frame_id in splits["validation"]
    assert (water.charge, water.multiplicity) == (0, 1)
    np.testing.assert_array_equal(water.atomic_numbers, [8, 1, 1])
    np.testing.assert_array_equal(
        water.positions[0], [0.08718205, 0.50266563, -0.02817457]
    )
    assert water.energy == -76.47892828872587
    assert water.forces[0, 0] == -0.0011378494183996541
    assert water.source_units["force_convention"] == "gradient"


def test_snapshot_and_group_leakage_are_rejected(tmp_path: Path):
    source_dir = importer._SOURCE_DIR
    source = json.loads((source_dir / "source.json").read_bytes())
    raw = (source_dir / "records.json").read_bytes()
    (tmp_path / "source.json").write_text(json.dumps(source), encoding="utf-8")
    (tmp_path / "records.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="frozen SHA-256"):
        importer.read_subset(tmp_path)

    (tmp_path / "records.json").write_bytes(raw)
    source["splits"]["train"].remove("c-0")
    source["splits"]["test"].append("c-0")
    (tmp_path / "source.json").write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="molecule group crosses splits"):
        importer.read_subset(tmp_path)


def test_first_per_group_keeps_frozen_partitions(tmp_path, monkeypatch):
    out = tmp_path / "tiny-force"
    monkeypatch.setattr("sys.argv", [
        "import_spice_des_monomers", "--first-per-group", "--output", str(out),
    ])
    assert importer.main() == 0
    dataset = load_reference_dataset(
        out / "manifest.json", require_energy=True, require_forces=True
    )
    assert len(dataset) == len({frame.group_id for frame in dataset}) == 8
    assert {name: len(ids) for name, ids in dataset.metadata["splits"].items()} == {
        "train": 4, "validation": 2, "test": 2,
    }
    _, source = importer.read_subset()
    for partition, ids in dataset.metadata["splits"].items():
        assert set(ids) <= set(source["splits"][partition])
