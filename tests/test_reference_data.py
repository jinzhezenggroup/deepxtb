from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deepxtb import (
    BOHR_PER_ANGSTROM,
    HARTREE_PER_EV,
    ReferenceDataset,
    ReferenceFrame,
    load_reference_dataset,
    save_reference_dataset,
)


def make_frame(
    *,
    frame_id: str = "water-000",
    positions: np.ndarray | None = None,
    position_unit: str = "angstrom",
    energy: float | None = -75.0,
    energy_unit: str = "eV",
    forces: np.ndarray | None = None,
    force_unit: str | None = None,
    force_convention: str | None = None,
) -> ReferenceFrame:
    if forces is None and force_unit is None and force_convention is None:
        forces = None
    return ReferenceFrame.from_arrays(
        frame_id=frame_id,
        group_id="water",
        atomic_numbers=np.array([8, 1, 1], dtype=np.int64),
        positions=(
            np.array(
                [[0.0, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, -0.95, 0.0]]
            )
            if positions is None
            else positions
        ),
        charge=0,
        multiplicity=1,
        method="reference-method",
        source="unit-test",
        source_version="v1",
        position_unit=position_unit,
        electronic_temperature=300.0,
        energy=energy,
        energy_unit=energy_unit,
        forces=forces,
        force_unit=force_unit,
        force_convention=force_convention,
        metadata={"record": "kept"},
    )


def test_labeled_and_unlabeled_round_trip_preserves_provenance(tmp_path: Path) -> None:
    gradient = np.array(
        [[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, -0.8, 0.9]]
    )
    labeled = make_frame(
        forces=gradient,
        force_unit="eV/angstrom",
        force_convention="gradient",
    )
    unlabeled = make_frame(frame_id="water-predict", energy=None)
    manifest = save_reference_dataset(
        [labeled, unlabeled],
        tmp_path,
        metadata={"source_release": "fixture"},
    )

    loaded = load_reference_dataset(
        manifest, require_energy=False, require_forces=False
    )
    assert loaded.metadata == {"source_release": "fixture"}
    assert [frame.frame_id for frame in loaded] == [
        "water-000",
        "water-predict",
    ]
    np.testing.assert_allclose(loaded[0].positions, labeled.positions)
    np.testing.assert_allclose(loaded[0].energy, labeled.energy)
    expected_forces = -gradient * HARTREE_PER_EV / BOHR_PER_ANGSTROM
    np.testing.assert_allclose(labeled.forces, expected_forces)
    np.testing.assert_allclose(loaded[0].forces, expected_forces)
    assert loaded[0].source_units["force_convention"] == "gradient"
    assert loaded[0].electronic_temperature_unit == "kelvin"
    assert loaded[0].metadata == {"record": "kept"}
    assert loaded[1].energy is None
    assert loaded[1].forces is None
    with pytest.raises(ValueError, match="missing its energy"):
        load_reference_dataset(manifest, require_energy=True)


def test_equivalent_units_normalize_to_same_canonical_arrays() -> None:
    force = np.array([[0.2, -0.1, 0.05], [0.0, 0.1, -0.2], [-0.1, 0.0, 0.3]])
    angstrom = make_frame(
        position_unit="angstrom",
        energy=-75.0,
        energy_unit="eV",
        forces=force,
        force_unit="eV/angstrom",
        force_convention="force",
    )
    bohr = make_frame(
        frame_id="water-bohr",
        position_unit="bohr",
        positions=np.array(
            [[0.0, 0.0, 0.0],
             [0.0, 0.95 * BOHR_PER_ANGSTROM, 0.0],
             [0.0, -0.95 * BOHR_PER_ANGSTROM, 0.0]]
        ),
        energy=-75.0 * HARTREE_PER_EV,
        energy_unit="hartree",
        forces=force * HARTREE_PER_EV / BOHR_PER_ANGSTROM,
        force_unit="hartree/bohr",
        force_convention="force",
    )
    np.testing.assert_allclose(angstrom.positions, bohr.positions)
    np.testing.assert_allclose(angstrom.energy, bohr.energy)
    np.testing.assert_allclose(angstrom.forces, bohr.forces)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"multiplicity": 1.5}, "multiplicity"),
        ({"multiplicity": True}, "multiplicity"),
        ({"charge": 0.25}, "charge"),
        ({"position_unit": "nm"}, "position_unit"),
        (
            {"forces": np.zeros((3, 3)), "force_unit": "hartree/angstrom"},
            "force_unit",
        ),
        (
            {
                "forces": np.zeros((3, 3)),
                "force_unit": "hartree/bohr",
                "force_convention": "slope",
            },
            "force_convention",
        ),
        ({"positions": np.zeros((2, 3))}, "positions"),
        ({"electronic_temperature_unit": "celsius"}, "electronic_temperature_unit"),
    ],
)
def test_source_validation_rejects_ambiguous_or_malformed_inputs(
    kwargs: dict[str, object], message: str
) -> None:
    base = {
        "frame_id": "bad",
        "group_id": "water",
        "atomic_numbers": np.array([8, 1, 1]),
        "positions": np.zeros((3, 3)),
        "charge": 0,
        "multiplicity": 1,
        "method": "m",
        "source": "s",
        "source_version": "v",
        "position_unit": "bohr",
        "electronic_temperature": 0.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ReferenceFrame.from_arrays(**base)


def test_total_labels_and_electron_state_are_required() -> None:
    base = dict(
        frame_id="bad",
        group_id="g",
        atomic_numbers=np.array([1, 1]),
        positions=np.zeros((2, 3)),
        charge=0,
        multiplicity=1,
        method="m",
        source="s",
        source_version="v",
        position_unit="bohr",
        electronic_temperature=0.0,
        energy=0.0,
    )
    with pytest.raises(ValueError, match="total"):
        ReferenceFrame.from_arrays(**base, energy_kind="delta")
    with pytest.raises(ValueError, match="multiplicity"):
        ReferenceFrame.from_arrays(**{**base, "multiplicity": 2})
    with pytest.raises(ValueError, match="method"):
        ReferenceFrame.from_arrays(**{**base, "method": ""})


def test_manifest_rejects_duplicate_ids_and_legacy_npz(tmp_path: Path) -> None:
    manifest = save_reference_dataset([make_frame()], tmp_path)
    document = json.loads(Path(manifest).read_text())
    document["records"].append(dict(document["records"][0]))
    Path(manifest).write_text(json.dumps(document))
    with pytest.raises(ValueError, match="duplicate frame_id"):
        load_reference_dataset(manifest)

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    np.savez(
        legacy_dir / "legacy.npz",
        atomic_numbers=np.array([1]),
        positions=np.zeros((1, 3)),
        geometry_features=np.zeros((1, 2)),
    )
    legacy_manifest = {
        "format": "deepxtb-reference",
        "schema_version": 1,
        "records": [
            {
                "frame_id": "legacy",
                "group_id": "g",
                "arrays": "legacy.npz",
                "charge": 0,
                "multiplicity": 1,
                "method": "m",
                "source": "s",
                "source_version": "v",
                "units": {"positions": "bohr", "energy": "hartree"},
                "energy_kind": "total",
                "electronic_temperature": 0.0,
                "electronic_temperature_unit": "kelvin",
            }
        ],
    }
    legacy_path = legacy_dir / "manifest.json"
    legacy_path.write_text(json.dumps(legacy_manifest))
    with pytest.raises(ValueError, match="legacy feature/delta"):
        load_reference_dataset(legacy_path)


def test_required_forces_and_missing_metadata_fail(tmp_path: Path) -> None:
    manifest = save_reference_dataset([make_frame(energy=None)], tmp_path)
    with pytest.raises(ValueError, match="missing its force"):
        load_reference_dataset(manifest, require_forces=True)
    document = json.loads(Path(manifest).read_text())
    del document["records"][0]["source_version"]
    Path(manifest).write_text(json.dumps(document))
    with pytest.raises(ValueError, match="source_version"):
        load_reference_dataset(manifest)


def test_canonical_units_match_declared_conversion_constants() -> None:
    frame = make_frame(
        position_unit="angstrom",
        energy=-27.211386245988,
        energy_unit="eV",
    )
    np.testing.assert_allclose(frame.positions[1, 1], 0.95 * BOHR_PER_ANGSTROM)
    assert frame.energy == pytest.approx(-1.0)


def test_manifest_requires_electronic_temperature_unit(tmp_path: Path) -> None:
    manifest = save_reference_dataset([make_frame()], tmp_path)
    document = json.loads(Path(manifest).read_text())
    del document["records"][0]["electronic_temperature_unit"]
    Path(manifest).write_text(json.dumps(document))
    with pytest.raises(ValueError, match="electronic_temperature_unit"):
        load_reference_dataset(manifest)


def test_dataset_constructor_and_round_trip_preserve_contract(tmp_path: Path) -> None:
    first = make_frame()
    second = make_frame(frame_id="water-001")
    dataset = ReferenceDataset(
        (first, second),
        metadata={"source_release": "fixture"},
    )
    manifest = save_reference_dataset(dataset, tmp_path / "roundtrip")
    loaded = load_reference_dataset(manifest)
    assert loaded.metadata == {"source_release": "fixture"}
    assert [frame.frame_id for frame in loaded] == ["water-000", "water-001"]
    with pytest.raises(ValueError, match="frame IDs must be unique"):
        ReferenceDataset((first, first))


def test_manifest_rejects_path_escape_and_aliases(tmp_path: Path) -> None:
    escape_dir = tmp_path / "escape"
    manifest = save_reference_dataset([make_frame()], escape_dir)
    outside = tmp_path / "outside.npz"
    np.savez(
        outside,
        atomic_numbers=np.array([1]),
        positions=np.zeros((1, 3)),
    )
    link = escape_dir / "outside-link.npz"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable on this filesystem")
    document = json.loads(Path(manifest).read_text())
    document["records"][0]["arrays"] = link.name
    Path(manifest).write_text(json.dumps(document))
    with pytest.raises(ValueError, match="inside the manifest directory"):
        load_reference_dataset(manifest)

    alias_dir = tmp_path / "aliases"
    alias_manifest = save_reference_dataset(
        [make_frame(), make_frame(frame_id="water-001")],
        alias_dir,
    )
    alias_document = json.loads(Path(alias_manifest).read_text())
    alias_document["records"][1]["arrays"] = "./frame-000000.npz"
    Path(alias_manifest).write_text(json.dumps(alias_document))
    with pytest.raises(ValueError, match="duplicate arrays entry"):
        load_reference_dataset(alias_manifest)


def test_reference_frame_owns_read_only_array_inputs() -> None:
    atomic_numbers = np.array([8, 1, 1], dtype=np.int64)
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, -0.95, 0.0]],
        dtype=np.float64,
    )
    forces = np.array(
        [[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, -0.8, 0.9]],
        dtype=np.float64,
    )
    frame = ReferenceFrame.from_arrays(
        frame_id="owned",
        group_id="water",
        atomic_numbers=atomic_numbers,
        positions=positions,
        charge=0,
        multiplicity=1,
        method="m",
        source="s",
        source_version="v",
        position_unit="bohr",
        electronic_temperature=0.0,
        forces=forces,
        force_unit="hartree/bohr",
        force_convention="force",
    )

    atomic_numbers[:] = 6
    positions[:] = np.nan
    forces[:] = np.nan

    np.testing.assert_array_equal(frame.atomic_numbers, [8, 1, 1])
    np.testing.assert_array_equal(
        frame.positions,
        [[0.0, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, -0.95, 0.0]],
    )
    np.testing.assert_array_equal(
        frame.forces,
        [[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, -0.8, 0.9]],
    )
    assert not frame.atomic_numbers.flags.writeable
    assert not frame.positions.flags.writeable
    assert not frame.forces.flags.writeable


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("positions", np.zeros((3, 3), dtype=np.complex128)),
        ("forces", np.zeros((3, 3), dtype=np.complex128)),
        ("positions", np.zeros((3, 3), dtype=bool)),
        ("forces", np.full((3, 3), "0.5")),
        ("positions", np.zeros((3, 3), dtype=object)),
    ],
)
def test_reference_frame_rejects_non_real_numeric_geometry_and_forces(
    field: str, value: np.ndarray
) -> None:
    kwargs: dict[str, object] = {
        "frame_id": "complex",
        "group_id": "water",
        "atomic_numbers": np.array([8, 1, 1]),
        "positions": np.zeros((3, 3)),
        "charge": 0,
        "multiplicity": 1,
        "method": "m",
        "source": "s",
        "source_version": "v",
        "position_unit": "bohr",
        "electronic_temperature": 0.0,
    }
    kwargs[field] = value
    if field == "forces":
        kwargs.update(force_unit="hartree/bohr", force_convention="force")

    with pytest.raises(ValueError, match=field):
        ReferenceFrame.from_arrays(**kwargs)


@pytest.mark.parametrize("schema_version", [1.5, True, "1"])
def test_dataset_schema_version_requires_exact_integer(schema_version: object) -> None:
    with pytest.raises(ValueError, match="exact integer"):
        ReferenceDataset((make_frame(),), schema_version=schema_version)


def test_save_validates_metadata_before_creating_frame_files(tmp_path: Path) -> None:
    output = tmp_path / "invalid-metadata"
    with pytest.raises(ValueError, match="JSON-compatible"):
        save_reference_dataset(
            [make_frame()],
            output,
            metadata={"invalid": float("nan")},
        )

    assert not output.exists()


@pytest.mark.parametrize("field", ["metadata", "source_units"])
def test_save_validates_mutated_frame_mappings_before_writes(
    tmp_path: Path, field: str
) -> None:
    frame = make_frame()
    mapping = getattr(frame, field)
    mapping["invalid"] = float("nan")
    output = tmp_path / field

    with pytest.raises(ValueError, match="JSON-compatible"):
        save_reference_dataset([frame], output)

    assert not output.exists()
