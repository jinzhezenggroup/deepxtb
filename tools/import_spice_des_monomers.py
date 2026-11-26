"""Verify the frozen SPICE monomers subset and write a DATA01 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from deepxtb import ReferenceFrame, save_reference_dataset

_SOURCE_DIR = (
    Path(__file__).resolve().parents[1] / "reference_sets" / "spice_des_monomers_v1"
)
_ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8}
_PARTITIONS = {"train", "validation", "test"}


def _validate_splits(
    frames: list[ReferenceFrame], splits: dict[str, list[str]]
) -> None:
    if set(splits) != _PARTITIONS or not all(splits.values()):
        raise ValueError("expected nonempty train, validation and test splits")
    frames_by_id = {frame.frame_id: frame for frame in frames}
    ids = [frame_id for partition in splits.values() for frame_id in partition]
    if Counter(ids) != Counter(frames_by_id.keys()) or len(frames_by_id) != len(frames):
        raise ValueError("split IDs must cover each source record exactly once")

    group_partition = {}
    elements = {partition: set() for partition in splits}
    for partition, frame_ids in splits.items():
        for frame_id in frame_ids:
            frame = frames_by_id[frame_id]
            if group_partition.setdefault(frame.group_id, partition) != partition:
                raise ValueError(f"molecule group crosses splits: {frame.group_id}")
            elements[partition].update(frame.atomic_numbers)
    if not elements["test"] <= elements["train"]:
        raise ValueError("the test split contains elements absent from training")


def read_subset(
    source_dir: Path = _SOURCE_DIR,
) -> tuple[list[ReferenceFrame], dict]:
    """Read and validate the frozen QCArchive fields before writing any output."""
    source = json.loads((source_dir / "source.json").read_text(encoding="utf-8"))
    raw = (source_dir / "records.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["records_sha256"]:
        raise ValueError("records.json does not match the frozen SHA-256")
    units = source["source_units"]
    if units != {"positions": "bohr", "energy": "hartree", "gradient": "hartree/bohr"}:
        raise ValueError("unexpected units for the QCArchive ground-state labels")
    records = json.loads(raw)
    if not 6 <= len(records) <= 60 or len(raw) > 20_000_000:
        raise ValueError("the reference subset is outside its record or size bounds")

    specification = source["specification"]
    provenance = source["compute_provenance"]
    method = (
        f"{specification['method']}/{specification['basis']} "
        f"({provenance['creator']} {provenance['version']})"
    )
    frames = []
    record_ids = set()
    molecule_ids = set()
    molecule_hashes = set()
    smiles_by_group = {}
    for item in records:
        entry = item["entry_name"]
        group, _ = entry.rsplit("-", 1)
        record, molecule = item["record"], item["molecule"]
        if (
            item["specification_name"] != source["specification_name"]
            or record["specification"] != specification
            or record["status"] != "complete"
            or record["compute_provenance"] != provenance
            or record["molecule_id"] != molecule["id"]
        ):
            raise ValueError(f"{entry}: source record identity or calculation mismatch")
        molecule_hash = molecule["identifiers"]["molecule_hash"]
        if (
            record["id"] in record_ids
            or molecule["id"] in molecule_ids
            or molecule_hash in molecule_hashes
        ):
            raise ValueError(f"{entry}: duplicate QCArchive record or molecule")
        record_ids.add(record["id"])
        molecule_ids.add(molecule["id"])
        molecule_hashes.add(molecule_hash)
        if (
            molecule["schema_name"] != "qcschema_molecule"
            or molecule["schema_version"] != 2
            or molecule["fix_com"] is not True
            or molecule["fix_orientation"] is not True
        ):
            raise ValueError(f"{entry}: invalid or reoriented QCSchema molecule")
        mapped_smiles = molecule["mapped_smiles"]
        group_smiles = smiles_by_group.setdefault(group, mapped_smiles)
        if not mapped_smiles or group_smiles != mapped_smiles:
            raise ValueError(f"{entry}: molecule identity differs within its group")

        numbers = [_ELEMENTS[symbol] for symbol in molecule["symbols"]]
        natom = len(numbers)
        props = record["properties"]
        gradient = np.asarray(props["dft total gradient"]).reshape(natom, 3)
        frame = ReferenceFrame.from_arrays(
            entry,
            group,
            numbers,
            np.asarray(molecule["geometry"]).reshape(natom, 3),
            charge=molecule["molecular_charge"],
            multiplicity=molecule["molecular_multiplicity"],
            method=method,
            source=source["source"],
            source_version=source["source_version"],
            position_unit=units["positions"],
            electronic_temperature=0.0,
            energy=props["dft total energy"],
            energy_unit=units["energy"],
            forces=gradient,
            force_unit=units["gradient"],
            force_convention="gradient",
            metadata={
                "qcarchive_record_id": record["id"],
                "qcarchive_molecule_id": molecule["id"],
                "qcarchive_molecule_hash": molecule_hash,
                "mapped_smiles": mapped_smiles,
            },
        )
        if (frame.charge, frame.multiplicity) != (0, 1) or natom > 9:
            raise ValueError(f"{entry}: molecule is outside the frozen target domain")
        if not frame.has_energy or not frame.has_forces or not np.any(frame.forces):
            raise ValueError(f"{entry}: missing total energy or nonzero force labels")
        frames.append(frame)

    if len(smiles_by_group) < 6 or len(set(smiles_by_group.values())) != len(
        smiles_by_group
    ):
        raise ValueError("the subset requires at least six distinct molecules")
    _validate_splits(frames, source["splits"])
    return frames, source


def _verify_raw_responses(directory: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{name} does not match the original HTTP SHA-256")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="write DATA01 files to a new output directory"
    )
    parser.add_argument(
        "--raw-responses", type=Path, help="also check stored archive HTTP responses"
    )
    parser.add_argument(
        "--first-per-group", action="store_true",
        help="materialize only the first frozen frame of every molecule group",
    )
    args = parser.parse_args()
    try:
        frames, source = read_subset()
        if args.raw_responses is not None:
            _verify_raw_responses(args.raw_responses, source["raw_response_sha256"])
        if args.first_per_group:
            # Fixed source order, before any native/model result; keep all groups
            # in their original partitions and never select on reference errors.
            seen = set()
            selected = []
            for frame in frames:
                if frame.group_id not in seen:
                    selected.append(frame)
                    seen.add(frame.group_id)
            frames = selected
            ids = {frame.frame_id for frame in frames}
            source = {
                **source,
                "selection": (
                    "first frozen frame per molecule group; no label filtering"
                ),
                "splits": {
                    name: [frame_id for frame_id in values if frame_id in ids]
                    for name, values in source["splits"].items()
                },
            }
            _validate_splits(frames, source["splits"])
        if args.output is not None:
            print(save_reference_dataset(frames, args.output, metadata=source))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"SPICE subset: {exc}\n")
    sizes = ", ".join(f"{name}={len(ids)}" for name, ids in source["splits"].items())
    groups = {frame.group_id for frame in frames}
    print(f"Verified {len(frames)} frames in {len(groups)} groups")
    print(f"Fixed splits: {sizes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
