"""Import two frozen, equal-frame, molecule-disjoint PubChem cohorts."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from deepxtb.prediction import canonical_hash, file_hash, structure_hash
from deepxtb.reference_data import (
    ReferenceFrame,
    load_reference_dataset,
    save_reference_dataset,
)

ROOT = Path(os.environ["DEEPXTB_ISSUE136_WORKDIR"]).resolve()
ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8}
PARTITIONS = ("train", "validation", "test")


def verify_geometry_manifest(manifest):
    document = json.loads(manifest.read_text())
    dataset = load_reference_dataset(manifest)
    metadata = dataset.metadata
    frames = {frame.frame_id: frame for frame in dataset}
    assert metadata["purpose"] == "scc_initial_state_geometries"
    assert metadata["source_selection_sha256"] == canonical_hash(
        metadata["source_selection"]
    )
    assert metadata["split_sha256"] == canonical_hash(metadata["splits"])
    assert set(sum(metadata["splits"].values(), [])) == set(frames)
    assert metadata["structure_sha256"] == {
        name: structure_hash(frame) for name, frame in frames.items()
    }
    parts = {}
    for part, ids in metadata["splits"].items():
        for name in ids:
            group = frames[name].group_id
            if parts.setdefault(group, part) != part:
                raise ValueError("molecule crosses splits")
    assert metadata["array_file_sha256"] == {
        row["frame_id"]: file_hash(manifest.parent / row["arrays"])
        for row in document["records"]
    }
    assert all(
        frame.energy is None and frame.forces is None for frame in frames.values()
    )
    return metadata


def _distance_features(molecule):
    symbols = molecule["symbols"]
    xyz = np.asarray(molecule["geometry"], dtype=np.float64).reshape(-1, 3)
    atoms = [i for i, symbol in enumerate(symbols) if symbol != "H"]
    if len(atoms) < 2:
        atoms = list(range(len(symbols)))
    return np.array(
        [
            np.linalg.norm(xyz[i] - xyz[j])
            for p, i in enumerate(atoms)
            for j in atoms[p + 1 :]
        ],
        dtype=np.float64,
    )


def _choose_distinct(group, molecules, seed):
    names = sorted(molecules, key=lambda name: int(name.rsplit("-", 1)[1]))
    assert len(names) == 50 and [int(x.rsplit("-", 1)[1]) for x in names] == list(
        range(50)
    )
    vectors = np.stack([_distance_features(molecules[name]) for name in names])
    delta = vectors[:, None, :] - vectors[None, :, :]
    distances = np.sqrt(np.mean(delta * delta, axis=2))
    np.fill_diagonal(distances, np.inf)
    near_pairs = int(np.count_nonzero(np.triu(distances < 0.02, k=1)))
    order = sorted(
        range(50),
        key=lambda i: hashlib.sha256(f"{seed}:{group}:{i}".encode()).hexdigest(),
    )
    selected = [order[0]]
    remaining = set(range(50)) - set(selected)
    while len(selected) < 35:
        pick = max(
            remaining,
            key=lambda i: (float(np.min(distances[i, selected])), -order.index(i)),
        )
        if float(np.min(distances[pick, selected])) < 0.02:
            break
        selected.append(pick)
        remaining.remove(pick)
    return selected, near_pairs, float(np.max(distances[np.isfinite(distances)]))


def _allocate_indices(selection, orders, spreads):
    result = {}
    for part in PARTITIONS:
        groups = selection["splits"][part]
        quota = {group: min(20, len(orders[group])) for group in groups}
        target = 20 * len(groups)
        deficit = target - sum(quota.values())
        ranked = sorted(groups, key=lambda group: (-spreads[group], group))
        while deficit:
            before = deficit
            for group in ranked:
                if quota[group] < len(orders[group]):
                    quota[group] += 1
                    deficit -= 1
                    if not deficit:
                        break
            if deficit == before:
                raise ValueError(f"{part}: insufficient distinct conformers")
        result.update({group: orders[group][: quota[group]] for group in groups})
    return result


def _write_cohort(
    name, records, chosen_indices, selection, response_hashes, conformer_hash
):
    low = name == "low"
    low_train = set(selection["low_diversity_train_groups"])
    group_parts = {
        group: part for part, groups in selection["splits"].items() for group in groups
    }
    included = set(selection["splits"]["validation"] + selection["splits"]["test"])
    included.update(low_train if low else selection["splits"]["train"])
    frames = []
    splits = {part: [] for part in PARTITIONS}
    size_counts = collections.Counter()
    size_by_part = {part: collections.Counter() for part in PARTITIONS}
    for group in sorted(included):
        part = group_parts[group]
        mols = records[group]
        indices = (
            set(range(50)) if low and part == "train" else set(chosen_indices[group])
        )
        source_id, entry_group = group.split(":", 1)
        for i in sorted(indices):
            entry_name = f"{entry_group}-{i}"
            molecule = mols[entry_name]
            symbols = molecule["symbols"]
            frame = ReferenceFrame.from_arrays(
                f"{source_id}:{entry_name}",
                group,
                [ELEMENTS[symbol] for symbol in symbols],
                np.asarray(molecule["geometry"], dtype=np.float64).reshape(-1, 3),
                charge=0,
                multiplicity=1,
                method="geometry-only; no DFT target labels",
                source=selection["sources"][source_id]["dataset_name"],
                source_version="SPICE PubChem v1.3",
                position_unit="bohr",
                electronic_temperature=0.0,
                metadata={
                    "qcarchive_dataset_id": int(source_id),
                    "qcarchive_molecule_id": molecule["id"],
                    "qcarchive_molecule_hash": molecule["identifiers"]["molecule_hash"],
                    "mapped_smiles": molecule["extras"][
                        "canonical_isomeric_explicit_hydrogen_mapped_smiles"
                    ],
                },
            )
            frames.append(frame)
            splits[part].append(frame.frame_id)
            size = str(len(symbols))
            size_counts[size] += 1
            size_by_part[part][size] += 1
    assert {part: len(ids) for part, ids in splits.items()} == {
        "train": 8000,
        "validation": 1000,
        "test": 1000,
    }
    assert len(frames) == 10000
    selection_hash = file_hash(ROOT / "selection.json")
    metadata = {
        "purpose": "scc_initial_state_geometries",
        "cohort": f"pubchem-diversity-{name}-v1",
        "source_selection": selection,
        "source_selection_sha256": canonical_hash(selection),
        "source_selection_file_sha256": selection_hash,
        "conformer_selection_file_sha256": conformer_hash,
        "source_response_sha256": canonical_hash(response_hashes),
        "source_response_files_sha256": response_hashes,
        "size_counts": dict(size_counts),
        "size_strata_by_partition": {p: dict(size_by_part[p]) for p in PARTITIONS},
        "coverage": {
            p: {
                "frames": len(splits[p]),
                "molecules": len(
                    {
                        frame.group_id
                        for frame in frames
                        if frame.frame_id in set(splits[p])
                    }
                ),
            }
            for p in PARTITIONS
        },
        "splits": splits,
        "split_sha256": canonical_hash(splits),
        "structure_sha256": {frame.frame_id: structure_hash(frame) for frame in frames},
    }
    output = ROOT / "inputs" / f"geometry-{name}"
    if output.exists():
        raise FileExistsError(output)
    manifest = save_reference_dataset(frames, output, metadata=metadata)
    document = json.loads(manifest.read_text())
    document["metadata"]["array_file_sha256"] = {
        row["frame_id"]: file_hash(output / row["arrays"])
        for row in document["records"]
    }
    temporary = output / "manifest.json.tmp"
    temporary.write_text(
        json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    os.replace(temporary, manifest)
    verified = verify_geometry_manifest(manifest)
    assert verified == document["metadata"]
    return {
        "cohort": name,
        "manifest_sha256": file_hash(manifest),
        "coverage": metadata["coverage"],
        "split_sha256": metadata["split_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-sha256", required=True)
    args = parser.parse_args()
    selection_path = ROOT / "selection.json"
    if file_hash(selection_path) != args.selection_sha256:
        raise ValueError("selection changed after freeze")
    selection = json.loads(selection_path.read_text())
    if selection["candidate_count_after_graph_dedup"] < 500:
        raise ValueError("insufficient source candidates")
    chosen = selection["chosen"]
    assert len(chosen) == 500 and len({x["group_id"] for x in chosen}) == 500
    selected_groups = {x["group_id"] for x in chosen}
    records = {group: {} for group in selected_groups}
    response_hashes = {}
    for source_id in (405, 406):
        paths = sorted((ROOT / "source").glob(f"response-{source_id}-*.json"))
        expected_names = [
            f"{x['entry_group']}-{i}"
            for x in chosen
            if x["source_id"] == source_id
            for i in range(50)
        ]
        seen_names = set()
        for path in paths:
            response_hashes[path.name] = file_hash(path)
            rows = json.loads(path.read_text())
            if seen_names & set(rows):
                raise ValueError("duplicate response name")
            seen_names.update(rows)
            for name, row in rows.items():
                group = f"{source_id}:{name.rsplit('-', 1)[0]}"
                if group in selected_groups:
                    if row["name"] != name:
                        raise ValueError(f"{name}: source entry name mismatch")
                    records[group][name] = row["molecule"]
        if not set(expected_names) <= seen_names:
            raise ValueError(f"{source_id}: incomplete response coverage")
    all_hashes = set()
    all_structures = set()
    orders = {}
    near_pairs = {}
    spreads = {}
    for item in chosen:
        group = item["group_id"]
        mols = records[group]
        source_id, entry_group = group.split(":", 1)
        if len(mols) != 50:
            raise ValueError(f"{group}: incomplete 50-conformer coverage")
        template = mols[f"{entry_group}-0"]
        original = (
            template["symbols"],
            template["connectivity"],
            template["extras"]["canonical_isomeric_explicit_hydrogen_mapped_smiles"],
        )
        for name, mol in mols.items():
            if (
                mol["symbols"],
                mol["connectivity"],
                mol["extras"]["canonical_isomeric_explicit_hydrogen_mapped_smiles"],
            ) != original:
                raise ValueError(f"{name}: changed molecular graph or atom order")
            if (
                mol["molecular_charge"] != 0
                or mol["molecular_multiplicity"] != 1
                or len(mol["symbols"]) != item["atoms"]
            ):
                raise ValueError(f"{name}: unsupported electronic state or size")
            geometry = np.asarray(mol["geometry"], dtype=np.float64)
            if (
                geometry.shape != (3 * item["atoms"],)
                or not np.isfinite(geometry).all()
            ):
                raise ValueError(f"{name}: invalid geometry")
            molecule_hash = mol["identifiers"]["molecule_hash"]
            if molecule_hash in all_hashes:
                raise ValueError(f"{name}: duplicate source molecule hash")
            all_hashes.add(molecule_hash)
            xyz = geometry.reshape(-1, 3)
            structure = tuple(
                np.round(
                    [
                        np.linalg.norm(xyz[i] - xyz[j])
                        for i in range(item["atoms"])
                        for j in range(i + 1, item["atoms"])
                    ],
                    8,
                )
            )
            pair = (item["graph_hash"], structure)
            if pair in all_structures:
                raise ValueError(f"{name}: duplicate geometry up to rigid transform")
            all_structures.add(pair)
        orders[group], near_pairs[group], spreads[group] = _choose_distinct(
            group, mols, selection["seed"]
        )
    chosen_indices = _allocate_indices(selection, orders, spreads)
    conformer_path = ROOT / "conformer_selection.json"
    if conformer_path.exists():
        raise FileExistsError(conformer_path)
    conformer_path.write_text(
        json.dumps(
            {
                "format": "deepxtb.qca_diversity_conformer_selection",
                "version": 1,
                "source_selection_sha256": file_hash(selection_path),
                "selection_rule": (
                    "heavy_atom_pair_distance_maximin_0p02_bohr; "
                    "min20_then_redistribute_to_flexible_max35"
                ),
                "indices_by_group": chosen_indices,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    conformer_hash = file_hash(conformer_path)
    high = _write_cohort(
        "high", records, chosen_indices, selection, response_hashes, conformer_hash
    )
    low = _write_cohort(
        "low", records, chosen_indices, selection, response_hashes, conformer_hash
    )
    high_meta = json.loads((ROOT / "inputs/geometry-high/manifest.json").read_text())[
        "metadata"
    ]
    low_meta = json.loads((ROOT / "inputs/geometry-low/manifest.json").read_text())[
        "metadata"
    ]
    assert high_meta["splits"]["validation"] == low_meta["splits"]["validation"]
    assert high_meta["splits"]["test"] == low_meta["splits"]["test"]
    result = {
        "status": "PASS",
        "selection_file_sha256": file_hash(selection_path),
        "response_files_sha256": response_hashes,
        "near_duplicate_pairs_below_0p02_bohr": sum(near_pairs.values()),
        "conformer_selection_sha256": conformer_hash,
        "quota_min": min(map(len, chosen_indices.values())),
        "quota_max": max(map(len, chosen_indices.values())),
        "quota_under20": sum(len(v) < 20 for v in chosen_indices.values()),
        "quota_over20": sum(len(v) > 20 for v in chosen_indices.values()),
        "high": high,
        "low": low,
    }
    out = ROOT / "inputs" / "import-summary.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "selection_file_sha256",
                    "near_duplicate_pairs_below_0p02_bohr",
                    "high",
                    "low",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
