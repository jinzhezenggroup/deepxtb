"""Import a frozen QCArchive geometry selection without DFT target labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from deepxtb.prediction import canonical_hash, file_hash, structure_hash
from deepxtb.reference_data import (
    ReferenceFrame,
    load_reference_dataset,
    save_reference_dataset,
)

_ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8}
_PARTITIONS = ("train", "validation", "test")
_NAME = re.compile(r"^(.*)-([0-9]+)$")
_BALANCED_LARGE_HOLDOUT = {"15-16": 6, "17-18": 3, "19-22": 2}
_FINE_SMALL_HOLDOUT_TOTALS = {"3-9": 3, "10-12": 9, "13-14": 8}
_FINE_LARGE_HOLDOUT = {
    "15": {"validation": 5, "test": 5},
    "16": {"validation": 5, "test": 5},
    "17": {"validation": 2, "test": 2},
    "18": {"validation": 3, "test": 3},
    "19": {"validation": 3, "test": 2},
    "20": {"validation": 1, "test": 1},
    "21": {"validation": 1, "test": 1},
    "22": {"validation": 0, "test": 1},
}


def _read_pinned(path: Path, expected: str) -> object:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name}: source response SHA-256 mismatch")
    return json.loads(raw)


def _molecule(entry: object, name: str) -> dict:
    if not isinstance(entry, dict) or entry.get("name") != name:
        raise ValueError(f"{name}: source entry name mismatch")
    molecule = entry.get("molecule")
    if not isinstance(molecule, dict):
        raise ValueError(f"{name}: missing QCSchema molecule")
    if (molecule.get("schema_name"), molecule.get("schema_version")) != (
        "qcschema_molecule", 2
    ):
        raise ValueError(f"{name}: unexpected molecule schema")
    return molecule


def _eligible(molecule: dict, minimum: int, maximum: int) -> bool:
    symbols = molecule.get("symbols")
    return (
        isinstance(symbols, list)
        and minimum <= len(symbols) <= maximum
        and all(symbol in _ELEMENTS for symbol in symbols)
        and molecule.get("molecular_charge") == 0
        and molecule.get("molecular_multiplicity") == 1
    )


def _identity(molecule: dict, name: str) -> tuple[int, str, str]:
    identifier = molecule.get("id")
    identifiers = molecule.get("identifiers")
    extras = molecule.get("extras")
    if not isinstance(identifiers, dict) or not isinstance(extras, dict):
        raise ValueError(f"{name}: missing molecule identity")
    digest = identifiers.get("molecule_hash")
    smiles = extras.get("canonical_isomeric_explicit_hydrogen_mapped_smiles")
    if (
        type(identifier) is not int or identifier < 1
        or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{40}", digest) is None
        or not isinstance(smiles, str) or not smiles
    ):
        raise ValueError(f"{name}: invalid molecule identity")
    return identifier, digest, smiles


def _graph(
    molecule: dict, name: str,
) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]:
    symbols = molecule["symbols"]
    bonds = molecule.get("connectivity")
    if not isinstance(bonds, list):
        raise ValueError(f"{name}: missing molecular connectivity")
    matrix = [[0.0] * len(symbols) for _ in symbols]
    for edge in bonds:
        if not isinstance(edge, list) or len(edge) != 3:
            raise ValueError(f"{name}: invalid connectivity edge")
        left, right, order = edge
        if (
            type(left) is not int or type(right) is not int
            or not 0 <= left < len(symbols) or not 0 <= right < len(symbols)
            or left == right or type(order) not in (int, float)
            or order not in (1, 1.5, 2, 3)
            or matrix[left][right] != 0
        ):
            raise ValueError(f"{name}: invalid connectivity edge")
        matrix[left][right] = matrix[right][left] = float(order)
    return tuple(symbols), tuple(tuple(row) for row in matrix)


def _same_graph(left: tuple, right: tuple) -> bool:
    """Exact element/bond graph identity, independent of source atom order."""

    za, aa = left
    zb, ab = right
    if Counter(za) != Counter(zb):
        return False
    n = len(za)
    candidates = [
        [j for j in range(n) if za[i] == zb[j] and
         sorted(x for x in aa[i] if x) == sorted(x for x in ab[j] if x)]
        for i in range(n)
    ]
    order = sorted(range(n), key=lambda i: (len(candidates[i]), za[i] == "H"))
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def match(depth: int) -> bool:
        if depth == n:
            return True
        i = order[depth]
        for j in candidates[i]:
            if j in used or any(aa[i][k] != ab[j][v] for k, v in mapping.items()):
                continue
            mapping[i] = j
            used.add(j)
            if match(depth + 1):
                return True
            used.remove(j)
            del mapping[i]
        return False

    return match(0)


def _structure_fingerprint(frame: ReferenceFrame) -> tuple:
    numbers = frame.atomic_numbers.tolist()
    xyz = frame.positions
    pairs = []
    for i, left in enumerate(numbers):
        for j in range(i + 1, len(numbers)):
            right = numbers[j]
            distance = np.linalg.norm(xyz[i] - xyz[j])
            pairs.append((min(left, right), max(left, right),
                          int(np.rint(distance * 1e8))))
    return tuple(sorted(numbers)), tuple(sorted(pairs))


def _balanced_expansion_splits(
    previous: dict[str, list[str]], eligible: list[str],
    sizes: dict[str, int], seed: str,
) -> dict[str, list[str]]:
    """Retain pilot holdouts and add source-only size-stratified holdouts."""

    prior = set(sum((previous[part] for part in _PARTITIONS), []))
    extra = set(eligible) - prior
    if len(prior) != 109 or len(extra) != 96 or any(
        sizes[group] > 14 for group in prior
    ) or any(not 15 <= sizes[group] <= 22 for group in extra):
        raise ValueError("balanced expansion size cohorts changed")
    selected = {part: list(previous[part]) for part in _PARTITIONS}
    for stratum, count in _BALANCED_LARGE_HOLDOUT.items():
        lower, upper = (int(value) for value in stratum.split("-"))
        ordered = sorted(
            (group for group in extra if lower <= sizes[group] <= upper),
            key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
        )
        if len(ordered) < 2 * count + 1:
            raise ValueError(f"balanced expansion {stratum} is too small")
        selected["validation"].extend(ordered[:count])
        selected["test"].extend(ordered[count:2 * count])
        selected["train"].extend(ordered[2 * count:])
    if set(sum((selected[part] for part in _PARTITIONS), [])) != set(eligible):
        raise ValueError("balanced expansion does not cover eligible groups")
    return {
        part: sorted(groups, key=lambda group: hashlib.sha256(
            f"{seed}:{group}".encode()
        ).hexdigest())
        for part, groups in selected.items()
    }


def _fine_balanced_expansion_splits(
    previous: dict[str, list[str]], eligible: list[str],
    sizes: dict[str, int], seed: str,
) -> dict[str, list[str]]:
    """Keep old holdouts and cover every new atom count in the test set."""

    prior = set(sum((previous[part] for part in _PARTITIONS), []))
    extra = set(eligible) - prior
    if len(prior) != 109 or len(extra) != 96 or any(
        not 3 <= sizes[group] <= 14 for group in prior
    ) or any(not 15 <= sizes[group] <= 22 for group in extra):
        raise ValueError("fine balanced expansion size cohorts changed")

    def key(group: str) -> str:
        return hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()

    selected = {"train": [], "validation": list(previous["validation"]),
                "test": list(previous["test"])}
    for stratum, target in _FINE_SMALL_HOLDOUT_TOTALS.items():
        lower, upper = (int(value) for value in stratum.split("-"))
        candidates = sorted(
            (group for group in previous["train"]
             if lower <= sizes[group] <= upper), key=key,
        )
        validation_needed = target - sum(
            lower <= sizes[group] <= upper for group in previous["validation"]
        )
        test_needed = target - sum(
            lower <= sizes[group] <= upper for group in previous["test"]
        )
        if min(validation_needed, test_needed) < 0 or (
            len(candidates) <= validation_needed + test_needed
        ):
            raise ValueError(f"fine balanced small stratum {stratum} changed")
        selected["validation"].extend(candidates[:validation_needed])
        selected["test"].extend(
            candidates[validation_needed:validation_needed + test_needed]
        )
        selected["train"].extend(candidates[validation_needed + test_needed:])
    for size, holdout in _FINE_LARGE_HOLDOUT.items():
        candidates = sorted(
            (group for group in extra if sizes[group] == int(size)), key=key,
        )
        validation_count, test_count = (
            holdout[part] for part in ("validation", "test")
        )
        if len(candidates) <= validation_count + test_count:
            raise ValueError(f"fine balanced large size {size} changed")
        selected["validation"].extend(candidates[:validation_count])
        selected["test"].extend(
            candidates[validation_count:validation_count + test_count]
        )
        selected["train"].extend(candidates[validation_count + test_count:])
    if [len(selected[part]) for part in _PARTITIONS] != [125, 40, 40] or (
        len(sum((selected[part] for part in _PARTITIONS), [])) != len(eligible)
    ) or set(sum((selected[part] for part in _PARTITIONS), [])) != set(eligible):
        raise ValueError("fine balanced expansion coverage changed")
    return {part: sorted(groups, key=key) for part, groups in selected.items()}


def verify_geometry_manifest(manifest: Path) -> dict:
    """Independently reload a pilot and recheck every stored geometry hash."""

    document = json.loads(manifest.read_text(encoding="utf-8"))
    dataset = load_reference_dataset(manifest)
    metadata = dataset.metadata
    if metadata.get("purpose") != "scc_initial_state_geometries":
        raise ValueError("not an initial-state geometry cohort")
    selection = metadata.get("source_selection")
    if metadata.get("source_selection_sha256") != canonical_hash(selection):
        raise ValueError("source selection identity mismatch")
    splits = metadata.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(_PARTITIONS) or (
        metadata.get("split_sha256") != canonical_hash(splits)
    ):
        raise ValueError("geometry split identity mismatch")
    frames = {frame.frame_id: frame for frame in dataset}
    seen_groups = {}
    for partition, ids in splits.items():
        for frame_id in ids:
            frame = frames[frame_id]
            if seen_groups.setdefault(frame.group_id, partition) != partition:
                raise ValueError("molecule crosses geometry splits")
    if sorted(sum(splits.values(), [])) != sorted(frames):
        raise ValueError("geometry splits do not cover every frame")
    hashes = {frame.frame_id: structure_hash(frame) for frame in dataset}
    if hashes != metadata.get("structure_sha256"):
        raise ValueError("geometry structure hash mismatch")
    stored = metadata.get("array_file_sha256")
    if not isinstance(stored, dict) or set(stored) != set(frames):
        raise ValueError("geometry array hashes do not cover every frame")
    for record in document["records"]:
        name = record["arrays"]
        path = (manifest.parent / name).resolve(strict=True)
        if path.parent != manifest.parent.resolve() or (
            file_hash(path) != stored[record["frame_id"]]
        ):
            raise ValueError("geometry array file hash mismatch")
    if any(frame.energy is not None or frame.forces is not None for frame in dataset):
        raise ValueError("geometry cohort contains reference target labels")
    return metadata


def import_geometry_selection(
    selection_path: Path, dataset_path: Path, names_path: Path, audit_path: Path,
    entries_path: Path, output: Path,
) -> Path:
    """Verify the predeclared source, audit and all selected geometries."""

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("format") != "deepxtb.qcarchive_geometry_selection" or (
        selection.get("version") != 1
    ):
        raise ValueError("unsupported QCArchive geometry selection")
    source, rule = selection["source"], selection["selection"]
    if source["dataset_id"] != 340 or source["dataset_name"] != (
        "SPICE DES Monomers Single Points Dataset v1.1"
    ):
        raise ValueError("unexpected QCArchive source release")
    if (rule["elements"], rule["charge"], rule["multiplicity"]) != (
        ["H", "C", "N", "O"], 0, 1
    ):
        raise ValueError("unsupported native initial-state domain")
    if rule["split_rule"] not in (
        "sort SHA256(seed:group_id), then 87/11/11",
        "retain-pilot-validation-test; all-extra-groups-train; sha256-within-partition",
        "retain-pilot-holdouts; stratified-extra-11-per-holdout; "
        "sha256-within-partition",
        "retain-pilot-holdouts; fine-size-stratified-40-per-holdout; "
        "sha256-within-partition",
    ):
        raise ValueError("unsupported frozen split rule")
    dataset = _read_pinned(dataset_path, source["dataset_response_sha256"])
    if not isinstance(dataset, dict) or (
        dataset.get("id"), dataset.get("name")
    ) != (source["dataset_id"], source["dataset_name"]):
        raise ValueError("source dataset identity mismatch")
    names = _read_pinned(names_path, source["entry_names_response_sha256"])
    audit = _read_pinned(audit_path, source["audit_first_entries_sha256"])
    selected = _read_pinned(entries_path, source["selected_entries_sha256"])
    if not isinstance(names, list) or len(names) != len(set(names)) or (
        not isinstance(audit, dict) or not isinstance(selected, dict)
    ):
        raise ValueError("invalid source response shape or duplicate entry name")
    groups: dict[str, list[str]] = {}
    for name in names:
        match = _NAME.fullmatch(name) if isinstance(name, str) else None
        if match is None:
            raise ValueError("invalid QCArchive entry name")
        groups.setdefault(match[1], []).append(name)
    if set(audit) != {f"{group}-0" for group in groups}:
        raise ValueError("first-entry audit does not cover every source group")
    counts = Counter({
        "source_groups": 0, "rejected_size": 0, "rejected_elements": 0,
        "rejected_charge": 0, "rejected_multiplicity": 0,
        "rejected_existing_cohort": 0,
    })
    eligible_groups = []
    group_sizes: dict[str, int] = {}
    excluded_graphs = {}
    for group in sorted(groups):
        molecule = _molecule(audit[f"{group}-0"], f"{group}-0")
        counts["source_groups"] += 1
        symbols = molecule.get("symbols")
        if not isinstance(symbols, list) or not (
            rule["atom_count_min"] <= len(symbols) <= rule["atom_count_max"]
        ):
            counts["rejected_size"] += 1
        elif not all(symbol in _ELEMENTS for symbol in symbols):
            counts["rejected_elements"] += 1
        elif molecule.get("molecular_charge") != 0:
            counts["rejected_charge"] += 1
        elif molecule.get("molecular_multiplicity") != 1:
            counts["rejected_multiplicity"] += 1
        elif group in rule["excluded_existing_32_frame_groups"]:
            counts["rejected_existing_cohort"] += 1
            excluded_graphs[group] = _graph(molecule, f"{group}-0")
        else:
            eligible_groups.append(group)
            group_sizes[group] = len(symbols)
    if len(eligible_groups) != rule["planned_molecules"]:
        raise ValueError("source audit eligible molecule count changed")
    split_groups = selection["group_splits"]
    if set(split_groups) != set(_PARTITIONS) or any(
        not split_groups[p] for p in _PARTITIONS
    ):
        raise ValueError("all whole-molecule partitions are required")
    if set(sum((split_groups[p] for p in _PARTITIONS), [])) != set(eligible_groups):
        raise ValueError("split groups differ from eligible source molecules")
    if len(sum((split_groups[p] for p in _PARTITIONS), [])) != len(eligible_groups):
        raise ValueError("duplicate molecule crosses source splits")
    def split_key(group: str) -> str:
        return hashlib.sha256(
            f"{rule['split_seed']}:{group}".encode()
        ).hexdigest()

    if rule["split_rule"] == "sort SHA256(seed:group_id), then 87/11/11":
        ordered = sorted(eligible_groups, key=split_key)
        if ordered != sum((split_groups[p] for p in _PARTITIONS), []):
            raise ValueError("frozen molecule split order changed")
    else:
        pilot_path = (
            Path(__file__).resolve().parents[1]
            / "reference_sets/spice_des_initial_pilot_v1/source.json"
        )
        pilot = _read_pinned(pilot_path, rule["pilot_source_sha256"])
        if (
            pilot["source"]["dataset_id"] != source["dataset_id"]
            or pilot["source"]["entry_names_response_sha256"]
            != source["entry_names_response_sha256"]
        ):
            raise ValueError("expanded selection has a different pilot source")
        previous = pilot["group_splits"]
        prior_groups = set(sum(previous.values(), []))
        if not prior_groups < set(eligible_groups):
            raise ValueError("expanded selection loses a pilot group")
        if rule["split_rule"] == (
            "retain-pilot-validation-test; all-extra-groups-train; "
            "sha256-within-partition"
        ):
            if pilot["selection"]["split_seed"] != rule["split_seed"]:
                raise ValueError("expanded selection has a different pilot seed")
            expected = {
                "train": sorted(
                    previous["train"] + list(set(eligible_groups) - prior_groups),
                    key=split_key,
                ),
                "validation": previous["validation"],
                "test": previous["test"],
            }
        else:
            parent_path = pilot_path.with_name("source_10250.json")
            parent = _read_pinned(parent_path, rule["parent_selection_sha256"])
            if (
                parent["source"] != source
                or parent["selection"]["conformer_indices"]
                != rule["conformer_indices"]
            ):
                raise ValueError("balanced expansion source changed")
            if rule["split_rule"].startswith("retain-pilot-holdouts; stratified-extra"):
                if rule["large_holdout_per_stratum"] != _BALANCED_LARGE_HOLDOUT:
                    raise ValueError("balanced expansion strata changed")
                expected = _balanced_expansion_splits(
                    previous, eligible_groups, group_sizes, rule["split_seed"]
                )
            else:
                if (
                    rule["small_holdout_total_per_stratum"]
                    != _FINE_SMALL_HOLDOUT_TOTALS
                    or rule["large_holdout_per_atom_count"]
                    != _FINE_LARGE_HOLDOUT
                ):
                    raise ValueError("fine balanced expansion strata changed")
                expected = _fine_balanced_expansion_splits(
                    previous, eligible_groups, group_sizes, rule["split_seed"]
                )
        if split_groups != expected:
            raise ValueError("expanded molecule split differs from pilot")
    frame_names = sorted(
        f"{group}-{index}" for group in eligible_groups
        for index in rule["conformer_indices"]
    )
    if set(selected) != set(frame_names) or len(frame_names) != rule["planned_frames"]:
        raise ValueError("selected entries do not cover the planned geometries")
    frames = []
    smiles_by_group: dict[str, str] = {}
    group_by_smiles: dict[str, str] = {}
    seen_molecule_ids: set[int] = set()
    seen_molecule_hashes: set[str] = set()
    seen_structures: set[str] = set()
    seen_distance_fingerprints: set[tuple] = set()
    graph_by_group: dict[str, tuple] = {}
    partition_by_group = {group: part for part in _PARTITIONS
                          for group in split_groups[part]}
    size_counts = Counter()
    element_frame_counts = Counter()
    element_molecule_counts = Counter()
    strata = {part: Counter() for part in _PARTITIONS}
    for name in frame_names:
        group = _NAME.fullmatch(name)[1]
        molecule = _molecule(selected[name], name)
        if not _eligible(molecule, rule["atom_count_min"], rule["atom_count_max"]):
            raise ValueError(f"{name}: selected geometry leaves native domain")
        identifier, digest, smiles = _identity(molecule, name)
        if smiles_by_group.setdefault(group, smiles) != smiles:
            raise ValueError(f"{name}: molecule identity changes within group")
        if group_by_smiles.setdefault(smiles, group) != group:
            raise ValueError(f"{name}: molecular identity duplicates another group")
        graph = _graph(molecule, name)
        if group in graph_by_group and graph_by_group[group] != graph:
            raise ValueError(
                f"{name}: atom order or molecular graph changes within group"
            )
        if group not in graph_by_group:
            for old_group, old_graph in excluded_graphs.items():
                if _same_graph(graph, old_graph):
                    raise ValueError(
                        f"{name}: molecular graph duplicates old cohort {old_group}"
                    )
            for previous_group, previous_graph in graph_by_group.items():
                if _same_graph(graph, previous_graph):
                    raise ValueError(
                        f"{name}: molecular graph duplicates group {previous_group}"
                    )
            graph_by_group[group] = graph
            element_molecule_counts.update(set(molecule["symbols"]))
        if identifier in seen_molecule_ids or digest in seen_molecule_hashes:
            raise ValueError(f"{name}: duplicate source molecule or geometry")
        seen_molecule_ids.add(identifier)
        seen_molecule_hashes.add(digest)
        symbols = molecule["symbols"]
        geometry = np.asarray(molecule.get("geometry"), dtype=np.float64)
        if geometry.shape != (3 * len(symbols),) or not np.isfinite(geometry).all():
            raise ValueError(f"{name}: geometry is invalid or not in atom order")
        frame = ReferenceFrame.from_arrays(
            name, group, [_ELEMENTS[symbol] for symbol in symbols],
            geometry.reshape(-1, 3), charge=molecule["molecular_charge"],
            multiplicity=molecule["molecular_multiplicity"],
            method="geometry-only; no DFT target labels", source=source["dataset_name"],
            source_version=source["source_release"], position_unit="bohr",
            electronic_temperature=0.0,
            metadata={"qcarchive_molecule_id": identifier,
                      "qcarchive_molecule_hash": digest,
                      "mapped_smiles": smiles},
        )
        structure = structure_hash(frame)
        if structure in seen_structures:
            raise ValueError(f"{name}: duplicate ordered structure")
        seen_structures.add(structure)
        fingerprint = _structure_fingerprint(frame)
        if fingerprint in seen_distance_fingerprints:
            raise ValueError(f"{name}: duplicate structure under rigid atom relabeling")
        seen_distance_fingerprints.add(fingerprint)
        size_counts[str(len(symbols))] += 1
        element_frame_counts.update(set(symbols))
        stratum = (
            "3-9" if len(symbols) <= 9 else
            "10-12" if len(symbols) <= 12 else
            "13-14" if len(symbols) <= 14 else
            "15-16" if len(symbols) <= 16 else
            "17-18" if len(symbols) <= 18 else "19-22"
        )
        strata[partition_by_group[group]][stratum] += 1
        frames.append(frame)
    splits = {part: [frame.frame_id for frame in frames
                     if partition_by_group[frame.group_id] == part]
              for part in _PARTITIONS}
    counts["included_groups"] = len(eligible_groups)
    counts["included_frames"] = len(frames)
    metadata = {
        "purpose": "scc_initial_state_geometries", "source_selection": selection,
        "source_selection_sha256": canonical_hash(selection),
        "source_response_sha256": source["selected_entries_sha256"],
        "source_audit_counts": dict(counts), "size_counts": dict(size_counts),
        "element_frame_counts": dict(element_frame_counts),
        "element_molecule_counts": dict(element_molecule_counts),
        "size_strata_by_partition": {part: dict(strata[part]) for part in _PARTITIONS},
        "coverage": {part: {"frames": len(splits[part]),
                            "molecules": len(split_groups[part])}
                     for part in _PARTITIONS},
        "splits": splits, "split_sha256": canonical_hash(splits),
        "structure_sha256": {frame.frame_id: structure_hash(frame)
                              for frame in frames},
    }
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    manifest = save_reference_dataset(frames, output, metadata=metadata)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["array_file_sha256"] = {
        record["frame_id"]: file_hash(output / record["arrays"])
        for record in document["records"]
    }
    document["metadata"] = metadata
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, manifest)
    if verify_geometry_manifest(manifest) != metadata:
        raise ValueError("geometry import did not reload identically")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--entry-names", type=Path)
    parser.add_argument("--audit-entries", type=Path)
    parser.add_argument("--selected-entries", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path,
                        help="verify an existing DATA01 pilot without source files")
    args = parser.parse_args()
    if args.verify is not None:
        verified = verify_geometry_manifest(args.verify)
        print(json.dumps({"status": "PASS", "coverage": verified["coverage"],
                          "source_audit_counts": verified["source_audit_counts"]},
                         sort_keys=True))
        return 0
    if any(value is None for value in (
        args.selection, args.dataset, args.entry_names, args.audit_entries,
        args.selected_entries, args.output,
    )):
        parser.error(
            "import requires selection, dataset, names, audit, entries and output"
        )
    print(import_geometry_selection(
        args.selection, args.dataset, args.entry_names, args.audit_entries,
        args.selected_entries, args.output,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
