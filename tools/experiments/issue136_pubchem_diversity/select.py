"""Freeze source-only PubChem molecule identities before native labels or training."""

import collections
import hashlib
import json
import os
from pathlib import Path

import networkx as nx

ROOT = Path(os.environ["DEEPXTB_ISSUE136_WORKDIR"]).resolve()
DATA = ROOT / "source"
OLD = ROOT / "old"
SEED = "deepxtb-136-pubchem-diversity-500-v1"
ALLOWED = {"H", "C", "N", "O"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(group, stage):
    return hashlib.sha256(f"{SEED}:{stage}:{group}".encode()).hexdigest()


def graph(mol):
    symbols = mol["symbols"]
    result = nx.Graph()
    for i, symbol in enumerate(symbols):
        result.add_node(i, element=symbol)
    for i, j, order in mol["connectivity"]:
        result.add_edge(i, j, order=str(order))
    return result


def ghash(mol):
    return nx.weisfeiler_lehman_graph_hash(
        graph(mol), node_attr="element", edge_attr="order"
    )


def same(a, b):
    return nx.is_isomorphic(
        graph(a),
        graph(b),
        node_match=lambda x, y: x["element"] == y["element"],
        edge_match=lambda x, y: x["order"] == y["order"],
    )


def stratum(row):
    n = len(row["molecule"]["symbols"])
    size = (
        "4-14" if n <= 14 else "15-22" if n <= 22 else "23-28" if n <= 28 else "29-34"
    )
    elems = set(row["molecule"]["symbols"])
    return (
        row["source_id"],
        size,
        "N" if "N" in elems else "noN",
        "O" if "O" in elems else "noO",
    )


def quota(groups, count):
    buckets = collections.defaultdict(list)
    for item in groups:
        buckets[item["stratum"]].append(item)
    base = {s: len(v) * count // len(groups) for s, v in buckets.items()}
    residual = count - sum(base.values())
    order = sorted(buckets, key=lambda s: (-(len(buckets[s]) * count % len(groups)), s))
    for s in order[:residual]:
        base[s] += 1
    assert sum(base.values()) == count
    return buckets, base


sources = {}
by_hash = collections.defaultdict(list)
old_selection = json.loads((OLD / "source_10250_balanced.json").read_text())
old_groups = set(sum(old_selection["group_splits"].values(), []))
old_audit = json.loads((OLD / "audit_entries.json").read_text())
for name, row in old_audit.items():
    if name.endswith("-0") and name[:-2] in old_groups:
        mol = row["molecule"]
        by_hash[ghash(mol)].append(("old:" + name, mol))

candidates = []
for source_id in (405, 406):
    dataset_path = DATA / f"dataset-{source_id}.json"
    names_path = DATA / f"names-{source_id}.json"
    names = json.loads(names_path.read_text())
    dataset = json.loads(dataset_path.read_text())
    assert dataset["id"] == source_id and "SPICE PubChem Set" in dataset["name"]
    first_names = sorted({name.rsplit("-", 1)[0] + "-0" for name in names})
    audit_paths = sorted(DATA.glob(f"audit-response-{source_id}-*.json"))
    audit = {}
    for path in audit_paths:
        rows = json.loads(path.read_text())
        assert not set(audit) & set(rows)
        audit.update(rows)
    assert set(audit) == set(first_names)
    sources[str(source_id)] = {
        "dataset_name": dataset["name"],
        "dataset_sha256": digest(dataset_path),
        "names_sha256": digest(names_path),
        "audit_sha256": {p.name: digest(p) for p in audit_paths},
        "source_groups": len(first_names),
    }
    for name in first_names:
        row = audit[name]
        mol = row["molecule"]
        symbols = mol["symbols"]
        if not (
            len(symbols) <= 34
            and set(symbols) <= ALLOWED
            and mol["molecular_charge"] == 0
            and mol["molecular_multiplicity"] == 1
        ):
            continue
        group = f"{source_id}:{name[:-2]}"
        if not isinstance(mol.get("connectivity"), list):
            raise ValueError(f"{group}: missing connectivity")
        hash_ = ghash(mol)
        if any(same(mol, prior) for _, prior in by_hash[hash_]):
            continue
        by_hash[hash_].append((group, mol))
        candidates.append(
            {
                "group_id": group,
                "source_id": source_id,
                "entry_group": name[:-2],
                "atoms": len(symbols),
                "formula": mol["identifiers"]["molecular_formula"],
                "stratum": stratum({"source_id": source_id, "molecule": mol}),
                "graph_hash": hash_,
                "mapped_smiles": mol["extras"][
                    "canonical_isomeric_explicit_hydrogen_mapped_smiles"
                ],
            }
        )

assert len(candidates) >= 500, f"only {len(candidates)} unique eligible groups"
chosen = sorted(candidates, key=lambda x: key(x["group_id"], "pool"))[:500]
buckets, quotas = quota(chosen, 50)
splits = {"train": [], "validation": [], "test": []}
for s, members in sorted(buckets.items()):
    ordered = sorted(members, key=lambda x: key(x["group_id"], "split"))
    k = quotas[s]
    splits["test"].extend(x["group_id"] for x in ordered[:k])
    splits["validation"].extend(x["group_id"] for x in ordered[k : 2 * k])
    splits["train"].extend(x["group_id"] for x in ordered[2 * k :])
assert {p: len(v) for p, v in splits.items()} == {
    "train": 400,
    "validation": 50,
    "test": 50,
}
train_rows = [x for x in chosen if x["group_id"] in set(splits["train"])]
low_buckets, low_quotas = quota(train_rows, 160)
low_train = []
for s, members in sorted(low_buckets.items()):
    ordered = sorted(members, key=lambda x: key(x["group_id"], "low"))
    low_train.extend(x["group_id"] for x in ordered[: low_quotas[s]])
assert len(low_train) == 160
selection = {
    "format": "deepxtb.qca_diversity_selection",
    "version": 1,
    "seed": SEED,
    "allowed_elements": sorted(ALLOWED),
    "charge": 0,
    "multiplicity": 1,
    "atom_count_max": 34,
    "sources": sources,
    "excluded_old_selection_sha256": digest(OLD / "source_10250_balanced.json"),
    "candidate_count_after_graph_dedup": len(candidates),
    "chosen": chosen,
    "splits": {p: sorted(v) for p, v in splits.items()},
    "low_diversity_train_groups": sorted(low_train),
    "high_train_frames_per_group": 20,
    "low_train_frames_per_group": 50,
    "validation_test_frames_per_group": 20,
    "conformer_selection": (
        "maximin heavy atom pair-distance with fixed SHA256 starting frame; "
        "reject near duplicates below 0.02 bohr mean pair-distance deviation"
    ),
}
out = ROOT / "selection.json"
assert not out.exists()
out.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
print(
    json.dumps(
        {
            "candidate_count": len(candidates),
            "selection_sha256": digest(out),
            "split_groups": {p: len(v) for p, v in splits.items()},
            "low_train_groups": len(low_train),
            "size_by_split": {
                p: dict(
                    collections.Counter(
                        next(x["stratum"][1] for x in chosen if x["group_id"] == g)
                        for g in groups
                    )
                )
                for p, groups in splits.items()
            },
        },
        sort_keys=True,
    )
)
