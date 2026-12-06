"""Combine pinned QCArchive bulkFetch responses for a frozen geometry selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def merge_entries(selection_path: Path, response_dir: Path, output: Path) -> Path:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("format") != "deepxtb.qcarchive_geometry_selection":
        raise ValueError("unsupported geometry selection")
    source = selection["source"]
    hashes = source.get("bulk_response_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("source selection has no pinned bulk responses")
    if output.exists():
        raise FileExistsError(output)
    actual = {path.name for path in response_dir.glob("*.json")}
    if actual != set(hashes):
        raise ValueError("bulk response file set differs from source selection")
    records: dict[str, dict] = {}
    for name, expected_sha in sorted(hashes.items()):
        if Path(name).name != name or len(expected_sha) != 64:
            raise ValueError("invalid pinned bulk response identity")
        raw = (response_dir / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"{name}: bulk response SHA-256 mismatch")
        shard = json.loads(raw)
        if not isinstance(shard, dict):
            raise ValueError(f"{name}: bulk response must be an object")
        if records.keys() & shard.keys():
            raise ValueError("duplicate QCArchive entry across bulk responses")
        records.update(shard)
    groups = set(sum(selection["group_splits"].values(), []))
    indices = selection["selection"]["conformer_indices"]
    expected = {f"{group}-{index}" for group in groups for index in indices}
    if (
        set(records) != expected
        or len(records) != selection["selection"]["planned_frames"]
    ):
        raise ValueError("bulk responses do not cover the selected geometries")
    data = (json.dumps(records, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != source["selected_entries_sha256"]:
        raise ValueError("combined selected entries SHA-256 mismatch")
    output.write_bytes(data)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--response-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(merge_entries(args.selection, args.response_dir, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
