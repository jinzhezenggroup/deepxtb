"""Freeze a geometry-only DATA01 cohort for learning SCC initial states."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from shutil import rmtree

from .prediction import (
    canonical_hash,
    dataset_identity,
    select_frames,
    structure_hash,
)
from .reference_data import load_reference_dataset, save_reference_dataset

_ELEMENTS = {1, 6, 7, 8}


def prepare_geometry_cohort(manifest: Path, output: Path) -> Path:
    """Copy ordered geometries and frozen molecule splits into a new DATA01 dataset."""
    dataset = load_reference_dataset(manifest)
    _, splits = select_frames(dataset, partition="train")
    assert splits is not None
    by_id = {frame.frame_id: frame for frame in dataset}
    structure_hashes = {frame.frame_id: structure_hash(frame) for frame in dataset}
    structure_splits: dict[str, str] = {}
    coverage = {}
    for partition, ids in splits.items():
        groups = set()
        for frame_id in ids:
            frame = by_id[frame_id]
            if (
                (frame.charge, frame.multiplicity) != (0, 1)
                or not set(frame.atomic_numbers) <= _ELEMENTS
            ):
                raise ValueError(f"{frame_id}: expected a neutral H/C/N/O singlet")
            digest = structure_hashes[frame_id]
            if structure_splits.setdefault(digest, partition) != partition:
                raise ValueError(
                    f"{frame_id}: identical ordered geometry crosses splits"
                )
            groups.add(frame.group_id)
        coverage[partition] = {"frames": len(ids), "molecules": len(groups)}

    frames = [
        replace(frame, energy=None, forces=None, metadata={}, source_units={})
        for frame in dataset
    ]
    metadata = {
        "purpose": "scc_initial_state_geometries",
        "source_identity": dataset_identity(manifest),
        "splits": splits,
        "split_sha256": canonical_hash(splits),
        "structure_sha256": structure_hashes,
        "coverage": coverage,
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        return save_reference_dataset(
            frames, output / "manifest.json", metadata=metadata
        )
    except Exception:
        rmtree(output, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="DATA01 manifest with frozen splits"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new output directory"
    )
    args = parser.parse_args()
    try:
        manifest = prepare_geometry_cohort(args.manifest, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"SCC geometry cohort: {exc}\n")
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
