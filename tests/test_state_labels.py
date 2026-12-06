from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    BackendResult,
    GeometricInitialStateModel,
    GFN2SCCIOResult,
    GFN2SCCState,
    StructureInput,
    load_initial_state_bundle,
    load_reference_dataset,
    save_reference_dataset,
)
from deepxtb.initial_state_model import index_supervised_states, load_supervised_states
from deepxtb.initial_state_train import _loss, _normalization, run_training
from deepxtb.prediction import (
    canonical_hash,
    dataset_identity,
    file_hash,
    structure_hash,
)
from deepxtb.scc_settings import SCCSettings
from deepxtb.state_label_shards import export_sharded_state_labels
from deepxtb.state_labels import export_state_labels, load_state_labels
from tools import import_spice_des_monomers as importer

_SOURCE = "3554cc064baed8f63b84e94d22e2c69010fa6376"


class _Library:
    def __init__(self, path: Path) -> None:
        self._name = str(path)


class _FakeBridge:
    native_backend = "cpu"
    electronic_temperature = 0.0
    _gfn2_scc_io_init = object()
    _compute_gfn2_scc_io = object()

    def __init__(self, library: Path, *, fail_frame: str | None = None) -> None:
        self._library = _Library(library)
        self.fail_frame = fail_frame
        self.calls: list[str] = []
        self.calculation_settings = SCCSettings(
            cpu_threads=1,
            max_scc_iterations=500,
            charge_tolerance=1e-10,
            energy_tolerance=1e-12,
            electronic_temperature=0.0,
        )

    def gfn2_scc_state_singlepoint(
        self, structure: StructureInput, *, request_forces: bool = False
    ) -> GFN2SCCIOResult:
        assert request_forces is False
        frame_id = str(len(self.calls))
        self.calls.append(frame_id)
        if self.fail_frame == frame_id:
            raise RuntimeError("deliberate native failure")
        state = GFN2SCCState(
            structure,
            np.zeros(sum(1 if int(z) == 1 else 2 for z in structure.atomic_numbers)
                     + 9 * structure.atomic_numbers.size),
        )
        settings = self.calculation_settings.as_dict()
        metadata = {
            **settings,
            "method": "GFN2-xTB",
            "backend": "cpu",
            "context_backend": "cpu",
            "native_precision": "float64",
            "scc_backend": "cpu",
            "native_callback": False,
            "scc_validation": "strict",
            "scc_valid": True,
            "scc_converged": True,
            "scc_status": 0,
            "initial_state_source": "default",
            "scc_state_version": 1,
            "scc_start_mode": "fresh",
            "scc_mixer": "modified_broyden",
            "scc_mixer_history": 8,
            "scc_mixer_damping": 0.4,
            "scc_max_iterations": 500,
            "scc_iterations": 4,
            "scc_state_sha256": state.state_sha256,
        }
        result = BackendResult(
            energy=-1.0,
            forces=np.zeros((structure.atomic_numbers.size, 3)),
            charges=np.zeros(structure.atomic_numbers.size),
            metadata=metadata,
        )
        return GFN2SCCIOResult(result=result, state=state, first_residual_rms=0.2)


def _geometry_manifest(tmp_path: Path) -> Path:
    frames, metadata = importer.read_subset()
    frames = [
        replace(frame, energy=None, forces=None, metadata={}, source_units={})
        for frame in frames
    ]

    manifest = save_reference_dataset(
        frames, tmp_path / "geometry",
        metadata={"purpose": "scc_initial_state_geometries"},
    )
    dataset = load_reference_dataset(manifest)
    splits = metadata["splits"]
    hashes = {frame.frame_id: structure_hash(frame) for frame in dataset}
    # Match the published geometry-cohort metadata contract used by #127.
    document = json.loads(manifest.read_text())
    document["metadata"] = {
        "purpose": "scc_initial_state_geometries",
        "source_identity": dataset_identity(manifest),
        "split_sha256": canonical_hash(splits),
        "splits": splits,
        "structure_sha256": hashes,
    }
    manifest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return manifest


def _library(tmp_path: Path) -> Path:
    path = tmp_path / "libxtbloom.so"
    path.write_bytes(b"pinned test library")
    return path


@pytest.fixture
def exported(tmp_path: Path) -> tuple[Path, Path, _FakeBridge]:
    geometry = _geometry_manifest(tmp_path)
    bridge = _FakeBridge(_library(tmp_path))
    output = export_state_labels(
        geometry, tmp_path / "labels", bridge=bridge, source_commit=_SOURCE,
    )
    return geometry, output, bridge


def test_export_and_reload_covers_all_frames(exported) -> None:
    geometry, output, bridge = exported
    labels = load_state_labels(
        output, geometry, expected_source_commit=_SOURCE,
        expected_library_sha256=file_hash(bridge._library._name),
    )
    assert len(labels.records) == 32
    assert len(labels.states) == 32
    assert len(bridge.calls) == 32
    assert [row["frame_id"] for row in labels.records] == [
        frame.frame_id for frame in load_reference_dataset(geometry)
    ]
    assert {name: len(ids) for name, ids in labels.splits.items()} == {
        "train": 16, "validation": 8, "test": 8,
    }
    assert all(row["status"] == "PASS" for row in labels.records)
    assert labels.records[0]["native"]["scc_iterations"] == 4
    state = labels.states[labels.records[0]["frame_id"]]
    np.testing.assert_array_equal(state.values, np.zeros_like(state.values))


def test_sharded_export_resumes_verified_rows_without_recompute(
    exported, tmp_path: Path,
) -> None:
    geometry, original, bridge = exported
    bridge.calls.clear()
    header = tmp_path / "xtbloom.h"
    header.write_text("published fork header")
    target = tmp_path / "sharded"
    assert export_sharded_state_labels(
        geometry, target, bridge=bridge, source_commit=_SOURCE,
        header_path=header, shard_size=7, stop_after_shards=2,
    ) is None
    assert len(bridge.calls) == 14
    complete = export_sharded_state_labels(
        geometry, target, bridge=bridge, source_commit=_SOURCE,
        header_path=header, shard_size=7, resume=True,
    )
    assert len(bridge.calls) == 32
    expected = load_state_labels(original, geometry)
    actual = load_state_labels(complete, geometry)
    assert actual.records == expected.records
    assert actual.provenance["native_header_sha256"] == file_hash(header)
    assert len(actual.states) == 32
    assert len(list(target.glob("shard-*/manifest.json"))) == 5


@pytest.mark.parametrize("mutation", ["state", "incomplete", "settings"])
def test_sharded_resume_rejects_corruption_before_new_solves(
    exported, tmp_path: Path, mutation: str,
) -> None:
    geometry, _, bridge = exported
    bridge.calls.clear()
    header = tmp_path / "xtbloom.h"
    header.write_text("published fork header")
    target = tmp_path / "sharded"
    export_sharded_state_labels(
        geometry, target, bridge=bridge, source_commit=_SOURCE,
        header_path=header, shard_size=7, stop_after_shards=1,
    )
    assert len(bridge.calls) == 7
    if mutation == "state":
        path = target / "shard-00000" / "state-000000.npy"
        path.write_bytes(path.read_bytes() + b"changed")
        pattern = "hash"
    elif mutation == "incomplete":
        path = target / "shard-00000" / "manifest.json"
        document = json.loads(path.read_text())
        document["records"].pop()
        path.write_text(json.dumps(document))
        pattern = "incomplete"
    else:
        header.write_text("changed header")
        pattern = "identity or settings"
    with pytest.raises(ValueError, match=pattern):
        export_sharded_state_labels(
            geometry, target, bridge=bridge, source_commit=_SOURCE,
            header_path=header, shard_size=7, resume=True,
        )
    assert len(bridge.calls) == 7


def test_sharded_export_retains_native_failures(
    tmp_path: Path,
) -> None:
    geometry = _geometry_manifest(tmp_path)
    bridge = _FakeBridge(_library(tmp_path), fail_frame="3")
    header = tmp_path / "xtbloom.h"
    header.write_text("published fork header")
    manifest = export_sharded_state_labels(
        geometry, tmp_path / "sharded", bridge=bridge,
        source_commit=_SOURCE, header_path=header, shard_size=5,
    )
    labels = load_state_labels(manifest, geometry)
    assert len(labels.records) == len(bridge.calls) == 32
    assert labels.records[3]["status"] == "FAIL"
    assert len(labels.states) == 31
    assert not (manifest.parent / "state-000003.npy").exists()


def test_sharded_export_rejects_unconverged_native_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    geometry = _geometry_manifest(tmp_path)
    bridge = _FakeBridge(_library(tmp_path))
    solve = bridge.gfn2_scc_state_singlepoint

    def nonconverged(structure, *, request_forces):
        result = solve(structure, request_forces=request_forces)
        result.result.metadata["scc_converged"] = False
        return result

    monkeypatch.setattr(bridge, "gfn2_scc_state_singlepoint", nonconverged)
    header = tmp_path / "xtbloom.h"
    header.write_text("published fork header")
    manifest = export_sharded_state_labels(
        geometry, tmp_path / "sharded", bridge=bridge,
        source_commit=_SOURCE, header_path=header, shard_size=7,
    )
    labels = load_state_labels(manifest, geometry)
    assert len(labels.records) == len(bridge.calls) == 32
    assert all(row["status"] == "FAIL" for row in labels.records)
    assert not labels.states
    assert not list(manifest.parent.rglob("state-*.npy"))


def test_supervised_reader_keeps_mixed_sizes_and_frozen_splits(exported) -> None:
    geometry, output, bridge = exported
    training_set = load_supervised_states(
        geometry, output,
        expected_library_sha256=file_hash(bridge._library._name),
        expected_source_commit=_SOURCE,
    )
    splits = training_set.partitions
    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 16, "validation": 8, "test": 8,
    }
    assert training_set.coverage == {
        "train": {"planned": 16, "passed": 16, "failed": 0},
        "validation": {"planned": 8, "passed": 8, "failed": 0},
        "test": {"planned": 8, "passed": 8, "failed": 0},
    }
    assert len(training_set.records) == 32
    sizes = {
        row.frame.atomic_numbers.size for rows in splits.values() for row in rows
    }
    assert len(sizes) > 1
    groups = [
        {row.frame.group_id for row in rows} for rows in splits.values()
    ]
    assert all(
        not left & right
        for i, left in enumerate(groups) for right in groups[i + 1:]
    )
    for partition, rows in splits.items():
        assert all(row.partition == partition for row in rows)
        assert all(
            row.state.shell_count + 9 * row.frame.atomic_numbers.size
            == row.state.values.size
            for row in rows
        )


def test_indexed_reader_rechecks_labels_when_used(exported) -> None:
    geometry, output, _ = exported
    indexed = index_supervised_states(geometry, output)
    eager = load_supervised_states(geometry, output)
    for partition in ("train", "validation", "test"):
        for left, right in zip(indexed.partitions[partition],
                               eager.partitions[partition], strict=True):
            np.testing.assert_array_equal(left.state.values, right.state.values)
    first = indexed.partitions["train"][0]
    state_path = output.parent / first.row["state_file"]
    state_path.write_bytes(state_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="during training"):
        _ = first.state


def test_indexed_normalization_matches_eager_route(exported) -> None:
    geometry, output, _ = exported
    eager = load_supervised_states(geometry, output)
    indexed = index_supervised_states(geometry, output)
    np.testing.assert_array_equal(
        _normalization(eager.partitions["train"]),
        _normalization(indexed.partitions["train"]),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA GPU required")
def test_cuda_batch_resume_matches_continuous(exported, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("deepxtb.initial_state_train._require_clean_source",
                        lambda commit: None)
    geometry, labels, _ = exported
    common = dict(code_commit="a" * 40, epochs=2, batch_size=3,
                  checkpoint_every=2, hidden_dim=4, radial_centers=3,
                  device="cuda:0", seed=19)
    whole = run_training(geometry, labels, tmp_path / "whole", **common)
    partial = run_training(geometry, labels, tmp_path / "resumed",
                           stop_after_epoch=1, **common)
    assert partial["status"] == "IN_PROGRESS"
    resumed = run_training(geometry, labels, tmp_path / "resumed",
                           resume=True, **common)
    assert resumed["epochs"] == whole["epochs"]
    assert resumed["optimizer_updates"] == whole["optimizer_updates"] == 12
    assert resumed["metrics"] == whole["metrics"]
    with np.load(tmp_path / "whole" / "best" / "weights.npz") as left:
        with np.load(tmp_path / "resumed" / "best" / "weights.npz") as right:
            for name in left.files:
                np.testing.assert_array_equal(left[name], right[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA GPU required")
def test_full_batch_matches_previous_eager_update(
    exported, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr("deepxtb.initial_state_train._require_clean_source",
                        lambda commit: None)
    geometry, labels, _ = exported
    eager = load_supervised_states(geometry, labels)
    torch.manual_seed(23)
    torch.cuda.manual_seed_all(23)
    reference = GeometricInitialStateModel(hidden_dim=4, radial_centers=3).to("cuda:0")
    scales = torch.as_tensor(_normalization(eager.partitions["train"]),
                             device="cuda:0", dtype=torch.float64)
    optimizer = torch.optim.Adam(reference.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    torch.stack([_loss(reference, item, scales)
                 for item in eager.partitions["train"]]).mean().backward()
    optimizer.step()
    result = run_training(
        geometry, labels, tmp_path / "new", code_commit="a" * 40,
        device="cuda:0", epochs=1, batch_size=16, shuffle=False,
        hidden_dim=4, radial_centers=3, seed=23,
    )
    assert result["optimizer_updates"] == 1
    with np.load(tmp_path / "new" / "best" / "weights.npz") as saved:
        for name, tensor in reference.state_dict().items():
            np.testing.assert_allclose(saved[name], tensor.cpu().numpy(),
                                       rtol=0, atol=1e-12)
    reloaded = load_initial_state_bundle(
        tmp_path / "new" / "best" / "manifest.json", device="cuda:0"
    )
    with torch.no_grad():
        for row in eager.partitions["train"]:
            structure = row.frame.as_structure_input()
            np.testing.assert_allclose(
                reference(structure).values.cpu().numpy(),
                reloaded.model(structure).values.cpu().numpy(),
                rtol=0, atol=1e-12,
            )


def test_native_failure_is_retained_without_a_state(tmp_path: Path) -> None:
    geometry = _geometry_manifest(tmp_path)
    bridge = _FakeBridge(_library(tmp_path), fail_frame="3")
    output = export_state_labels(
        geometry, tmp_path / "labels", bridge=bridge, source_commit=_SOURCE,
    )
    labels = load_state_labels(output, geometry)
    assert labels.records[3]["status"] == "FAIL"
    assert labels.records[3]["failure"]["message"] == "deliberate native failure"
    assert labels.records[3]["frame_id"] not in labels.states
    assert len(bridge.calls) == 32
    training_set = load_supervised_states(geometry, output)
    partition = labels.records[3]["partition"]
    assert len(training_set.records) == 32
    assert training_set.records[3]["status"] == "FAIL"
    assert (
        training_set.records[3]["failure"]["message"]
        == "deliberate native failure"
    )
    assert training_set.coverage[partition]["failed"] == 1
    assert sum(len(rows) for rows in training_set.partitions.values()) == 31
    assert not (output.parent / "state-000003.npy").exists()
    document = json.loads(output.read_text())
    assert document["coverage"][partition]["failed"] == 1
    document["records"][3]["state_file"] = "state-000000.npy"
    output.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="reason and no label"):
        load_state_labels(output, geometry)


def test_loader_rejects_array_mutation(exported) -> None:
    geometry, output, _ = exported
    state_file = output.parent / "state-000000.npy"
    state_file.write_bytes(state_file.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="file hash mismatch"):
        load_state_labels(output, geometry)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_loader_rechecks_array_after_file_hash_update(exported, dtype: str) -> None:
    geometry, output, _ = exported
    state_file = output.parent / "state-000000.npy"
    values = np.load(state_file, allow_pickle=False).astype(dtype)
    values[-1] = 0.1  # Change a multipole without breaking the charge constraint.
    np.save(state_file, values, allow_pickle=False)
    document = json.loads(output.read_text())
    document["records"][0]["file_sha256"] = file_hash(state_file)
    output.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="binary64|packed identity"):
        load_state_labels(output, geometry)


@pytest.mark.parametrize("change", ["manifest", "geometry"])
def test_loader_rejects_changed_source(exported, change: str) -> None:
    geometry, output, _ = exported
    if change == "manifest":
        geometry.write_text(geometry.read_text() + "\n")
    else:
        payload = json.loads(geometry.read_text())
        array_file = geometry.parent / payload["records"][0]["arrays"]
        with np.load(array_file, allow_pickle=False) as arrays:
            numbers, positions = arrays["atomic_numbers"], arrays["positions"]
        np.savez_compressed(
            array_file, atomic_numbers=numbers, positions=positions + 0.1,
        )
    with pytest.raises(ValueError, match="geometry.*mismatch"):
        load_state_labels(output, geometry)


@pytest.mark.parametrize("key,value,message", [
    ("records", [], "every planned frame"),
    ("split_sha256", "0" * 64, "split identity"),
    ("coverage", {}, "coverage mismatch"),
    ("provenance_sha256", "0" * 64, "provenance hash"),
])
def test_loader_rejects_manifest_mismatch(exported, key, value, message) -> None:
    geometry, output, _ = exported
    document = json.loads(output.read_text())
    document[key] = value
    output.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        load_state_labels(output, geometry)


@pytest.mark.parametrize("key,value", [
    ("scc_converged", False), ("scc_converged", 1),
    ("scc_validation", "diagnostic-only"), ("initial_state_source", "external"),
    ("scc_iterations", 0), ("scc_iterations", 501),
    ("charge_tolerance", 1e-6),
])
def test_loader_rejects_invalid_native_evidence(exported, key, value) -> None:
    geometry, output, _ = exported
    document = json.loads(output.read_text())
    document["records"][0]["native"][key] = value
    output.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="native metadata differs|iteration count"):
        load_state_labels(output, geometry)


def test_loader_rejects_unbound_native_metadata(exported) -> None:
    geometry, output, _ = exported
    document = json.loads(output.read_text())
    document["records"][0]["native"]["unbound_note"] = "changed after solve"
    output.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unsupported field"):
        load_state_labels(output, geometry)


def test_loader_rejects_wrong_record_order_and_library(exported) -> None:
    geometry, output, _ = exported
    for expected in (
        {"expected_source_commit": "0" * 40},
        {"expected_library_sha256": "0" * 64},
    ):
        with pytest.raises(ValueError, match="identity mismatch|commit mismatch"):
            load_state_labels(output, geometry, **expected)
    document = json.loads(output.read_text())
    document["records"][0], document["records"][1] = (
        document["records"][1], document["records"][0]
    )
    output.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="record order"):
        load_state_labels(output, geometry)


def test_loader_rejects_state_symlink_outside_artifact(
    exported, tmp_path: Path,
) -> None:
    geometry, output, _ = exported
    state_file = output.parent / "state-000000.npy"
    external = tmp_path / "external.npy"
    state_file.rename(external)
    state_file.symlink_to(external)
    with pytest.raises(ValueError, match="inside its manifest directory"):
        load_state_labels(output, geometry)


def test_export_preserves_invalid_native_evidence_as_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    geometry = _geometry_manifest(tmp_path)
    bridge = _FakeBridge(_library(tmp_path))
    solve = bridge.gfn2_scc_state_singlepoint

    def nonconverged(structure, *, request_forces):
        result = solve(structure, request_forces=request_forces)
        result.result.metadata["scc_converged"] = False
        return result

    monkeypatch.setattr(bridge, "gfn2_scc_state_singlepoint", nonconverged)
    output = export_state_labels(
        geometry, tmp_path / "labels", bridge=bridge, source_commit=_SOURCE,
    )
    labels = load_state_labels(output, geometry)
    assert not labels.states
    assert len(labels.records) == len(bridge.calls) == 32
    assert all(row["status"] == "FAIL" for row in labels.records)
    assert not list(output.parent.glob("*.npy"))


def test_export_rejects_non_cpu_bridge_before_output(tmp_path: Path) -> None:
    geometry = _geometry_manifest(tmp_path)
    bridge = _FakeBridge(_library(tmp_path))
    bridge.native_backend = "cuda"
    with pytest.raises(ValueError, match="CPU"):
        export_state_labels(
            geometry, tmp_path / "labels", bridge=bridge, source_commit=_SOURCE,
        )
    assert not (tmp_path / "labels").exists()
