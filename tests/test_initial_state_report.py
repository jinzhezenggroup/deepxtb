"""The offline auditor must catch a false pair even with matching file digests."""

import json

import pytest

from deepxtb.initial_state_report import _canonical, _sha, audit, write_report


def _write(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _fixture(directory):
    protocol = {
        "format": "deepxtb.initial_state_paired_protocol",
        "version": 1,
        "code_commit": "code",
        "native_library_sha256": "lib",
        "native_source_commit": "source",
        "request_forces": False,
        "tolerances": {
            "relative": 0,
            "energy_abs_hartree": 1e-9,
            "state_component_abs": 1e-8,
        },
        "training_identity": {"label_provenance": {"library_sha256": "lib"}},
        "execution": {
            "native_library_sha256": "lib",
            "native_header_source_commit": "source",
            "cpu_affinity": [7],
        },
        "split_ids": {"train": ["h-0"], "validation": ["o-0"], "test": ["water-0"]},
        "test_frames": [
            {"frame_id": "water-0", "group_id": "water", "structure_sha256": "geometry"}
        ],
        "schedule": [
            {
                "phase": "measured",
                "frame_id": "water-0",
                "repeat": 0,
                "routes": ["default", "learned"],
            }
        ],
        "oracle_frames": ["water-0"],
    }
    _write(directory / "protocol.json", protocol)
    digest = _canonical(protocol)
    base = {
        "protocol_sha256": digest,
        "frame_id": "water-0",
        "group_id": "water",
        "structure_sha256": "geometry",
        "charge": 0,
        "multiplicity": 1,
        "natom": 1,
        "profile": "fixture",
        "attempt_status": "PASS",
        "native_status": 0,
        "scc_converged": True,
        "state_validation": "PASS",
        "final_state_version": 1,
        "energy_hartree": -1.0,
        "first_residual_rms": 0.1,
        "final_state": [0.0] * 10,
    }
    attempts = [
        {
            **base,
            "attempt_id": "a0",
            "phase": "measured",
            "repeat": 0,
            "route": "default",
            "order": 0,
            "initial_state_source": "default",
            "initial_state_sha256": None,
            "wall_ns": 1000,
            "scc_iterations": 2,
        },
        {
            **base,
            "attempt_id": "a1",
            "phase": "measured",
            "repeat": 0,
            "route": "learned",
            "order": 1,
            "initial_state_source": "predicted",
            "initial_state_sha256": "state",
            "wall_ns": 2000,
            "scc_iterations": 3,
        },
        {
            **base,
            "attempt_id": "a2",
            "phase": "oracle",
            "repeat": 0,
            "route": "oracle_generation",
            "order": 0,
            "wall_ns": 1000,
            "scc_iterations": 2,
        },
        {
            **base,
            "attempt_id": "a3",
            "phase": "oracle",
            "repeat": 0,
            "route": "oracle_replay",
            "order": 1,
            "wall_ns": 1000,
            "scc_iterations": 1,
        },
    ]
    (directory / "attempts.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in attempts), encoding="utf-8"
    )
    pair = {
        "phase": "measured",
        "frame_id": "water-0",
        "group_id": "water",
        "repeat": 0,
        "default_attempt_id": "a0",
        "learned_attempt_id": "a1",
        "comparison_status": "same_final_state",
        "protocol_sha256": digest,
        "default_wall_ns": 1000,
        "learned_wall_ns": 2000,
        "default_iterations": 2,
        "learned_iterations": 3,
        "energy_abs_hartree": 0.0,
        "shell_max_abs_e": 0.0,
        "dipole_max_abs_e_bohr": 0.0,
        "quadrupole_max_abs_e_bohr2": 0.0,
        "iteration_delta": 1,
        "time_ratio_default_over_learned": 0.5,
    }
    _write(directory / "pairs.jsonl", pair)
    run = {
        "format": "deepxtb.initial_state_paired_raw",
        "version": 1,
        "status": "COMPLETE",
        "exit_status": 0,
        "code_commit": "code",
        "protocol_sha256": digest,
        "attempts_sha256": _sha(directory / "attempts.jsonl"),
        "pairs_sha256": _sha(directory / "pairs.jsonl"),
        "summary": {
            "scheduled_pairs": 1,
            "same_final_state_pairs": 1,
            "non_improving_iteration_pairs": 1,
            "slower_or_equal_time_pairs": 1,
        },
    }
    _write(directory / "run.json", run)
    return pair, run


def test_offline_report_checks_pair_values_independently(tmp_path):
    pair, run = _fixture(tmp_path)
    result = write_report(tmp_path, tmp_path / "result")
    assert result["same_final_state_pairs"] == 1
    pair["iteration_delta"] = -1
    _write(tmp_path / "pairs.jsonl", pair)
    run["pairs_sha256"] = _sha(tmp_path / "pairs.jsonl")
    _write(tmp_path / "run.json", run)
    with pytest.raises(ValueError, match="iteration_delta"):
        audit(tmp_path)
