from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from deepxtb import initial_state_pair as pair_module
from deepxtb.initial_state_pair import _compare, _schedule, _summary


def test_schedule_freezes_interleaved_two_warmups_and_thirty_pairs() -> None:
    frames = tuple(
        SimpleNamespace(frame=SimpleNamespace(frame_id=f"frame-{index}"))
        for index in range(8)
    )
    schedule = _schedule(frames)
    assert len(schedule) == 8 * (2 + 30)
    assert schedule[0] == {
        "phase": "warmup", "frame_id": "frame-0", "repeat": 0,
        "routes": ["default", "learned"],
    }
    assert schedule[1]["routes"] == ["learned", "default"]
    assert schedule[32]["routes"] == ["learned", "default"]
    assert sum(row["phase"] == "measured" for row in schedule) == 240


def _attempt(route: str, *, energy: float = -1.0, status: str = "PASS") -> dict:
    return {
        "attempt_id": route, "frame_id": "water-0", "group_id": "water",
        "protocol_sha256": "protocol", "profile": "fixture", "charge": 0,
        "multiplicity": 1, "final_state_version": 1,
        "state_validation": "PASS",
        "phase": "measured", "repeat": 0, "route": route, "natom": 1,
        "attempt_status": status, "wall_ns": 100 if route == "default" else 200,
        "native_status": 0, "scc_converged": True,
        "scc_iterations": 8 if route == "default" else 9,
        "energy_hartree": energy,
        "final_state": [0.0] * 10,
    }


def test_comparator_preserves_negative_iteration_and_timing_evidence() -> None:
    default = _attempt("default")
    learned = _attempt("learned")
    pair = _compare(default, learned, shell_count=1)
    assert pair["comparison_status"] == "same_final_state"
    assert pair["iteration_delta"] == 1
    assert pair["time_ratio_default_over_learned"] == 0.5
    report = _summary([pair], [default, learned])
    assert report["non_improving_iteration_pairs"] == 1
    assert report["slower_or_equal_time_pairs"] == 1


def test_comparator_marks_different_final_state_and_failed_attempt() -> None:
    default = _attempt("default")
    changed = _attempt("learned", energy=-1.0 + 2e-9)
    mismatch = _compare(default, changed, shell_count=1)
    assert mismatch["comparison_status"] == "different_final_state"
    assert mismatch["energy_abs_hartree"] > 1e-9
    failed = _attempt("learned", status="FAIL")
    failed["final_state"] = None
    failed["energy_hartree"] = None
    failure = _compare(default, failed, shell_count=1)
    assert failure["comparison_status"] == "FAIL"
    assert failure["iteration_delta"] is None


def test_cuda_sync_failure_before_native_is_recorded(monkeypatch) -> None:
    frame = SimpleNamespace(
        frame_id="cco-0", group_id="cco", atomic_numbers=np.array([1]),
        charge=0, multiplicity=1, as_structure_input=lambda: object(),
    )
    item = SimpleNamespace(frame=frame)
    monkeypatch.setattr(pair_module, "structure_hash", lambda _: "digest")
    calls = []

    def sync():
        calls.append("sync")
        if len(calls) == 2:
            raise RuntimeError("asynchronous CUDA failure")

    class Model:
        def predict(self, _structure):
            return SimpleNamespace(state_sha256="initial-digest")

    class Bridge:
        def gfn2_scc_state_singlepoint(self, *_args, **_kwargs):
            raise AssertionError("native must not start")

    monkeypatch.setattr(pair_module.torch.cuda, "synchronize", sync)
    row = pair_module._attempt(
        item, Bridge(), Model(), route="learned", phase="measured",
        repeat=0, order=0, attempt_id="a000000", protocol_sha256="protocol",
    )
    assert row["attempt_status"] == "FAIL"
    assert row["failure_stage"] == "post_prediction_sync"
    assert row["scc_attempts"] == 0
    assert row["initial_state_sha256"] == "initial-digest"
    assert row["wall_ns"] is not None
