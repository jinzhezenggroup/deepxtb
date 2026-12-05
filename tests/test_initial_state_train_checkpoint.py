from __future__ import annotations

import json

import pytest
import torch

from deepxtb.initial_state_train import _load_checkpoint, _save_checkpoint


def test_checkpoint_is_hash_bound_and_rejects_wrong_input(tmp_path) -> None:
    payload = {
        "identity_sha256": "a" * 64,
        "epoch": 2,
        "cursor": 0,
        "updates": 3,
        "permutation": [],
        "model": {"weight": torch.ones(2, dtype=torch.float64)},
    }
    _save_checkpoint(tmp_path, payload, epoch=2, cursor=0, updates=3)
    restored = _load_checkpoint(tmp_path, "a" * 64, 4)
    torch.testing.assert_close(restored["model"]["weight"], payload["model"]["weight"])
    with pytest.raises(ValueError, match="input/config identity"):
        _load_checkpoint(tmp_path, "b" * 64, 4)
    latest = json.loads((tmp_path / "latest.json").read_text())
    checkpoint = tmp_path / latest["file"]
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        _load_checkpoint(tmp_path, "a" * 64, 4)


def test_checkpoint_rejects_invalid_sampler(tmp_path) -> None:
    _save_checkpoint(tmp_path, {
        "identity_sha256": "a" * 64,
        "epoch": 1, "cursor": 1, "updates": 1,
        "permutation": [0, 0, 2, 3],
    }, epoch=1, cursor=1, updates=1)
    with pytest.raises(ValueError, match="sampler"):
        _load_checkpoint(tmp_path, "a" * 64, 4)
