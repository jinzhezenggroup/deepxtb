"""Real CPU SCC failure gates, distinct from injected ABI failures."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    NativeSCCBridge,
    PDMDescriptorConfig,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    scc_train_batch_step,
    scc_train_step,
)

pytestmark = pytest.mark.native_cpu


def _assert_equal(actual, expected) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_equal(left, right)
    else:
        assert actual == expected


@pytest.fixture
def native_training_case(native_cpu_library: Path):
    torch.manual_seed(20261126)
    model = DeepXTBDPA4Model(
        19, 8, hidden_dim=8, output_scale=0.1,
        descriptor_config=PDMDescriptorConfig(mode="smooth_trace", scale=4.0),
    ).double()
    structure = StructureInput(
        np.array([6, 8]), np.array([[0., 0., 0.], [2.13, 0., 0.]])
    )
    bridge = NativeSCCBridge(
        model, library_path=native_cpu_library, projection_mode="native-shell",
        max_scc_iterations=500, charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    backend = XTBloomBackend(
        sc_bridge=bridge, max_scc_iterations=500,
        charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    try:
        result = bridge.self_consistent_torch(
            structure, correction_model=model, backend=backend,
        )
        assert result.metadata["scc_valid"] is True
        assert result.metadata["scc_converged"] is True
        print("converged CO:", result.metadata, "energy:", result.energy.item())
        # Populate Adam's moments with a real valid SCC update, so preserving
        # optimizer state after failure is stronger than checking an empty dict.
        scc_train_step(
            model, bridge, structure, result.energy.item() + 0.01,
            optimizer, backend=backend,
        )
        assert optimizer.state
        yield model, structure, bridge, backend, optimizer
    finally:
        bridge.close()


@pytest.mark.parametrize("failure", ["central", "displaced", "batch"])
def test_real_native_failure_prevents_update(
    native_training_case, failure: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, structure, bridge, backend, optimizer = native_training_case
    before_model = copy.deepcopy(model.state_dict())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    step_calls = []
    monkeypatch.setattr(optimizer, "step", lambda *args, **kwargs: step_calls.append(1))
    compute = bridge._compute_native
    failed_solves = []
    second = StructureInput(
        structure.atomic_numbers, structure.positions + np.array([0.0, 0.2, 0.0]),
    )

    def limited_compute(current, **kwargs):
        limit = bridge.max_scc_iterations
        should_fail = (
            failure == "central"
            or failure == "displaced"
            and not np.array_equal(current.positions, structure.positions)
            or failure == "batch"
            and np.array_equal(current.positions, second.positions)
        )
        if should_fail:
            # Exercise the real solver with an insufficient budget, never an
            # injected status, fabricated result or synthetic exception.
            bridge.max_scc_iterations = 1
        try:
            return compute(current, **kwargs)
        except SCCValidationError as error:
            failed_solves.append(error)
            raise
        finally:
            bridge.max_scc_iterations = limit

    monkeypatch.setattr(bridge, "_compute_native", limited_compute)
    expected = {
        "central": "corrected SCC solve",
        "displaced": r"force stencil atom=0 axis=0 sign=\+",
        "batch": "batch member 1",
    }[failure]
    with pytest.raises(SCCValidationError, match=expected) as raised:
        if failure == "batch":
            scc_train_batch_step(
                model, bridge, [structure, second], [-6., -6.], optimizer,
                backend=backend,
            )
        else:
            scc_train_step(
                model, bridge, structure, -6., optimizer, backend=backend,
                target_forces=np.zeros((2, 3)) if failure == "displaced" else None,
                force_weight=1.0 if failure == "displaced" else 0.0,
            )
    print(f"expected real {failure} failure:", raised.value)
    assert len(failed_solves) == 1
    assert raised.value.max_scc_iterations == 1
    assert raised.value.charge_tolerance == 1e-10
    assert raised.value.energy_tolerance == 1e-12
    assert "iterations=" in str(raised.value)
    assert not step_calls
    _assert_equal(model.state_dict(), before_model)
    _assert_equal(optimizer.state_dict(), before_optimizer)
