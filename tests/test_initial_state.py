from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepxtb import (
    DeepXTBDPA4Model,
    GFN2SCCState,
    NativeSCCBridge,
    SCCValidationError,
    StructureInput,
)


def water() -> StructureInput:
    return StructureInput(
        np.array([8, 1, 1], dtype=np.int32),
        np.array([[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]]),
        charge=0,
        multiplicity=1,
    )


def test_state_validation_binds_order_and_geometry() -> None:
    structure = water()
    values = np.zeros(31, dtype=np.float64)
    state = GFN2SCCState(structure, values)
    values[0] = 0.01
    assert state.shell_count == 4
    assert state.values[0] == 0.0
    assert state.values.flags.writeable is False
    assert len(state.state_sha256) == 64
    with pytest.raises(ValueError, match="coordinates differ"):
        state._require_geometry(
            StructureInput(structure.atomic_numbers, structure.positions + 0.1)
        )
    with pytest.raises(ValueError, match="shell charges"):
        GFN2SCCState(structure, values)
    with pytest.raises(ValueError, match="state values must have shape"):
        GFN2SCCState(structure, values[:-1])
    with pytest.raises(ValueError, match="finite real numbers"):
        GFN2SCCState(structure, np.full(31, np.nan))
    with pytest.raises(ValueError, match="unsupported reduced GFN2 state version"):
        GFN2SCCState(structure, values, state_version=2)


def test_missing_state_io_does_not_fall_back() -> None:
    bridge = object.__new__(NativeSCCBridge)
    bridge.native_backend = "cpu"
    bridge.electronic_temperature = 0.0
    bridge._gfn2_scc_io_init = None
    bridge._compute_gfn2_scc_io = None
    with pytest.raises(RuntimeError, match="lacks GFN2 SCC state I/O"):
        bridge.gfn2_scc_state_singlepoint(water())


def test_state_io_rejects_unsupported_cuda_requests_before_native_call() -> None:
    bridge = object.__new__(NativeSCCBridge)
    bridge.native_backend = "cuda-host-staged"
    bridge.electronic_temperature = 0.0
    with pytest.raises(ValueError, match="CPU or CUDA-device SCC"):
        bridge.gfn2_scc_state_singlepoint(water())

    bridge.native_backend = "cuda-device"
    with pytest.raises(ValueError, match="does not support forces"):
        bridge.gfn2_scc_state_singlepoint(water(), request_forces=True)

    bridge.electronic_temperature = 1.0e-3
    with pytest.raises(ValueError, match="zero-temperature"):
        bridge.gfn2_scc_state_singlepoint(water())


@pytest.mark.native_cpu
def test_cpu_gfn2_state_export_replay_and_perturbation(
    native_cpu_library: Path, pytestconfig: pytest.Config,
) -> None:
    structure = water()
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        native_backend="cpu",
        cpu_threads=1,
        electronic_temperature=0.0,
        max_scc_iterations=500,
        charge_tolerance=1.0e-10,
        energy_tolerance=1.0e-12,
        projection_mode="native-shell",
    )
    try:
        if bridge._compute_gfn2_scc_io is None or bridge._gfn2_scc_io_init is None:
            message = "xTBloom library lacks the GFN2 SCC state I/O capability"
            if pytestconfig.getoption("require_native"):
                pytest.fail(message)
            pytest.skip(message)
        baseline = bridge.baseline_singlepoint(structure, request_forces=True)
        default = bridge.gfn2_scc_state_singlepoint(structure, request_forces=True)
        replay = bridge.gfn2_scc_state_singlepoint(
            structure, initial_state=default.state, request_forces=True
        )
        perturbed_values = default.state.values.copy()
        perturbed_values[0] += 0.02
        perturbed_values[1] -= 0.02
        perturbed_values[default.state.shell_count] += 0.01
        perturbed = bridge.gfn2_scc_state_singlepoint(
            structure,
            initial_state=GFN2SCCState(structure, perturbed_values),
            request_forces=True,
        )
        permutation = [0, 2, 1]
        reordered = StructureInput(
            structure.atomic_numbers[permutation], structure.positions[permutation]
        )
        with pytest.raises(ValueError, match="coordinates differ"):
            bridge.gfn2_scc_state_singlepoint(reordered, initial_state=default.state)
        bridge.max_scc_iterations = 1
        with pytest.raises(SCCValidationError, match="invalid SCC result"):
            bridge.gfn2_scc_state_singlepoint(structure)
    finally:
        bridge.close()

    assert default.first_residual_rms > 1.0e-4
    assert replay.first_residual_rms < 1.0e-8
    assert perturbed.first_residual_rms != pytest.approx(
        default.first_residual_rms, abs=1.0e-4, rel=0
    )
    assert default.result.energy == pytest.approx(baseline.energy, abs=1e-9, rel=0)
    np.testing.assert_allclose(
        default.result.forces, baseline.forces, atol=1e-9, rtol=0
    )
    print(f"default first residual: {default.first_residual_rms:.12g}")
    for trial in (replay, perturbed):
        delta_energy = abs(trial.result.energy - default.result.energy)
        delta_force = np.max(np.abs(trial.result.forces - default.result.forces))
        delta_state = np.max(np.abs(trial.state.values - default.state.values))
        print(
            f"first residual: {trial.first_residual_rms:.12g}, "
            f"energy delta: {delta_energy:.3g}, force delta: {delta_force:.3g}, "
            f"state delta: {delta_state:.3g}, "
            f"iterations: {trial.result.metadata['scc_iterations']}"
        )
        assert delta_energy <= 1e-9
        assert delta_force <= 1e-9
        assert delta_state <= 1e-8


@pytest.mark.native_cuda
def test_cuda_gfn2_state_export_replay_and_cpu_parity(
    native_cuda_library: Path, pytestconfig: pytest.Config,
) -> None:
    structure = water()
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    settings = dict(
        library_path=native_cuda_library,
        cpu_threads=1,
        electronic_temperature=0.0,
        max_scc_iterations=500,
        charge_tolerance=1.0e-10,
        energy_tolerance=1.0e-12,
        projection_mode="native-shell",
    )
    cpu = NativeSCCBridge(model, native_backend="cpu", **settings)
    try:
        cuda = NativeSCCBridge(model, native_backend="cuda-device", **settings)
        try:
            if cuda._compute_gfn2_scc_io is None or cuda._gfn2_scc_io_init is None:
                message = "CUDA xTBloom library lacks GFN2 SCC state I/O"
                if pytestconfig.getoption("require_native"):
                    pytest.fail(message)
                pytest.skip(message)

            cpu_default = cpu.gfn2_scc_state_singlepoint(structure)
            default = cuda.gfn2_scc_state_singlepoint(structure)
            replay = cuda.gfn2_scc_state_singlepoint(
                structure, initial_state=default.state
            )
            perturbed_values = default.state.values.copy()
            perturbed_values[0] += 0.02
            perturbed_values[1] -= 0.02
            perturbed_values[default.state.shell_count] += 0.01
            perturbed = cuda.gfn2_scc_state_singlepoint(
                structure,
                initial_state=GFN2SCCState(structure, perturbed_values),
            )
            cuda.max_scc_iterations = 1
            with pytest.raises(SCCValidationError, match="invalid SCC result"):
                cuda.gfn2_scc_state_singlepoint(structure)
        finally:
            cuda.close()
    finally:
        cpu.close()

    for trial in (default, replay, perturbed):
        assert trial.result.metadata["context_backend"] == "cuda"
        assert trial.result.metadata["scc_backend"] == "cuda"
        assert trial.result.metadata["scc_converged"] is True
        assert trial.result.metadata["native_callback"] is False
        assert trial.result.metadata["scc_state_io_memory_space"] == "host"
        assert trial.first_residual_rms >= 0.0
        assert abs(trial.result.energy - default.result.energy) <= 1.0e-9
        np.testing.assert_allclose(
            trial.state.values, default.state.values, atol=1.0e-8, rtol=0
        )
    assert default.first_residual_rms > 1.0e-4
    assert replay.first_residual_rms < 1.0e-8
    assert abs(perturbed.first_residual_rms - default.first_residual_rms) > 1.0e-4
    assert abs(default.result.energy - cpu_default.result.energy) <= 1.0e-9
    np.testing.assert_allclose(
        default.state.values, cpu_default.state.values, atol=1.0e-8, rtol=0
    )
