from __future__ import annotations

import ctypes
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import deepxtb.native_bridge as native_bridge_module
from deepxtb import (
    BackendResult,
    ChargeSpinCondition,
    DeepXTBCalculator,
    DeepXTBDPA4Model,
    DifferentiableSCCBatchResult,
    DifferentiableSCCResult,
    NativeSCCBridge,
    PDMDescriptorConfig,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    radial_geometry_features,
    scc_train_batch_step,
    scc_train_step,
)


@pytest.mark.portable
def test_xtbloom_public_adapter_maps_charge_spin_and_result(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeResult:
        energy = -1.25
        forces = np.zeros((2, 3))
        charges = np.array([-0.2, 0.2])
        scc_iterations = 7
        scc_converged = True
        scc_status = 0

    class FakeCalculator:
        def __init__(self, *args, **kwargs):
            calls["args"] = args
            calls["kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def singlepoint(self):
            return FakeResult()

    monkeypatch.setitem(
        sys.modules, "xtbloom", types.SimpleNamespace(Calculator=FakeCalculator)
    )
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=3,
    )
    result = XTBloomBackend(backend="cpu").singlepoint(structure)
    assert result.energy == -1.25
    assert result.forces.shape == (2, 3)
    assert calls["args"] == ("GFN2-xTB", structure.atomic_numbers, structure.positions)
    kwargs = calls["kwargs"]
    assert kwargs["charge"] == 0.0
    assert kwargs["multiplicity"] == 3
    assert kwargs["backend"] == "cpu"
    assert result.metadata["scc_converged"] is True
    assert result.metadata["scc_validation"] == "strict"
    assert result.metadata["scc_valid"] is True


@pytest.mark.native_cpu
def test_cpu_zero_model_reproduces_same_library_baseline(
    native_cpu_library: Path,
) -> None:
    """Compare two strict SCC solves with and without a zero correction."""
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=1,
    )
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        native_backend="cpu",
        cpu_threads=1,
        electronic_temperature=0.0,
        max_scc_iterations=250,
        charge_tolerance=1.0e-8,
        energy_tolerance=1.0e-10,
        projection_mode="native-shell",
    )
    try:
        baseline = bridge.baseline_energy(structure)
        corrected = bridge.self_consistent_torch(
            structure,
            correction_model=model,
            backend=XTBloomBackend(sc_bridge=bridge),
        )
    finally:
        bridge.close()

    assert corrected.energy.dtype == torch.float64
    assert corrected.metadata["native_callback"] is True
    assert corrected.metadata["scc_converged"] is True
    assert corrected.metadata["scc_backend"] == "cpu"
    assert corrected.metadata["callback_metadata"]["nn_device"] == "cpu"
    corrected_energy = corrected.energy.item()
    print(
        f"H2 GFN2-xTB CPU FP64, Q=0, M=1, R=1.4 bohr, T=0 K, "
        f"strict SCC: baseline={baseline:.16g} Hartree, "
        f"callback={corrected_energy:.16g} Hartree, "
        f"delta={corrected_energy - baseline:.3g} Hartree, "
        f"callback iterations={corrected.metadata['scc_iterations']}"
    )
    assert corrected.base_energy == pytest.approx(baseline, rel=0.0, abs=1.0e-10)
    assert corrected_energy == pytest.approx(baseline, rel=0.0, abs=1.0e-10)


@pytest.mark.native_cpu
def test_native_scc_bridge_runs_unrestricted_callback(
    native_cpu_library: Path,
) -> None:
    """Exercise the private native callback with charge/spin metadata."""

    numbers = np.array([1, 1])
    positions = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8)
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        force_mode="native",
    )
    try:
        backend = XTBloomBackend(sc_bridge=bridge)
        result = DeepXTBCalculator(model, backend=backend, mode="sc").singlepoint(
            numbers, positions, charge=0.0, multiplicity=3
        )
    finally:
        bridge.close()
    assert np.isfinite(result.energy)
    assert result.metadata["native_callback"] is True
    assert result.metadata["multiplicity"] == 3
    assert result.metadata["spin_channels"] == 2
    assert np.isfinite(result.correction_energy)
    assert result.metadata["strict_nn_forces"] is True
    assert (
        result.metadata["force_components"]
        == "analytic_geometry_and_overlap_projection"
    )
    callback_metadata = result.metadata["callback_metadata"]
    assert callback_metadata["projection_mode"] == "shell-aware-overlap"
    assert callback_metadata["shell_count"] == 2
    assert callback_metadata["shell_orbital_offsets"] == [0, 1, 2]
    assert callback_metadata["shell_to_atom"] == [0, 1]
    assert callback_metadata["shell_angular_momenta"] == [0, 0]


@pytest.mark.native_cuda
def test_cuda_host_staged_callback_keeps_nn_graph(
    native_cuda_library: Path,
) -> None:
    """A CUDA context callback uses host-staged SCC and remains differentiable."""

    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double().cuda()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cuda_library,
        native_backend="cuda-host-staged",
        force_mode="native",
    )
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=3,
    )
    try:
        result = bridge.self_consistent_torch(
            structure,
            correction_model=model,
            backend=XTBloomBackend(sc_bridge=bridge),
        )
        result.energy.backward()
    finally:
        bridge.close()
    assert result.energy.device.type == "cuda"
    assert result.state is not None and result.state.device.type == "cuda"
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.native_cuda
def test_cuda_device_training_connects_native_parameter_gradient(
    native_cuda_library: Path,
) -> None:
    """Device-side SCC returns a PyTorch-connected energy gradient."""

    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double().cuda()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cuda_library,
        native_backend="cuda-device",
        device_training=True,
        force_mode="native",
    )
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=3,
    )
    try:
        result = bridge.self_consistent_torch(
            structure,
            correction_model=model,
            backend=XTBloomBackend(sc_bridge=bridge),
        )
        result.energy.backward()
    finally:
        bridge.close()
    assert result.energy.device.type == "cuda"
    assert result.metadata["end_to_end_scc"] is True
    assert result.metadata["device_parameter_gradients"] is True
    assert model.element_constants.grad is not None
    assert torch.isfinite(model.element_constants.grad).all()


@pytest.mark.parametrize("multiplicity", [1, 3])
@pytest.mark.native_cpu
def test_native_force_matches_total_scc_finite_difference(
    multiplicity: int, native_cpu_library: Path
) -> None:
    """Check the analytic callback force against complete SCC finite differences.

    Double precision is intentional: the native callback and the central
    difference both traverse the SCC loop, so this test isolates force
    assembly rather than float32 cancellation in the Python evaluator.
    """

    torch.manual_seed(9000 + multiplicity)
    native_model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    finite_difference_model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    finite_difference_model.load_state_dict(native_model.state_dict())
    library_path = native_cpu_library
    native_bridge = NativeSCCBridge(
        native_model, library_path=library_path, force_mode="native"
    )
    finite_difference_bridge = NativeSCCBridge(
        finite_difference_model,
        library_path=library_path,
        force_mode="finite_difference",
        finite_difference_step=1.0e-4,
    )
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=multiplicity,
    )
    try:
        native = native_bridge.self_consistent(
            structure,
            correction_model=native_model,
            backend=XTBloomBackend(sc_bridge=native_bridge),
        )
        finite_difference = finite_difference_bridge.self_consistent(
            structure,
            correction_model=finite_difference_model,
            backend=XTBloomBackend(sc_bridge=finite_difference_bridge),
        )
    finally:
        native_bridge.close()
        finite_difference_bridge.close()

    np.testing.assert_allclose(native.energy, finite_difference.energy, atol=1.0e-11)
    np.testing.assert_allclose(
        native.forces, finite_difference.forces, atol=5.0e-6, rtol=0.0
    )


@pytest.mark.native_cpu
def test_deeptab_projection_mode_matches_total_scc_finite_difference(
    native_cpu_library: Path,
) -> None:
    """Validate the fixed 108-function external projection force path."""

    torch.manual_seed(20260831)
    native_model = DeepXTBDPA4Model(19, 216, hidden_dim=8).double()
    finite_difference_model = DeepXTBDPA4Model(19, 216, hidden_dim=8).double()
    finite_difference_model.load_state_dict(native_model.state_dict())
    library_path = native_cpu_library
    native_bridge = NativeSCCBridge(
        native_model,
        library_path=library_path,
        projection_mode="deeptab",
        force_mode="native",
    )
    finite_difference_bridge = NativeSCCBridge(
        finite_difference_model,
        library_path=library_path,
        projection_mode="deeptab",
        force_mode="finite_difference",
        finite_difference_step=1.0e-4,
    )
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=3,
    )
    try:
        native = native_bridge.self_consistent(
            structure,
            correction_model=native_model,
            backend=XTBloomBackend(sc_bridge=native_bridge),
        )
        finite_difference = finite_difference_bridge.self_consistent(
            structure,
            correction_model=finite_difference_model,
            backend=XTBloomBackend(sc_bridge=finite_difference_bridge),
        )
    finally:
        native_bridge.close()
        finite_difference_bridge.close()

    np.testing.assert_allclose(native.energy, finite_difference.energy, atol=1.0e-11)
    np.testing.assert_allclose(
        native.forces, finite_difference.forces, atol=5.0e-6, rtol=0.0
    )
    assert native.metadata["callback_metadata"]["projection_mode"] == "deeptab-108"
    assert native.metadata["callback_metadata"]["projection_orbitals"] == 216


@pytest.mark.native_cpu
def test_native_bridge_accepts_injected_dpa4_geometry_builder(
    native_cpu_library: Path,
) -> None:
    """A custom differentiable geometry backbone can replace the fallback."""

    def geometry_builder(
        numbers: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return radial_geometry_features(numbers, positions, n_radial=2)

    model = DeepXTBDPA4Model(5, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        geometry_builder=geometry_builder,
        force_mode="native",
    )
    try:
        structure = StructureInput(
            np.array([1, 1]),
            np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
            charge=0.0,
            multiplicity=1,
        )
        result = bridge.self_consistent(
            structure,
            correction_model=model,
            backend=XTBloomBackend(sc_bridge=bridge),
        )
    finally:
        bridge.close()
    assert np.isfinite(result.energy)
    assert result.metadata["strict_nn_forces"] is True


@pytest.mark.native_cpu
def test_native_bridge_end_to_end_scc_energy_reaches_model_parameters(
    native_cpu_library: Path,
) -> None:
    """The converged native SCC scalar must retain a trainable NN graph."""

    torch.manual_seed(20260831)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        force_mode="finite_difference",
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=1,
    )
    try:
        native = bridge._compute_native(
            structure, callback_enabled=True, request_forces=False
        )
        result = bridge.self_consistent_torch(
            structure,
            correction_model=model,
            backend=backend,
            request_forces=True,
        )
        assert result.forces is not None
        assert result.forces.shape == (2, 3)
        assert result.metadata["end_to_end_scc"] is True
        assert result.metadata["force_components"] == "finite_difference_total_scc"
        np.testing.assert_allclose(
            result.energy.detach().cpu().numpy(), native.energy, atol=1.0e-11
        )
        loss = (result.energy - (native.energy + 0.25)) ** 2
        loss = loss + 0.1 * result.forces.square().mean()
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
    finally:
        bridge.close()
    assert gradients
    assert any(
        torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        for gradient in gradients
    )


@pytest.mark.native_cpu
def test_scc_train_step_uses_total_energy_labels(
    native_cpu_library: Path,
) -> None:
    """The SCC training helper optimizes high-level total-energy labels."""

    torch.manual_seed(20260832)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        force_mode="native",
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-5)
    try:
        native = bridge._compute_native(
            structure, callback_enabled=True, request_forces=False
        )
        metrics = scc_train_step(
            model,
            bridge,
            structure,
            target_energy=native.energy + 0.1,
            optimizer=optimizer,
            backend=backend,
        )
    finally:
        bridge.close()
    assert metrics["energy_loss"] == pytest.approx(0.01, abs=1.0e-10)
    assert metrics["force_loss"] == 0.0
    assert np.isfinite(metrics["total_loss"])


@pytest.mark.native_cpu
def test_scc_batch_step_combines_ragged_member_graphs(
    native_cpu_library: Path,
) -> None:
    """Batch SCC losses support different atom counts in one optimizer step."""

    torch.manual_seed(20260833)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        force_mode="native",
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    structures = [
        StructureInput(
            np.array([1, 1]),
            np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        ),
        StructureInput(
            np.array([1, 1, 1]),
            np.array(
                [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]]
            ),
            multiplicity=2,
        ),
    ]
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-5)
    try:
        references = [
            bridge._compute_native(
                structure, callback_enabled=True, request_forces=False
            ).energy
            for structure in structures
        ]
        metrics = scc_train_batch_step(
            model,
            bridge,
            structures,
            np.asarray(references) + 0.1,
            optimizer,
            target_forces=[
                np.zeros((structure.atomic_numbers.size, 3))
                for structure in structures
            ],
            backend=backend,
        )
    finally:
        bridge.close()
    assert metrics["batch_size"] == 2.0
    assert metrics["energy_loss"] == pytest.approx(0.01, abs=1.0e-10)
    assert np.isfinite(metrics["force_loss"])


@pytest.mark.native_cpu
def test_native_analytic_scc_force_is_differentiable(
    native_cpu_library: Path,
) -> None:
    """Native force derivatives can be used directly in a parameter loss."""

    torch.manual_seed(20260834)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        force_mode="native",
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )
    try:
        result = bridge.self_consistent_torch(
            structure,
            correction_model=model,
            backend=backend,
            request_forces=True,
        )
        assert result.forces is not None
        assert result.forces.requires_grad
        assert result.metadata["force_mode"] == (
            "analytic_geometry_and_overlap_projection"
        )
        loss = result.energy.square() + result.forces.square().mean()
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
    finally:
        bridge.close()
    assert gradients
    assert any(
        torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        for gradient in gradients
    )


@pytest.mark.native_cpu_cuda
def test_native_cuda_nn_staging_with_cpu_scc(
    native_cpu_library: Path, native_cuda_runtime: bool
) -> None:
    """CUDA-resident NN parameters can stage through the CPU SCC callback."""

    del native_cuda_runtime

    torch.manual_seed(20260835)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double().cuda()
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        force_mode="native",
    )
    backend = XTBloomBackend(sc_bridge=bridge)
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )
    try:
        result = bridge.self_consistent_torch(
            structure,
            correction_model=model,
            backend=backend,
            request_forces=True,
        )
        assert result.energy.device.type == "cuda"
        assert result.state is not None and result.state.device.type == "cuda"
        assert result.forces is not None and result.forces.device.type == "cuda"
        assert result.metadata["callback_metadata"]["nn_device"].startswith("cuda")
        (result.energy.square() + result.forces.square().mean()).backward()
    finally:
        bridge.close()
    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in model.parameters()
    )


class _FakeContextLibrary:
    """Minimal context owner used by callback-only bridge tests."""

    def __init__(self) -> None:
        self.destroyed = False

    def xtbloom_context_destroy(self, _context: ctypes.c_void_p) -> None:
        self.destroyed = True


def _initialize_callback_test_bridge(
    bridge: NativeSCCBridge, model: DeepXTBDPA4Model
) -> None:
    """Install the state needed to exercise the Python callback directly."""

    bridge.model = model
    bridge.cpu_threads = 1
    bridge.max_scc_iterations = 1
    bridge.charge_tolerance = 1.0e-6
    bridge.energy_tolerance = 1.0e-8
    bridge.electronic_temperature = 0.0
    bridge.n_radial = 2
    bridge.projection_width = 1
    bridge.projection_mode = "native-shell"
    bridge.force_mode = "finite_difference"
    bridge.finite_difference_step = 1.0e-4
    bridge.native_backend = "cpu"
    bridge.device_training = False
    bridge.geometry_builder = None
    bridge._lock = threading.RLock()
    bridge._callback_error = None
    bridge._last_callback_metadata = {}
    bridge._last_density_charge = None
    bridge._last_density_spin = None
    bridge._last_correction_energy_tensor = None
    bridge._last_correction_force_tensor = None
    bridge._last_density_state_tensor = None
    bridge._retain_energy_graph = True
    bridge._device_parameter_array = None
    bridge._device_model_spec = None
    bridge._library = _FakeContextLibrary()
    bridge._context = ctypes.c_void_p(1)


def _new_callback_test_bridge(model: DeepXTBDPA4Model) -> NativeSCCBridge:
    """Build a native bridge without loading a shared library."""

    bridge = object.__new__(NativeSCCBridge)
    _initialize_callback_test_bridge(bridge, model)
    return bridge


def _invoke_retained_energy_callback(
    bridge: NativeSCCBridge,
    density_buffer: Any,
    *,
    atom_count: int,
    density_values: tuple[float, ...],
    multiplicity: int = 1,
    spin_channels: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Invoke one energy callback with a caller-owned reusable density buffer."""

    nao = atom_count
    if len(density_values) != spin_channels * nao * nao:
        raise ValueError("density_values must fill the AO density matrix")
    for index in range(len(density_buffer)):
        density_buffer[index] = 0.0
    for index, value in enumerate(density_values):
        density_buffer[index] = value

    numbers = (ctypes.c_int32 * atom_count)(*([1] * atom_count))
    position_values: list[float] = []
    for atom in range(atom_count):
        position_values.extend((1.4 * atom, 0.0, 0.0))
    positions = (ctypes.c_double * (3 * atom_count))(*position_values)
    orbital_to_atom = (ctypes.c_int64 * nao)(*range(nao))
    shell_offsets = (ctypes.c_int64 * (atom_count + 1))(*range(atom_count + 1))
    shell_to_atom = (ctypes.c_int64 * atom_count)(*range(atom_count))
    principal = (ctypes.c_uint8 * atom_count)(*([1] * atom_count))
    angular = (ctypes.c_uint8 * atom_count)(*([0] * atom_count))
    overlap_values = [
        1.0 if row == column else 0.0
        for row in range(nao)
        for column in range(nao)
    ]
    overlap = (ctypes.c_double * (nao * nao))(*overlap_values)
    projection_offsets = (ctypes.c_int64 * (atom_count + 1))(
        *range(atom_count + 1)
    )
    projection_to_atom = (ctypes.c_int64 * atom_count)(*range(atom_count))
    projection_angular = (ctypes.c_uint8 * atom_count)(*([0] * atom_count))
    projection_overlap = (ctypes.c_double * (nao * atom_count))(
        *overlap_values
    )
    energy = (ctypes.c_double * 1)()
    bridge._callback_error = None
    status = bridge._callback_entry(
        ctypes.c_void_p(),
        0,
        native_bridge_module._PHASE_ENERGY,
        spin_channels,
        atom_count,
        nao,
        numbers,
        atom_count,
        positions,
        3 * atom_count,
        orbital_to_atom,
        nao,
        0,
        atom_count,
        shell_offsets,
        atom_count + 1,
        shell_to_atom,
        atom_count,
        principal,
        atom_count,
        angular,
        atom_count,
        0,
        0,
        0.0,
        multiplicity - 1,
        ctypes.cast(density_buffer, ctypes.POINTER(ctypes.c_double)),
        spin_channels * nao * nao,
        overlap,
        nao * nao,
        None,
        0,
        atom_count,
        atom_count,
        projection_offsets,
        atom_count + 1,
        projection_to_atom,
        atom_count,
        projection_angular,
        atom_count,
        projection_overlap,
        nao * atom_count,
        None,
        0,
        None,
        0,
        None,
        0,
        energy,
    )
    if status != native_bridge_module._STATUS_SUCCESS:
        raise AssertionError(
            f"callback failed with status {status}: {bridge._callback_error!r}"
        )
    state = bridge._last_density_state_tensor
    correction = bridge._last_correction_energy_tensor
    if state is None or correction is None:
        raise AssertionError("energy callback did not retain its graph state")
    return state, correction, float(energy[0])


class _CallbackOnlyBridge(NativeSCCBridge):
    """Native bridge facade whose compute call drives the real Python callback."""

    def __init__(self, model: DeepXTBDPA4Model) -> None:
        _initialize_callback_test_bridge(self, model)
        self._test_density_buffer = (ctypes.c_double * 4)()

    def _compute_native(
        self,
        structure: StructureInput,
        *,
        callback_enabled: bool,
        request_forces: bool,
    ) -> BackendResult:
        if request_forces:
            raise AssertionError("force requests are not part of this fixture")
        atom_count = int(structure.atomic_numbers.size)
        if atom_count == 1:
            density_values = (0.2,)
        elif atom_count == 2:
            density_values = (0.8, 0.1, 0.1, 0.6)
        else:
            raise AssertionError("fixture only supports one- and two-atom frames")
        if not callback_enabled:
            return BackendResult(
                energy=10.0,
                forces=np.zeros((atom_count, 3), dtype=np.float64),
                charges=np.zeros(atom_count, dtype=np.float64),
                metadata={
                    "scc_iterations": 1,
                    "scc_converged": True,
                    "scc_status": 0,
                },
            )
        _, _, correction_value = _invoke_retained_energy_callback(
            self,
            self._test_density_buffer,
            atom_count=atom_count,
            density_values=density_values,
            multiplicity=structure.multiplicity,
        )
        return BackendResult(
            energy=10.0 + correction_value,
            forces=np.zeros((atom_count, 3), dtype=np.float64),
            charges=np.zeros(atom_count, dtype=np.float64),
            density_charge=self._last_density_charge,
            density_spin=self._last_density_spin,
            metadata={
                "scc_iterations": 1,
                "scc_converged": True,
                "scc_status": 0,
            },
        )


def test_retained_native_density_survives_reuse_and_context_close() -> None:
    """A retained FP64 state owns storage beyond one native callback."""

    torch.manual_seed(20260915)
    model = DeepXTBDPA4Model(5, 2, hidden_dim=4).double()
    bridge = _new_callback_test_bridge(model)
    library = bridge._library
    density_buffer = (ctypes.c_double * 1)()
    try:
        first_state, first_energy, _ = _invoke_retained_energy_callback(
            bridge,
            density_buffer,
            atom_count=1,
            density_values=(0.2,),
        )
        state_snapshot = first_state.detach().clone()
        energy_snapshot = first_energy.detach().clone()
        (gradient_before,) = torch.autograd.grad(
            first_energy, first_state, retain_graph=True
        )
        gradient_snapshot = gradient_before.detach().clone()

        _invoke_retained_energy_callback(
            bridge,
            density_buffer,
            atom_count=1,
            density_values=(0.8,),
        )
        bridge.close()

        assert isinstance(library, _FakeContextLibrary)
        assert library.destroyed
        torch.testing.assert_close(first_state.detach(), state_snapshot)
        torch.testing.assert_close(first_energy.detach(), energy_snapshot)
        (gradient_after,) = torch.autograd.grad(first_energy, first_state)
        torch.testing.assert_close(gradient_after, gradient_snapshot)
    finally:
        bridge.close()


def test_ragged_batch_retains_states_like_independent_solves() -> None:
    """Serial ragged SCC graphs survive reusable native storage and close."""

    torch.manual_seed(20260916)
    model = DeepXTBDPA4Model(5, 2, hidden_dim=4).double()
    structures = [
        StructureInput(
            np.array([1]),
            np.array([[0.0, 0.0, 0.0]]),
            multiplicity=2,
        ),
        StructureInput(
            np.array([1, 1]),
            np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        ),
    ]
    batch_bridge = _CallbackOnlyBridge(model)
    independent_records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    parameters = tuple(model.parameters())
    independent_parameter_gradients = [
        torch.zeros_like(parameter) for parameter in parameters
    ]
    try:
        batch_result = batch_bridge.self_consistent_torch_batch(
            structures,
            correction_model=model,
            backend=XTBloomBackend(sc_bridge=batch_bridge),
        )
        assert batch_result.states is not None
        assert len(batch_result.states) == len(structures)

        for structure in structures:
            independent_bridge = _CallbackOnlyBridge(model)
            try:
                independent = independent_bridge.self_consistent_torch(
                    structure,
                    correction_model=model,
                    backend=XTBloomBackend(sc_bridge=independent_bridge),
                )
                assert independent.state is not None
                (gradient,) = torch.autograd.grad(
                    independent.energy, independent.state, retain_graph=True
                )
                parameter_gradients = torch.autograd.grad(
                    independent.energy,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                for expected, actual in zip(
                    independent_parameter_gradients,
                    parameter_gradients,
                    strict=True,
                ):
                    if actual is not None:
                        expected.add_(actual.detach())
                independent_records.append(
                    (
                        independent.state.detach().clone(),
                        independent.energy.detach().clone(),
                        gradient.detach().clone(),
                    )
                )
            finally:
                independent_bridge.close()

        batch_bridge.close()
        for index, (expected_state, expected_energy, expected_gradient) in enumerate(
            independent_records
        ):
            state = batch_result.states[index]
            torch.testing.assert_close(state.detach(), expected_state)
            torch.testing.assert_close(
                batch_result.energies[index].detach(), expected_energy
            )
            (gradient,) = torch.autograd.grad(
                batch_result.energies[index], state, retain_graph=True
            )
            torch.testing.assert_close(gradient, expected_gradient)
        batch_parameter_gradients = torch.autograd.grad(
            batch_result.energies.sum(),
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        for expected, actual in zip(
            independent_parameter_gradients,
            batch_parameter_gradients,
            strict=True,
        ):
            if actual is None:
                torch.testing.assert_close(expected, torch.zeros_like(expected))
            else:
                torch.testing.assert_close(actual, expected)

        (post_close_gradient,) = torch.autograd.grad(
            batch_result.energies[0], batch_result.states[0]
        )
        torch.testing.assert_close(
            post_close_gradient, independent_records[0][2]
        )
    finally:
        batch_bridge.close()


class _FakeNativeLibrary:
    """Write deterministic result buffers for bridge validation tests."""

    def __init__(
        self,
        atom_count: int,
        *,
        overall_status: int = 0,
        per_system_status: int = 0,
        converged: int = 1,
        iterations: int = 4,
        energy: float = -1.25,
        charges: np.ndarray | None = None,
        forces: np.ndarray | None = None,
    ) -> None:
        self.overall_status = overall_status
        self.per_system_status = per_system_status
        self.converged = converged
        self.iterations = iterations
        self.energy = energy
        self.charges = (
            np.zeros(atom_count, dtype=np.float64)
            if charges is None
            else np.asarray(charges, dtype=np.float64)
        )
        self.forces = (
            np.zeros((atom_count, 3), dtype=np.float64)
            if forces is None
            else np.asarray(forces, dtype=np.float64)
        )

    @staticmethod
    def _write(buffer, ctype, values) -> None:
        pointer = ctypes.cast(
            ctypes.c_void_p(buffer.data), ctypes.POINTER(ctype)
        )
        for index, value in enumerate(np.asarray(values).reshape(-1)):
            pointer[index] = value.item() if hasattr(value, "item") else value

    def xtbloom_batch_init(self, _batch, _size):
        return 0

    def xtbloom_compute_options_init(self, _options, _size):
        return 0

    def xtbloom_batch_result_init(self, _result, _size):
        return 0

    def xtbloom_compute(self, _context, batch_pointer, options_pointer, result_pointer):
        batch = batch_pointer._obj
        options = options_pointer._obj
        result = result_pointer._obj
        self._write(result.energies, ctypes.c_double, [self.energy])
        self._write(
            result.atomic_charges,
            ctypes.c_double,
            self.charges,
        )
        self._write(result.scc_iterations, ctypes.c_int32, [self.iterations])
        self._write(result.scc_converged, ctypes.c_uint8, [self.converged])
        self._write(
            result.per_system_status,
            ctypes.c_int32,
            [self.per_system_status],
        )
        if options.flags & 2:
            self._write(result.forces, ctypes.c_double, self.forces)
        assert int(batch.total_atoms) == self.charges.size
        return self.overall_status

    def xtbloom_context_destroy(self, _context):
        return None


def _validation_test_structure() -> StructureInput:
    return StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )


def _fake_native_bridge(library: _FakeNativeLibrary) -> NativeSCCBridge:
    bridge = NativeSCCBridge.__new__(NativeSCCBridge)
    bridge.model = DeepXTBDPA4Model(19, 2, hidden_dim=4).double()
    bridge.cpu_threads = 1
    bridge.max_scc_iterations = 12
    bridge.charge_tolerance = 2.0e-6
    bridge.energy_tolerance = 3.0e-8
    bridge.electronic_temperature = 0.0
    bridge.native_backend = "cpu"
    bridge.device_training = False
    bridge._library = library
    bridge.projection_mode = "native-shell"
    bridge._context = ctypes.c_void_p(1)
    bridge._callback_error = None
    bridge._last_callback_metadata = {}
    bridge._last_density_charge = None
    bridge._last_density_spin = None
    bridge._last_correction_energy_tensor = None
    bridge._last_correction_force_tensor = None
    bridge._last_density_state_tensor = None
    bridge._retain_energy_graph = False
    bridge._lock = threading.RLock()
    bridge._set_callback = lambda _enabled: None
    return bridge


@pytest.mark.parametrize(
    ("overall_status", "per_system_status", "converged", "expected"),
    [
        (9, 0, 1, "overall native status=9"),
        (0, 7, 1, "per-system status=7"),
        (0, 0, 0, "scc_converged=False"),
    ],
)
def test_native_strict_validation_rejects_invalid_status(
    overall_status: int,
    per_system_status: int,
    converged: int,
    expected: str,
) -> None:
    library = _FakeNativeLibrary(
        2,
        overall_status=overall_status,
        per_system_status=per_system_status,
        converged=converged,
    )
    bridge = _fake_native_bridge(library)

    with pytest.raises(SCCValidationError, match=expected) as raised:
        bridge._compute_native(
            _validation_test_structure(),
            callback_enabled=False,
            request_forces=False,
        )

    message = str(raised.value)
    assert "member 0" in message
    assert "iterations=4" in message
    assert "max_scc_iterations=12" in message
    assert "charge_tolerance=2e-06" in message
    assert "energy_tolerance=3e-08" in message


@pytest.mark.parametrize(
    ("energy", "charges", "forces", "request_forces", "expected"),
    [
        (np.nan, None, None, False, "energy contains non-finite"),
        (None, np.array([np.nan, 0.0]), None, False, "atomic charges contain"),
        (None, None, np.full((2, 3), np.nan), True, "requested forces contain"),
    ],
)
def test_native_strict_validation_rejects_nonfinite_requested_values(
    energy: float | None,
    charges: np.ndarray | None,
    forces: np.ndarray | None,
    request_forces: bool,
    expected: str,
) -> None:
    library = _FakeNativeLibrary(
        2,
        energy=-1.25 if energy is None else energy,
        charges=charges,
        forces=forces,
    )
    bridge = _fake_native_bridge(library)

    with pytest.raises(SCCValidationError, match=expected):
        bridge._compute_native(
            _validation_test_structure(),
            callback_enabled=False,
            request_forces=request_forces,
        )


def test_diagnostic_singlepoint_exposes_finite_unconverged_state() -> None:
    bridge = _fake_native_bridge(
        _FakeNativeLibrary(2, converged=0, iterations=12)
    )

    result = bridge.diagnostic_singlepoint(_validation_test_structure())

    assert result.energy == pytest.approx(-1.25)
    assert result.metadata["scc_validation"] == "diagnostic-only"
    assert result.metadata["scc_valid"] is False
    assert "scc_converged=False" in result.metadata["scc_validation_error"]


def test_mixed_ao_scc_rejects_model_moved_to_unsupported_device() -> None:
    bridge = _fake_native_bridge(_FakeNativeLibrary(2))
    config = PDMDescriptorConfig(
        mode="smooth_trace", projection_id="native-shell-active-ao-v2"
    )
    model = DeepXTBDPA4Model(19, 8, descriptor_config=config)
    bridge.model = model
    model.to("meta")

    with pytest.raises(ValueError, match="requires CPU or CUDA model tensors"):
        bridge.diagnostic_singlepoint(
            _validation_test_structure(), callback_enabled=True
        )


def test_baseline_energy_rejects_unconverged_scc() -> None:
    bridge = _fake_native_bridge(_FakeNativeLibrary(2, converged=0, iterations=12))

    with pytest.raises(SCCValidationError, match="baseline SCC solve.*scc_converged"):
        bridge.baseline_energy(_validation_test_structure())


def test_public_singlepoint_rejects_unconverged_result(monkeypatch) -> None:
    class FakeResult:
        energy = -1.25
        forces = np.zeros((2, 3))
        charges = np.zeros(2)
        scc_iterations = 8
        scc_converged = False
        scc_status = 0

    class FakeCalculator:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def singlepoint(self):
            return FakeResult()

    monkeypatch.setitem(
        sys.modules, "xtbloom", types.SimpleNamespace(Calculator=FakeCalculator)
    )

    with pytest.raises(SCCValidationError, match="scc_converged=False"):
        XTBloomBackend().singlepoint(_validation_test_structure())


def test_failed_force_stencil_reports_atom_axis_and_sign() -> None:
    model = object()
    bridge = NativeSCCBridge.__new__(NativeSCCBridge)
    bridge.model = model
    bridge.force_mode = "finite_difference"
    bridge.native_backend = "cpu"
    bridge.finite_difference_step = 1.0e-4
    bridge._lock = threading.RLock()
    bridge._check_backend = lambda backend: None

    failed_positions = np.array(
        [
            [0.0, bridge.finite_difference_step, 0.0],
            [1.4, 0.0, 0.0],
        ]
    )

    def fake_native(structure, *, callback_enabled, request_forces):
        del callback_enabled, request_forces
        if np.allclose(
            structure.positions, failed_positions, rtol=0.0, atol=1.0e-12
        ):
            raise SCCValidationError(
                "invalid SCC result for member 0: scc_converged=False; "
                "iterations=3; max_scc_iterations=12; "
                "charge_tolerance=2e-06; energy_tolerance=3e-08",
                member="member 0",
                iterations=np.array([3]),
                max_scc_iterations=12,
                charge_tolerance=2.0e-6,
                energy_tolerance=3.0e-8,
            )
        return BackendResult(
            energy=float(np.square(structure.positions).sum()),
            forces=np.zeros_like(structure.positions),
            charges=np.zeros(structure.atomic_numbers.size),
        )

    bridge._compute_native = fake_native

    with pytest.raises(
        SCCValidationError,
        match=r"force stencil atom=0 axis=1 sign=\+",
    ):
        bridge.self_consistent(
            _validation_test_structure(),
            correction_model=model,
            backend=object(),
        )


def _fake_batch_bridge(
    structures: list[StructureInput],
    *,
    fail_index: int | None = None,
) -> NativeSCCBridge:
    model = object()
    bridge = NativeSCCBridge.__new__(NativeSCCBridge)
    bridge.model = model

    def fake_torch(
        structure,
        *,
        correction_model,
        backend,
        request_forces=False,
    ):
        del correction_model, backend, request_forces
        index = next(i for i, item in enumerate(structures) if item is structure)
        if index == fail_index:
            raise SCCValidationError(
                "invalid SCC result for member 0: per-system status=5; "
                "iterations=4; max_scc_iterations=12; "
                "charge_tolerance=2e-06; energy_tolerance=3e-08",
                member="member 0",
                iterations=np.array([4]),
                max_scc_iterations=12,
                charge_tolerance=2.0e-6,
                energy_tolerance=3.0e-8,
            )
        value = torch.tensor(1.25 + index, dtype=torch.float64)
        return DifferentiableSCCResult(
            energy=value,
            base_energy=float(value),
            metadata={"scc_validation": "strict", "scc_valid": True},
        )

    bridge.self_consistent_torch = fake_torch
    bridge._test_model = model
    return bridge


def test_batch_failure_identifies_original_member() -> None:
    structures = [
        _validation_test_structure(),
        StructureInput(
            np.array([1, 1, 1]),
            np.array(
                [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]]
            ),
            multiplicity=2,
        ),
    ]
    bridge = _fake_batch_bridge(structures, fail_index=1)

    with pytest.raises(SCCValidationError, match="batch member 1"):
        bridge.self_consistent_torch_batch(
            structures,
            correction_model=bridge._test_model,
            backend=object(),
        )


def test_batch_success_preserves_member_energies() -> None:
    structures = [
        _validation_test_structure(),
        StructureInput(
            np.array([1, 1, 1]),
            np.array(
                [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]]
            ),
            multiplicity=2,
        ),
    ]
    bridge = _fake_batch_bridge(structures)

    result = bridge.self_consistent_torch_batch(
        structures,
        correction_model=bridge._test_model,
        backend=object(),
    )

    torch.testing.assert_close(
        result.energies,
        torch.tensor([1.25, 2.25], dtype=torch.float64),
    )
    assert [item["scc_valid"] for item in result.metadata] == [True, True]


def test_strict_training_stops_before_optimizer_step_on_scc_failure() -> None:
    model = DeepXTBDPA4Model(1, 1, hidden_dim=4).double()
    structure = _validation_test_structure()
    bridge = types.SimpleNamespace()

    def fail(*args, **kwargs):
        del args, kwargs
        raise SCCValidationError(
            "invalid SCC result for member 0: scc_converged=False; "
            "iterations=12; max_scc_iterations=12; "
            "charge_tolerance=2e-06; energy_tolerance=3e-08"
        )

    bridge.self_consistent_torch = fail
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    step_calls: list[bool] = []
    original_step = optimizer.step

    def counted_step(*args, **kwargs):
        step_calls.append(True)
        return original_step(*args, **kwargs)

    optimizer.step = counted_step
    before = [parameter.detach().clone() for parameter in model.parameters()]

    with pytest.raises(SCCValidationError):
        scc_train_step(
            model,
            bridge,
            structure,
            target_energy=0.0,
            optimizer=optimizer,
            backend=object(),
        )

    assert not step_calls
    for parameter, previous in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, previous)


def test_strict_training_rejects_diagnostic_result() -> None:
    model = DeepXTBDPA4Model(1, 1, hidden_dim=4).double()
    structure = _validation_test_structure()
    bridge = types.SimpleNamespace()
    bridge.self_consistent_torch = lambda *args, **kwargs: DifferentiableSCCResult(
        energy=torch.tensor(0.0, dtype=torch.float64, requires_grad=True),
        metadata={
            "scc_validation": "diagnostic-only",
            "scc_valid": False,
            "scc_validation_error": "scc_converged=False",
        },
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)

    with pytest.raises(
        SCCValidationError,
        match="cannot consume diagnostic-only",
    ):
        scc_train_step(
            model,
            bridge,
            structure,
            target_energy=0.0,
            optimizer=optimizer,
            backend=object(),
        )


def test_calculator_batch_failure_identifies_original_member() -> None:
    model = DeepXTBDPA4Model(1, 1, hidden_dim=2).double()
    structures = [_validation_test_structure(), _validation_test_structure()]

    class FailingBackend:
        def singlepoint(self, structure):
            if structure is structures[1]:
                raise SCCValidationError(
                    "invalid SCC result for member 0: scc_converged=False; "
                    "iterations=5; max_scc_iterations=12; "
                    "charge_tolerance=2e-06; energy_tolerance=3e-08",
                    member="member 0",
                    iterations=np.array([5]),
                    max_scc_iterations=12,
                    charge_tolerance=2.0e-6,
                    energy_tolerance=3.0e-8,
                )
            return BackendResult(
                energy=-1.25,
                forces=np.zeros_like(structure.positions),
                charges=np.zeros(structure.atomic_numbers.size),
            )

    calculator = DeepXTBCalculator(model, backend=FailingBackend(), mode="base")
    with pytest.raises(SCCValidationError, match="batch member 1"):
        calculator.batch_singlepoint(structures)


def test_strict_batch_training_rejects_diagnostic_member() -> None:
    model = DeepXTBDPA4Model(1, 1, hidden_dim=4).double()
    structures = [_validation_test_structure(), _validation_test_structure()]
    bridge = types.SimpleNamespace()
    bridge.self_consistent_torch_batch = (
        lambda *args, **kwargs: types.SimpleNamespace(
            energies=torch.tensor(
                [0.0, 0.0], dtype=torch.float64, requires_grad=True
            ),
            metadata=[
                {"scc_validation": "strict", "scc_valid": True},
                {
                    "scc_validation": "diagnostic-only",
                    "scc_valid": False,
                    "scc_iterations": 12,
                    "scc_max_iterations": 12,
                    "charge_tolerance": 2.0e-6,
                    "energy_tolerance": 3.0e-8,
                    "scc_validation_error": "scc_converged=False",
                },
            ],
        )
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)

    with pytest.raises(
        SCCValidationError,
        match="batch member 1",
    ):
        scc_train_batch_step(
            model,
            bridge,
            structures,
            target_energies=[0.0, 0.0],
            optimizer=optimizer,
            backend=object(),
        )


def test_calculator_rejects_diagnostic_public_result() -> None:
    model = DeepXTBDPA4Model(1, 1, hidden_dim=2).double()
    structure = _validation_test_structure()

    class DiagnosticBackend:
        def singlepoint(self, value: StructureInput) -> BackendResult:
            return BackendResult(
                energy=-1.0,
                forces=np.zeros_like(value.positions),
                charges=np.zeros(value.atomic_numbers.size),
                metadata={
                    "scc_validation": "diagnostic-only",
                    "scc_valid": False,
                    "scc_validation_error": "scc_converged=False",
                },
            )

        def self_consistent(self, value, *, correction_model):
            raise AssertionError("strict path should not be used")

    calculator = DeepXTBCalculator(
        model,
        backend=DiagnosticBackend(),
        mode="base",
    )
    with pytest.raises(
        SCCValidationError,
        match="cannot consume diagnostic-only",
    ):
        calculator.singlepoint(
            structure.atomic_numbers,
            structure.positions,
        )


def test_zero_force_weight_skips_scc_force_requests() -> None:
    """Inactive force labels do not trigger single or ragged force solves."""

    class CountingBridge:
        def __init__(self) -> None:
            self.requests: list[bool] = []

        def self_consistent_torch(
            self,
            structure: StructureInput,
            *,
            correction_model: DeepXTBDPA4Model,
            backend: XTBloomBackend,
            request_forces: bool = False,
        ) -> DifferentiableSCCResult:
            del backend
            self.requests.append(request_forces)
            energy = next(correction_model.parameters()).reshape(-1)[0]
            forces = (
                energy.expand(structure.atomic_numbers.size, 3)
                if request_forces
                else None
            )
            return DifferentiableSCCResult(energy=energy, forces=forces)

        def self_consistent_torch_batch(
            self,
            structures: list[StructureInput],
            *,
            correction_model: DeepXTBDPA4Model,
            backend: XTBloomBackend,
            request_forces: bool = False,
        ) -> DifferentiableSCCBatchResult:
            del backend
            self.requests.append(request_forces)
            parameter = next(correction_model.parameters()).reshape(-1)[0]
            energies = torch.stack(
                [parameter + float(index) for index in range(len(structures))]
            )
            if not request_forces:
                return DifferentiableSCCBatchResult(energies=energies)
            max_atoms = max(item.atomic_numbers.size for item in structures)
            forces = energies[:, None, None].expand(-1, max_atoms, 3)
            atom_mask = torch.zeros(
                (len(structures), max_atoms), dtype=torch.bool
            )
            for index, structure in enumerate(structures):
                atom_mask[index, : structure.atomic_numbers.size] = True
            return DifferentiableSCCBatchResult(
                energies=energies,
                forces=forces,
                atom_mask=atom_mask,
            )

    torch.manual_seed(20260915)
    model = DeepXTBDPA4Model(2, 2, hidden_dim=4).double()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    bridge = CountingBridge()
    structure = StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
    )

    single_metrics = scc_train_step(
        model,
        bridge,
        structure,
        target_energy=0.0,
        target_forces=np.zeros((2, 3)),
        optimizer=optimizer,
        force_weight=0.0,
    )
    batch_metrics = scc_train_batch_step(
        model,
        bridge,
        [structure, structure],
        target_energies=np.zeros(2),
        target_forces=[np.zeros((2, 3)), np.zeros((2, 3))],
        optimizer=optimizer,
        force_weight=0.0,
    )

    assert bridge.requests == [False, False]
    assert single_metrics["force_loss"] == 0.0
    assert batch_metrics["force_loss"] == 0.0


@pytest.mark.parametrize("spin_channels", [1, 2])
def test_smooth_cpu_callback_preserves_density_convention(spin_channels: int) -> None:
    """A nonzero Python callback matches direct smooth energy and AO derivatives."""

    torch.manual_seed(66)
    config = PDMDescriptorConfig(
        mode="smooth_trace", charge_orders=(1, 2), spin_orders=(1, 2)
    )
    model = DeepXTBDPA4Model(5, 4, hidden_dim=4, descriptor_config=config).double()
    bridge = _new_callback_test_bridge(model)
    values = (
        (0.8, 0.1, 0.1, 0.6)
        if spin_channels == 1
        else (0.5, 0.08, 0.08, 0.35, 0.3, 0.02, 0.02, 0.25)
    )
    density_buffer = (ctypes.c_double * len(values))(*values)
    multiplicity = 1 if spin_channels == 1 else 3
    try:
        state, energy, numeric_energy = _invoke_retained_energy_callback(
            bridge,
            density_buffer,
            atom_count=2,
            density_values=values,
            multiplicity=multiplicity,
            spin_channels=spin_channels,
        )
        numbers = torch.tensor([[1, 1]])
        positions = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
        )
        charge = state.detach().sum(dim=1)
        spin = (
            state.detach()[:, 0] - state.detach()[:, 1]
            if spin_channels == 2
            else torch.zeros_like(charge)
        )
        direct = model.correction_from_density(
            radial_geometry_features(numbers, positions, n_radial=2),
            numbers,
            ChargeSpinCondition(multiplicity=multiplicity),
            charge,
            [torch.eye(2, dtype=torch.float64).reshape(2, 2, 1)],
            spin,
        )
        assert abs(numeric_energy) > 1.0e-12
        torch.testing.assert_close(energy, direct.energy[0])
        assert numeric_energy == pytest.approx(float(direct.energy[0].detach()))
        (state_gradient,) = torch.autograd.grad(energy, state)
        if spin_channels == 1:
            torch.testing.assert_close(state_gradient[:, 0], direct.potential_charge)
        else:
            torch.testing.assert_close(state_gradient[:, 0], direct.potential_alpha)
            torch.testing.assert_close(state_gradient[:, 1], direct.potential_beta)
        metadata = bridge._last_callback_metadata["descriptor"]
        assert metadata["descriptor_id"] == "pdm-smooth-trace-v1"
        assert metadata["projection_id"] == "native-shell-v1"
        assert metadata["shell_sizes"] == [1]
        assert metadata["output_width"] == 4
    finally:
        bridge.close()
