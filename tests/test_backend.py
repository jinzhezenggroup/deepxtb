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
    DeepXTBCalculator,
    DeepXTBDPA4Model,
    NativeSCCBridge,
    StructureInput,
    XTBloomBackend,
    radial_geometry_features,
    scc_train_batch_step,
    scc_train_step,
)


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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_native_scc_bridge_runs_unrestricted_callback() -> None:
    """Exercise the private native callback with charge/spin metadata."""

    numbers = np.array([1, 1])
    positions = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8)
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-cuda129-shared/libxtbloom.so"
    ).is_file(),
    reason="RTX 5090 CUDA host-staged research build is unavailable",
)
def test_cuda_host_staged_callback_keeps_nn_graph() -> None:
    """A CUDA context callback uses host-staged SCC and remains differentiable."""

    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double().cuda()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-cuda129-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-cuda129-shared/libxtbloom.so"
    ).is_file(),
    reason="RTX 5090 CUDA device-training research build is unavailable",
)
def test_cuda_device_training_connects_native_parameter_gradient() -> None:
    """Device-side SCC returns a PyTorch-connected energy gradient."""

    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double().cuda()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-cuda129-shared/libxtbloom.so"
        ),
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
@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_native_force_matches_total_scc_finite_difference(multiplicity: int) -> None:
    """Check the analytic callback force against complete SCC finite differences.

    Double precision is intentional: the native callback and the central
    difference both traverse the SCC loop, so this test isolates force
    assembly rather than float32 cancellation in the Python evaluator.
    """

    torch.manual_seed(9000 + multiplicity)
    native_model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    finite_difference_model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    finite_difference_model.load_state_dict(native_model.state_dict())
    library_path = (
        "/home/jzzeng/codes/xtbloom-deepxtb/"
        "build-deepxtb-shared/libxtbloom.so"
    )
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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_deeptab_projection_mode_matches_total_scc_finite_difference() -> None:
    """Validate the fixed 108-function external projection force path."""

    torch.manual_seed(20260831)
    native_model = DeepXTBDPA4Model(19, 216, hidden_dim=8).double()
    finite_difference_model = DeepXTBDPA4Model(19, 216, hidden_dim=8).double()
    finite_difference_model.load_state_dict(native_model.state_dict())
    library_path = (
        "/home/jzzeng/codes/xtbloom-deepxtb/"
        "build-deepxtb-shared/libxtbloom.so"
    )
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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_native_bridge_accepts_injected_dpa4_geometry_builder() -> None:
    """A custom differentiable geometry backbone can replace the fallback."""

    def geometry_builder(
        numbers: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return radial_geometry_features(numbers, positions, n_radial=2)

    model = DeepXTBDPA4Model(5, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_native_bridge_end_to_end_scc_energy_reaches_model_parameters() -> None:
    """The converged native SCC scalar must retain a trainable NN graph."""

    torch.manual_seed(20260831)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_scc_train_step_uses_total_energy_labels() -> None:
    """The SCC training helper optimizes high-level total-energy labels."""

    torch.manual_seed(20260832)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_scc_batch_step_combines_ragged_member_graphs() -> None:
    """Batch SCC losses support different atom counts in one optimizer step."""

    torch.manual_seed(20260833)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(
    not Path(
        "/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/libxtbloom.so"
    ).is_file(),
    reason="isolated shared xTBloom research build is unavailable",
)
def test_native_analytic_scc_force_is_differentiable() -> None:
    """Native force derivatives can be used directly in a parameter loss."""

    torch.manual_seed(20260834)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA PyTorch is unavailable")
def test_native_cuda_nn_staging_with_cpu_scc() -> None:
    """CUDA-resident NN parameters can stage through the CPU SCC callback."""

    torch.manual_seed(20260835)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double().cuda()
    bridge = NativeSCCBridge(
        model,
        library_path=(
            "/home/jzzeng/codes/xtbloom-deepxtb/"
            "build-deepxtb-shared/libxtbloom.so"
        ),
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
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Invoke one energy callback with a caller-owned reusable density buffer."""

    nao = atom_count
    if len(density_values) != nao * nao:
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
        1,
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
        nao * nao,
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
