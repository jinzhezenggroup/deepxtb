from __future__ import annotations

import ctypes
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    BackendResult,
    DeepXTBCalculator,
    DeepXTBDPA4Model,
    DifferentiableSCCResult,
    NativeSCCBridge,
    SCCValidationError,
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
    assert result.metadata["scc_validation"] == "strict"
    assert result.metadata["scc_valid"] is True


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
    bridge.model = object()
    bridge.cpu_threads = 1
    bridge.max_scc_iterations = 12
    bridge.charge_tolerance = 2.0e-6
    bridge.energy_tolerance = 3.0e-8
    bridge.electronic_temperature = 0.0
    bridge.native_backend = "cpu"
    bridge.device_training = False
    bridge._library = library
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
