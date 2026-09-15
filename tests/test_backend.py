from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBCalculator,
    DeepXTBDPA4Model,
    DifferentiableSCCBatchResult,
    DifferentiableSCCResult,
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
