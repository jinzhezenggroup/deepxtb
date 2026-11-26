from __future__ import annotations

import numpy as np
import pytest
import torch

from deepxtb import (
    ChargeSpinCondition,
    DeepXTBDPA4Model,
    NativeSCCBridge,
    PDMDescriptorConfig,
    TrainingFrame,
    collate_training_frames,
    load_training_frame,
    make_charge_spin_descriptor,
    radial_feature_dim,
    save_training_frame,
)


def _descriptor_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    density = torch.tensor(
        [[[0.8, 0.1, 0.0], [0.1, 0.4, 0.2], [0.0, 0.2, 0.6]]],
        dtype=torch.float64,
    )
    spin = torch.tensor(
        [[[0.2, 0.0, 0.1], [0.0, -0.1, 0.0], [0.1, 0.0, 0.3]]],
        dtype=torch.float64,
    )
    overlap = torch.tensor(
        [
            [[1.0, 0.0], [0.1, 0.2]],
            [[0.0, 0.4], [1.0, 0.0]],
            [[0.2, 0.1], [0.0, 1.0]],
        ],
        dtype=torch.float64,
    )
    return density, spin, overlap


def test_smooth_trace_invariants_and_metadata() -> None:
    density, spin, overlap = _descriptor_inputs()
    config = PDMDescriptorConfig(
        mode="smooth_trace",
        scale=2.0,
        charge_orders=(1, 2, 3),
        spin_orders=(1, 2),
    )
    descriptor = make_charge_spin_descriptor(
        density, [overlap], spin, config=config
    )
    swapped = make_charge_spin_descriptor(
        density, [overlap], -spin, config=config
    )

    orthogonal, _ = torch.linalg.qr(
        torch.tensor(
            [[1.0, 2.0, 0.0], [-2.0, 1.0, 1.0], [0.0, -1.0, 1.0]],
            dtype=torch.float64,
        )
    )
    transformed_density = orthogonal @ density @ orthogonal.transpose(-1, -2)
    transformed_spin = orthogonal @ spin @ orthogonal.transpose(-1, -2)
    transformed_overlap = torch.einsum("ij,jap->iap", orthogonal, overlap)
    transformed = make_charge_spin_descriptor(
        transformed_density,
        [transformed_overlap],
        transformed_spin,
        config=config,
    )

    assert descriptor.fused.shape == (1, 2, 5)
    assert torch.allclose(descriptor.fused, swapped.fused, atol=1.0e-12)
    assert torch.allclose(descriptor.fused, transformed.fused, atol=1.0e-12)
    assert descriptor.metadata == {
        "mode": "smooth_trace",
        "projection_id": "native-shell-v1",
        "descriptor_id": "pdm-smooth-trace-v1",
        "scale": 2.0,
        "charge_orders": [1, 2, 3],
        "spin_orders": [1, 2],
        "shell_sizes": [2],
        "output_width": 5,
    }


def test_smooth_trace_supports_second_order_autograd() -> None:
    density, spin, overlap = _descriptor_inputs()
    density = density.requires_grad_(True)
    spin = spin.requires_grad_(True)
    config = PDMDescriptorConfig(
        mode="smooth_trace", charge_orders=(1, 2), spin_orders=(1, 2)
    )

    def function(charge: torch.Tensor, spin_density: torch.Tensor) -> torch.Tensor:
        return make_charge_spin_descriptor(
            charge, [overlap], spin_density, config=config
        ).fused.sum()

    assert torch.autograd.gradcheck(
        function, (density, spin), eps=1.0e-6, atol=1.0e-6, rtol=1.0e-5
    )
    assert torch.autograd.gradgradcheck(
        function, (density, spin), eps=1.0e-5, atol=1.0e-5, rtol=1.0e-4
    )


def test_mixed_ao_trace_matches_unpadded_spectral_oracle() -> None:
    density, spin, overlap = _descriptor_inputs()
    counts = (1, 2)
    config = PDMDescriptorConfig(
        mode="smooth_trace",
        projection_id="native-shell-active-ao-v2",
        scale=2.0,
        charge_orders=(1, 2, 3),
        spin_orders=(1, 2),
    )
    wanted = []
    for atom, count in enumerate(counts):
        block = overlap[:, atom, :count].numpy()
        charge_eigenvalues = np.linalg.eigvalsh(block.T @ density[0].numpy() @ block)
        spin_eigenvalues = np.linalg.eigvalsh(block.T @ spin[0].numpy() @ block)
        wanted.append([
            *(np.mean((charge_eigenvalues / 2.0) ** k) for k in (1, 2, 3)),
            *(np.mean((spin_eigenvalues / 2.0) ** k) for k in (2, 4)),
        ])

    original = make_charge_spin_descriptor(
        density, [overlap], spin, config=config, active_ao_counts=counts
    )
    torch.testing.assert_close(original.fused[0], torch.from_numpy(np.array(wanted)))
    assert original.metadata["active_ao_counts"] == [1, 2]
    assert original.metadata["descriptor_id"] == "pdm-smooth-trace-v2"

    # Nonzero junk in the inactive columns must not contribute, even through
    # a derivative. The one-atom projection also removes all storage padding.
    wider = torch.nn.functional.pad(overlap, (0, 2), value=10.0).requires_grad_()
    padded = make_charge_spin_descriptor(
        density, [wider], -spin, config=config, active_ao_counts=counts
    )
    alone = make_charge_spin_descriptor(
        density, [overlap[:, :1, :1]], spin, config=config, active_ao_counts=(1,)
    )
    torch.testing.assert_close(padded.fused, original.fused)
    torch.testing.assert_close(alone.fused[:, 0], original.fused[:, 0])
    (gradient,) = torch.autograd.grad(padded.fused.sum(), wider)
    assert torch.count_nonzero(gradient[:, 0, 1:]) == 0
    assert torch.count_nonzero(gradient[:, 1, 2:]) == 0
    assert torch.count_nonzero(gradient[:, :, 0]) > 0


def test_mixed_ao_trace_checks_metadata_and_mixed_derivatives() -> None:
    density, spin, overlap = _descriptor_inputs()
    config = PDMDescriptorConfig(
        mode="smooth_trace",
        projection_id="native-shell-active-ao-v2",
        charge_orders=(1, 2),
        spin_orders=(1, 2),
    )
    assert PDMDescriptorConfig.from_dict(config.to_dict()) == config
    mismatched = {**config.to_dict(), "descriptor_id": "pdm-smooth-trace-v1"}
    with pytest.raises(ValueError, match="pdm-smooth-trace-v2"):
        PDMDescriptorConfig.from_dict(mismatched)
    for invalid in (None, (1,), (0, 2), (1, 3), (True, 2), (1.0, 2)):
        with pytest.raises(ValueError, match="active_ao_counts"):
            make_charge_spin_descriptor(
                density, [overlap], config=config, active_ao_counts=invalid
            )
    with pytest.raises(ValueError, match="does not accept active_ao_counts"):
        make_charge_spin_descriptor(
            density, [overlap], config=PDMDescriptorConfig(mode="smooth_trace"),
            active_ao_counts=(1, 2),
        )

    def function(
        charge: torch.Tensor, spin_density: torch.Tensor, projection: torch.Tensor
    ) -> torch.Tensor:
        return make_charge_spin_descriptor(
            charge, [projection], spin_density, config=config, active_ao_counts=(1, 2)
        ).fused.sum()

    variables = tuple(t.requires_grad_() for t in (density, spin, overlap))
    assert torch.autograd.gradcheck(function, variables)
    assert torch.autograd.gradgradcheck(function, variables)


def test_model_uses_smooth_trace_config_and_records_checkpoint() -> None:
    density, spin, overlap = _descriptor_inputs()
    config = PDMDescriptorConfig(
        mode="smooth_trace", charge_orders=(1, 2), spin_orders=(1, 2)
    )
    model = DeepXTBDPA4Model(
        geometry_dim=2,
        electronic_dim=4,
        hidden_dim=8,
        descriptor_config=config,
    ).double()
    result = model.correction_from_density(
        torch.randn(1, 2, 2, dtype=torch.float64),
        torch.tensor([[1, 6]]),
        ChargeSpinCondition(),
        density,
        [overlap],
        spin,
        create_graph=True,
    )

    assert result.descriptor.config == config
    assert result.descriptor.fused.shape[-1] == 4
    assert torch.isfinite(result.potential_charge).all()
    assert torch.isfinite(result.potential_spin).all()
    saved_config = result.descriptor.metadata
    assert saved_config["descriptor_id"] == "pdm-smooth-trace-v1"
    assert model.checkpoint()["init_args"]["descriptor_config"] == config.to_dict()


def test_smooth_trace_bridge_boundaries_fail_closed() -> None:
    config = PDMDescriptorConfig(mode="smooth_trace", charge_orders=(1, 2))
    model = DeepXTBDPA4Model(
        geometry_dim=radial_feature_dim(16),
        electronic_dim=4,
        hidden_dim=4,
        descriptor_config=config,
    )
    with pytest.raises(ValueError, match="cuda-device"):
        NativeSCCBridge(model, native_backend="cuda-device")
    with pytest.raises(ValueError, match="projection_mode"):
        NativeSCCBridge(model, projection_mode="auto")
    model.descriptor_config = PDMDescriptorConfig(
        mode="smooth_trace", projection_id="native-shell-active-ao-v2"
    )
    with pytest.raises(ValueError, match="cuda-device"):
        NativeSCCBridge(
            model, projection_mode="native-shell", native_backend="cuda-device"
        )
    with pytest.raises(ValueError, match="requires CPU native SCC"):
        NativeSCCBridge(
            model, projection_mode="native-shell", native_backend="cuda-host-staged"
        )


def test_descriptor_id_is_canonical_for_each_builtin_mode() -> None:
    with pytest.raises(ValueError, match="descriptor_id for mode"):
        PDMDescriptorConfig(
            mode="smooth_trace", descriptor_id="pdm-spectrum-v1"
        )
    with pytest.raises(ValueError, match="descriptor_id for mode"):
        PDMDescriptorConfig(
            mode="spectrum", descriptor_id="pdm-smooth-trace-v1"
        )


def test_smooth_trace_handles_zero_spin_degenerate_and_rank_deficient_inputs() -> None:
    dtype = torch.float64
    density = torch.diag(torch.tensor([0.4, 0.4, 0.2], dtype=dtype))[None]
    zero_spin = torch.zeros_like(density)
    overlap = torch.eye(3, dtype=dtype)[:, None, :]
    config = PDMDescriptorConfig(
        mode="smooth_trace", charge_orders=(1, 2, 3), spin_orders=(1, 2)
    )

    repeated = make_charge_spin_descriptor(
        density, [overlap], zero_spin, config=config
    )
    near_density = density.clone()
    near_density[0, 1, 1] += 1.0e-12
    near_repeated = make_charge_spin_descriptor(
        near_density, [overlap], zero_spin, config=config
    )
    assert torch.isfinite(repeated.fused).all()
    assert torch.isfinite(near_repeated.fused).all()
    assert torch.allclose(repeated.spin, torch.zeros_like(repeated.spin))
    assert torch.allclose(
        repeated.charge, near_repeated.charge, atol=1.0e-11, rtol=1.0e-11
    )

    rank_deficient_overlap = torch.zeros((3, 1, 3), dtype=dtype)
    rank_deficient_overlap[0, 0, 0] = 1.0
    rank_deficient_overlap[0, 0, 1] = 1.0
    rank_density = density.clone().requires_grad_(True)
    rank_deficient = make_charge_spin_descriptor(
        rank_density,
        [rank_deficient_overlap],
        zero_spin,
        config=config,
    )
    rank_deficient.fused.sum().backward()
    assert torch.isfinite(rank_deficient.fused).all()
    assert rank_density.grad is not None
    assert torch.isfinite(rank_density.grad).all()


def test_model_potential_matches_symmetric_density_directional_derivative() -> None:
    torch.manual_seed(31)
    config = PDMDescriptorConfig(
        mode="smooth_trace", charge_orders=(1, 2), spin_orders=(1, 2)
    )
    model = DeepXTBDPA4Model(
        geometry_dim=2,
        electronic_dim=4,
        hidden_dim=8,
        descriptor_config=config,
    ).double()
    geometry = torch.randn(1, 2, 2, dtype=torch.float64)
    atom_types = torch.tensor([[1, 6]])
    density, spin, overlap = _descriptor_inputs()
    charge_direction = torch.randn_like(density)
    charge_direction = 0.5 * (
        charge_direction + charge_direction.transpose(-1, -2)
    )
    spin_direction = torch.randn_like(spin)
    spin_direction = 0.5 * (spin_direction + spin_direction.transpose(-1, -2))

    result = model.correction_from_density(
        geometry,
        atom_types,
        ChargeSpinCondition(),
        density,
        [overlap],
        spin,
        create_graph=True,
    )
    directional = (
        result.potential_charge * charge_direction
    ).sum() + (result.potential_spin * spin_direction).sum()
    for step in (1.0e-4, 3.0e-5, 1.0e-5):
        plus = model.correction_from_density(
            geometry,
            atom_types,
            ChargeSpinCondition(),
            density + step * charge_direction,
            [overlap],
            spin + step * spin_direction,
        )
        minus = model.correction_from_density(
            geometry,
            atom_types,
            ChargeSpinCondition(),
            density - step * charge_direction,
            [overlap],
            spin - step * spin_direction,
        )
        finite_difference = (plus.energy - minus.energy).squeeze() / (2.0 * step)
        torch.testing.assert_close(
            finite_difference,
            directional,
            atol=3.0e-7,
            rtol=3.0e-5,
        )

    zero_spin_result = model.correction_from_density(
        geometry,
        atom_types,
        ChargeSpinCondition(),
        density,
        [overlap],
        torch.zeros_like(spin),
        create_graph=True,
    )
    potential_loss = zero_spin_result.potential_charge.square().sum()
    parameter_gradients = torch.autograd.grad(
        potential_loss, tuple(model.parameters()), allow_unused=True
    )
    assert any(
        gradient is not None and gradient.abs().sum() > 0
        for gradient in parameter_gradients
    )
    assert all(
        gradient is None or torch.isfinite(gradient).all()
        for gradient in parameter_gradients
    )

    parameter, gradient = next(
        (parameter, gradient)
        for parameter, gradient in zip(
            model.parameters(), parameter_gradients, strict=True
        )
        if gradient is not None and gradient.norm() > 0
    )
    direction = gradient.detach() / gradient.detach().norm()
    expected = (gradient * direction).sum()
    original = parameter.detach().clone()
    try:
        for step in (1.0e-4, 3.0e-5, 1.0e-5):
            values = []
            for sign in (1.0, -1.0):
                with torch.no_grad():
                    parameter.copy_(original + sign * step * direction)
                shifted = model.correction_from_density(
                    geometry,
                    atom_types,
                    ChargeSpinCondition(),
                    density,
                    [overlap],
                    torch.zeros_like(spin),
                )
                values.append(shifted.potential_charge.square().sum())
            finite_difference = (values[0] - values[1]) / (2.0 * step)
            torch.testing.assert_close(
                finite_difference, expected, atol=1.0e-9, rtol=1.0e-4
            )
    finally:
        with torch.no_grad():
            parameter.copy_(original)


def test_precomputed_features_carry_descriptor_identity(tmp_path) -> None:
    config = PDMDescriptorConfig(
        mode="smooth_trace", charge_orders=(1, 2), spin_orders=(1, 2)
    )
    model = DeepXTBDPA4Model(
        geometry_dim=2,
        electronic_dim=4,
        hidden_dim=4,
        descriptor_config=config,
    ).double()
    geometry = torch.zeros((1, 1, 2), dtype=torch.float64)
    electronic = torch.zeros((1, 1, 4), dtype=torch.float64)
    atom_types = torch.tensor([[1]])
    condition = ChargeSpinCondition()

    with pytest.raises(ValueError, match="descriptor_id metadata"):
        model.forward_from_features(
            geometry, electronic, atom_types, condition
        )
    with pytest.raises(ValueError, match="does not match"):
        model.forward_from_features(
            geometry,
            electronic,
            atom_types,
            condition,
            descriptor_id="pdm-spectrum-v1",
        )
    tagged_energy = model.forward_from_features(
        geometry,
        electronic,
        atom_types,
        condition,
        descriptor_id="pdm-smooth-trace-v1",
    )
    assert torch.isfinite(tagged_energy).all()

    frame = TrainingFrame(
        atomic_numbers=np.array([1, 1]),
        geometry_features=np.zeros((2, 2)),
        electronic_features=np.zeros((2, 4)),
        condition=condition,
        energy=0.0,
        descriptor_id="pdm-smooth-trace-v1",
    )
    batch = collate_training_frames([frame])
    assert batch.descriptor_id == "pdm-smooth-trace-v1"
    path = tmp_path / "smooth-frame.npz"
    save_training_frame(frame, path)
    assert load_training_frame(path).descriptor_id == "pdm-smooth-trace-v1"


@pytest.mark.parametrize(
    "fixture_kind", ["repeated", "near_repeated", "rank_deficient"]
)
def test_smooth_zero_spin_second_derivatives_at_degeneracy(fixture_kind: str) -> None:
    """Zero-spin first/mixed derivatives remain accurate at spectral crossings."""

    density = torch.diag(torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64))[None]
    if fixture_kind == "near_repeated":
        density[0, 1, 1] += 1.0e-12
    overlap = torch.eye(3, dtype=torch.float64)[:, None, :]
    if fixture_kind == "rank_deficient":
        overlap = torch.zeros((3, 1, 3), dtype=torch.float64)
        overlap[0, 0, :2] = 1.0
    density.requires_grad_(True)
    spin = torch.zeros_like(density, requires_grad=True)
    config = PDMDescriptorConfig(
        mode="smooth_trace", scale=2.0, charge_orders=(1, 2), spin_orders=(1, 2)
    )

    def features(charge, spin_density):
        return make_charge_spin_descriptor(
            charge, [overlap], spin_density, config=config
        ).fused

    assert torch.autograd.gradcheck(
        features, (density, spin), eps=1.0e-6, atol=1.0e-6, rtol=1.0e-5
    )
    assert torch.autograd.gradgradcheck(
        features, (density, spin), eps=1.0e-5, atol=1.0e-5, rtol=1.0e-4
    )
