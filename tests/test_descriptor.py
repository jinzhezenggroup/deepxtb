from __future__ import annotations

import pytest
import torch

from deepxtb import (
    ChargeSpinCondition,
    DeepXTBDPA4Model,
    NativeSCCBridge,
    PDMDescriptorConfig,
    make_charge_spin_descriptor,
    radial_feature_dim,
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
