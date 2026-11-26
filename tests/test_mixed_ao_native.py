"""Native CPU evidence for the mixed-AO smooth projection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    DifferentiableSCCResult,
    NativeSCCBridge,
    PDMDescriptorConfig,
    StructureInput,
    XTBloomBackend,
)


@pytest.mark.native_cpu
@pytest.mark.parametrize(
    ("numbers", "positions", "ao_counts"),
    [
        ([8, 1, 1], [[0, 0, 0], [1.81, 0, 0], [-0.45, 1.75, 0]], [4, 1, 1]),
        (
            [7, 1, 1, 1],
            [[0, 0, 0], [1.75, 0, 0.61], [-0.86, 1.56, 0.58], [-0.81, -1.5, 0.65]],
            [4, 1, 1, 1],
        ),
    ],
    ids=["water", "ammonia"],
)
@pytest.mark.parametrize(
    ("charge_tolerance", "energy_tolerance"), [(1e-8, 1e-10), (1e-10, 1e-12)]
)
def test_mixed_ao_native_re_solved_derivatives(
    native_cpu_library: Path,
    numbers: list[int],
    positions: list[list[float]],
    ao_counts: list[int],
    charge_tolerance: float,
    energy_tolerance: float,
) -> None:
    """Compare stationary energy and force derivatives to complete SCC solves."""
    torch.manual_seed(66)
    config = PDMDescriptorConfig(
        mode="smooth_trace",
        projection_id="native-shell-active-ao-v2",
        scale=4.0,
        charge_orders=(1, 2),
        spin_orders=(1, 2),
    )
    model = DeepXTBDPA4Model(
        19, 4, hidden_dim=8, output_scale=0.1, descriptor_config=config
    ).double()
    weight = model.electronic_encoder.layers[0].weight
    weight_reference = weight.detach().clone()
    weight_direction = torch.zeros_like(weight)
    weight_direction[:, 0] = 1.0 / np.sqrt(weight.shape[0])
    coordinates = np.array(positions, dtype=np.float64)
    coordinate_direction = np.zeros_like(coordinates)
    coordinate_direction[1] = [0.6, 0.8, 0.0]
    direction_tensor = torch.from_numpy(coordinate_direction)
    bridge = NativeSCCBridge(
        model,
        library_path=native_cpu_library,
        projection_mode="native-shell",
        force_mode="native",
        max_scc_iterations=500,
        charge_tolerance=charge_tolerance,
        energy_tolerance=energy_tolerance,
        electronic_temperature=0.0,
    )
    backend = XTBloomBackend(sc_bridge=bridge)

    def solve(
        coordinates: np.ndarray, *, forces: bool = False
    ) -> DifferentiableSCCResult:
        structure = StructureInput(np.array(numbers), coordinates, 0.0, 1)
        return bridge.self_consistent_torch(
            structure, correction_model=model, backend=backend, request_forces=forces
        )

    def parameter_derivative(energy: torch.Tensor) -> float:
        (gradient,) = torch.autograd.grad(energy, weight)
        return float((gradient * weight_direction).sum())

    def directional_force(result: DifferentiableSCCResult) -> float:
        assert result.forces is not None
        return float((result.forces.detach() * direction_tensor).sum())

    try:
        central = solve(coordinates, forces=True)
        metadata = central.metadata
        descriptor = metadata["callback_metadata"]["descriptor"]
        assert descriptor["active_ao_counts"] == ao_counts
        assert descriptor["descriptor_id"] == "pdm-smooth-trace-v2"
        assert descriptor["projection_id"] == config.projection_id
        assert descriptor["output_width"] == 4
        assert metadata["scc_converged"]
        assert abs(metadata["correction_energy"]) > 1e-8
        exact_force = directional_force(central)
        exact_parameter = parameter_derivative(central.energy)
        assert abs(exact_parameter) > 1e-9

        force_errors, parameter_errors, mixed_errors = [], [], []
        steps = (3e-3, 1e-3, 3e-4)
        for step in steps:
            # Each displacement and parameter perturbation re-solves SCC.
            # Compare the two mixed derivative orders using full native forces
            # and the stationary energy gradient. The force surrogate graph
            # is deliberately not used as an oracle for force-loss gradients.
            plus_r = solve(coordinates + step * coordinate_direction)
            minus_r = solve(coordinates - step * coordinate_direction)
            force_fd = -float((plus_r.energy - minus_r.energy).detach()) / (2 * step)
            mixed_from_energy = -(
                parameter_derivative(plus_r.energy)
                - parameter_derivative(minus_r.energy)
            ) / (2 * step)
            try:
                with torch.no_grad():
                    weight.copy_(weight_reference + step * weight_direction)
                plus_theta = solve(coordinates, forces=True)
                with torch.no_grad():
                    weight.copy_(weight_reference - step * weight_direction)
                minus_theta = solve(coordinates, forces=True)
            finally:
                with torch.no_grad():
                    weight.copy_(weight_reference)
            parameter_fd = float(
                (plus_theta.energy - minus_theta.energy).detach()
            ) / (2 * step)
            mixed_from_force = (
                directional_force(plus_theta) - directional_force(minus_theta)
            ) / (2 * step)
            force_errors.append(abs(exact_force - force_fd))
            parameter_errors.append(abs(exact_parameter - parameter_fd))
            mixed_errors.append(abs(mixed_from_energy - mixed_from_force))
        print(
            f"GFN2-xTB CPU FP64 q=0 multiplicity=1 T=0; Z={numbers}; "
            f"SCC tolerances=({charge_tolerance}, {energy_tolerance}); "
            f"iterations={metadata['scc_iterations']}; AO counts={ao_counts}; "
            f"E={float(central.energy.detach()):.12f} Ha; steps={steps}; "
            f"coordinate errors={force_errors} Ha/bohr; "
            f"parameter errors={parameter_errors} Ha; "
            f"mixed errors={mixed_errors} Ha/bohr"
        )
        assert max(force_errors) < 5e-6
        assert max(parameter_errors) < 5e-7
        assert max(mixed_errors) < 5e-6
        assert force_errors[-1] <= max(force_errors[0], 5e-8)
        assert parameter_errors[-1] <= max(parameter_errors[0], 5e-8)
        assert mixed_errors[-1] <= max(mixed_errors[0], 5e-7)
    finally:
        bridge.close()
