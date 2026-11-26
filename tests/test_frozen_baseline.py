"""No-feedback contracts, distinct from corrected-SCC and accuracy evidence."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    FrozenBaselineSnapshot,
    NativeSCCBridge,
    PDMDescriptorConfig,
    RadialInferenceBundle,
    RadialInferenceConfig,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
    radial_feature_dim,
)
from deepxtb.frozen_baseline import BASELINE_SOURCE


def _model():
    torch.manual_seed(96)
    return DeepXTBDPA4Model(
        geometry_dim=radial_feature_dim(2), electronic_dim=8, hidden_dim=8,
        output_scale=0.02,
        descriptor_config=PDMDescriptorConfig(
            mode="smooth_trace", projection_id="native-shell-active-ao-v2", scale=4,
        ),
    ).double()


def _water():
    return StructureInput(
        np.array([8, 1, 1]),
        np.array([[0., 0., 0.], [1.81, 0., 0.], [-.45, 1.75, 0.]]),
    )


def _snapshot():
    model = _model()
    structure = StructureInput(
        np.array([1, 1]), np.array([[0., 0., 0.], [1.4, 0., 0.]]),
    )
    identity = {
        "descriptor": model.descriptor_config.to_dict(),
        "projection_mode": "native-shell", "projection_width": 1,
        "geometry": {"kind": "radial", "n_radial": 2, "cutoff_bohr": 8.0},
        "model_dtype": "torch.float64", "library_sha256": "a" * 64,
        "scc_settings": {"method": "GFN2-xTB", "electronic_temperature": 0},
    }
    inputs = {
        "geometry_features": np.ones((1, 2, radial_feature_dim(2))),
        "density_charge": np.array([[[1., .2], [.2, 1.]]]),
        "density_spin": np.zeros((1, 2, 2)),
        "overlap_shells": (np.eye(2).reshape(2, 2, 1),),
        "active_ao_counts": (1, 1),
    }
    metadata = {
        "source": BASELINE_SOURCE, "baseline_observer": True,
        "learned_potential_injected": False, "scc_validation": "strict",
        "scc_valid": True, "scc_converged": True, "scc_status": 0,
        "scc_iterations": 9, "native_electronic_temperature": 0.0,
        "energy_kind": "internal_energy", "energy_unit": "hartree",
    }
    snapshot = FrozenBaselineSnapshot.from_native_inputs(
        energy=-1., structure=structure, inputs=inputs,
        identity=identity, metadata=metadata,
    )
    return snapshot, model, structure, inputs


def test_snapshot_owns_immutable_inputs_and_private_metadata():
    snapshot, model, structure, originals = _snapshot()
    before = snapshot.sha256
    energy = snapshot.total_energy(
        model, structure, expected_identity=snapshot.identity,
    )
    for name in ("geometry_features", "density_charge", "density_spin"):
        originals[name][...] = -999
    originals["overlap_shells"][0][...] = 99
    snapshot.identity["library_sha256"] = "b" * 64
    snapshot.metadata["scc_valid"] = False
    assert snapshot.sha256 == before
    for array in (snapshot.density_charge, snapshot.overlap_shells[0]):
        with pytest.raises(ValueError):
            array.flags.writeable = True
    assert snapshot.total_energy(
        model, structure, expected_identity=snapshot.identity,
    ).item() == energy.item()
    energy.backward()
    assert any(p.grad is not None for p in model.electronic_encoder.parameters())


@pytest.mark.parametrize(
    "field", ["library_sha256", "descriptor", "scc_settings", "geometry"],
)
def test_snapshot_rejects_identity_mismatch(field):
    snapshot, model, structure, _ = _snapshot()
    wrong = copy.deepcopy(snapshot.identity)
    wrong[field] = {"different": True}
    with pytest.raises(ValueError, match="identity differs"):
        snapshot.correction_energy(model, structure, expected_identity=wrong)


def test_snapshot_rejects_corrected_source_and_unconverged_metadata():
    snapshot, _, _, _ = _snapshot()
    for change in (
        {"source": "corrected-scc"}, {"learned_potential_injected": True},
        {"scc_converged": False}, {"scc_valid": False},
    ):
        with pytest.raises((ValueError, SCCValidationError)):
            replace(
                snapshot, _metadata_json=json.dumps({**snapshot.metadata, **change}),
            )


def test_snapshot_rejects_structure_and_model_representation():
    snapshot, model, structure, _ = _snapshot()
    displaced = StructureInput(structure.atomic_numbers, structure.positions + 1e-4)
    with pytest.raises(ValueError, match="structure/state differs"):
        snapshot.correction_energy(
            model, displaced, expected_identity=snapshot.identity,
        )
    model.descriptor_config = PDMDescriptorConfig(mode="smooth_trace", scale=4)
    with pytest.raises(ValueError, match="representation differs"):
        snapshot.correction_energy(
            model, structure, expected_identity=snapshot.identity,
        )


def test_frozen_correction_counts_calibration_once_and_fixed_density_gradient():
    snapshot, model, structure, _ = _snapshot()
    with torch.no_grad():
        model.element_constants.fill_(0.)
    raw_correction = snapshot.correction_energy(
        model, structure, expected_identity=snapshot.identity,
    ).item()
    with torch.no_grad():
        model.element_constants[1] = 0.7
    value = snapshot.total_energy(model, structure, expected_identity=snapshot.identity)
    assert value.item() == pytest.approx(snapshot.energy + raw_correction + 1.4)
    p = model.electronic_encoder.layers[0].weight
    grad, = torch.autograd.grad(value, p)
    row, col = np.unravel_index(int(grad.abs().argmax()), grad.shape)
    original = p[row, col].item()
    errors = []
    for step in (1e-3, 3e-4, 1e-4):
        values = []
        for sign in (1, -1):
            with torch.no_grad():
                p[row, col] = original + sign * step
            values.append(snapshot.total_energy(
                model, structure, expected_identity=snapshot.identity,
            ).item())
        errors.append(abs((values[0] - values[1]) / (2 * step) - grad[row, col].item()))
    with torch.no_grad():
        p[row, col] = original
    assert max(errors) < 1e-9


@pytest.mark.native_cpu
def test_native_zero_observer_is_uncorrected_owned_and_feedback_distinct(
    native_cpu_library,
):
    model = _model()
    # The weak head (output_scale=0.02) produced a 5.56e-13 Ha feedback
    # difference, below the declared distinctness gate. Keep that rejected
    # observation in the validation record and use a measurable perturbation.
    model.output_scale = 1.0
    bridge = NativeSCCBridge(
        model, library_path=native_cpu_library, n_radial=2,
        projection_mode="native-shell", projection_width=4,
        max_scc_iterations=500, charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    structure = _water()
    backend = XTBloomBackend(sc_bridge=bridge)
    try:
        baseline = bridge.baseline_singlepoint(structure)
        with patch.object(
            model, "correction_from_density",
            side_effect=AssertionError("the zero observer must not evaluate the NN"),
        ):
            snapshot = bridge.capture_baseline_snapshot(structure)
        identity = bridge.frozen_input_identity
        assert snapshot.energy == pytest.approx(baseline.energy, abs=1e-10, rel=0)
        assert snapshot.active_ao_counts == (4, 1, 1)
        assert snapshot.metadata["learned_potential_injected"] is False
        assert snapshot.metadata["scc_converged"] is True
        frozen = bridge.frozen_baseline_torch(
            structure, correction_model=model, backend=backend, snapshot=snapshot,
        )
        assert frozen.metadata["baseline_scc_solves"] == 0
        assert frozen.metadata["corrected_scc_solves"] == 0
        snapshot_hash = snapshot.sha256
        corrected = bridge.self_consistent_torch(
            structure, correction_model=model, backend=backend,
        )
        assert abs(corrected.energy.item() - frozen.energy.item()) > 1e-12
        assert not np.allclose(
            corrected.state.detach().numpy().sum(axis=1), snapshot.density_charge,
            atol=1e-11, rtol=0,
        )
        again = bridge.capture_baseline_snapshot(structure)
        np.testing.assert_allclose(
            again.density_charge, snapshot.density_charge, atol=1e-10, rtol=0,
        )
        assert snapshot.sha256 == snapshot_hash
        with pytest.raises(ValueError, match="energy only"):
            bridge.frozen_baseline_torch(
                structure, correction_model=model, snapshot=snapshot,
                request_forces=True,
            )
        p = model.electronic_encoder.layers[0].weight
        grad, = torch.autograd.grad(frozen.energy, p)
        row, col = np.unravel_index(int(grad.abs().argmax()), grad.shape)
        assert abs(grad[row, col].item()) > 1e-9
        original = p[row, col].item()
        errors = []
        for step in (1e-3, 3e-4, 1e-4):
            values = []
            for sign in (1, -1):
                with torch.no_grad():
                    p[row, col] = original + sign * step
                values.append(snapshot.total_energy(
                    model, structure, expected_identity=identity,
                ).item())
            errors.append(abs(
                (values[0] - values[1]) / (2 * step) - grad[row, col].item()
            ))
        with torch.no_grad():
            p[row, col] = original
        assert max(errors) < 1e-8
        print(json.dumps({
            "baseline_energy": baseline.energy, "observer_energy": snapshot.energy,
            "frozen_energy": frozen.energy.item(),
            "corrected_energy": corrected.energy.item(),
            "snapshot_sha256": snapshot_hash, "identity": identity,
            "parameter_fd_errors": errors,
        }, sort_keys=True))
    finally:
        bridge.close()
    assert snapshot.sha256 == snapshot_hash
    np.testing.assert_allclose(
        snapshot.total_energy(model, structure, expected_identity=identity).item(),
        frozen.energy.item(), atol=1e-14, rtol=0,
    )


@pytest.mark.native_cpu
def test_native_unconverged_baseline_snapshot_fails_closed(native_cpu_library):
    bridge = NativeSCCBridge(
        _model(), library_path=native_cpu_library, n_radial=2,
        projection_mode="native-shell", projection_width=4, max_scc_iterations=1,
        charge_tolerance=1e-12, energy_tolerance=1e-14,
    )
    try:
        with pytest.raises(SCCValidationError, match="baseline snapshot"):
            bridge.capture_baseline_snapshot(_water())
        assert bridge._capture_baseline_inputs is False
        assert bridge._last_baseline_inputs is None
    finally:
        bridge.close()


@pytest.mark.native_cpu
def test_native_snapshot_binds_safe_bundle_cutoff_and_rejects_custom_geometry(
    native_cpu_library,
):
    example = Path(__file__).resolve().parents[1] / "examples/spice_energy_cpu.json"
    payload = json.loads(example.read_text())["inference"]
    payload.update({
        "n_radial": 2, "cutoff": 5.5,
        "library_identity": {
            "name": "xtbloom", "version": "c-abi-1",
            "library_sha256": hashlib.sha256(
                native_cpu_library.read_bytes(),
            ).hexdigest(),
        },
    })
    bundle = RadialInferenceBundle(_model(), RadialInferenceConfig.from_dict(payload))
    bridge = bundle.make_bridge(library_path=native_cpu_library)
    try:
        snapshot = bridge.capture_baseline_snapshot(_water())
        assert snapshot.identity["geometry"]["cutoff_bohr"] == 5.5
        expected = bundle.geometry_features(
            torch.tensor(_water().atomic_numbers)[None],
            torch.tensor(_water().positions)[None],
        )
        np.testing.assert_array_equal(snapshot.geometry_features, expected.numpy())
        bridge.charge_tolerance = 1e-9
        with pytest.raises(ValueError, match="identity differs"):
            bridge.frozen_baseline_torch(
                _water(), correction_model=bundle.model, snapshot=snapshot,
            )
        bridge.geometry_builder = lambda numbers, positions: expected
        with pytest.raises(ValueError, match="built-in radial"):
            bridge.capture_baseline_snapshot(_water())
    finally:
        bridge.close()
