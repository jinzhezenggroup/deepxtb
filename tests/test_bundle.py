"""Regression tests for the safe radial CPU inference bundle."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from deepxtb import (
    ChargeSpinCondition,
    DeepXTBDPA4Model,
    RadialInferenceConfig,
    load_radial_inference_bundle,
    radial_feature_dim,
    save_radial_inference_bundle,
)


def _config() -> RadialInferenceConfig:
    return RadialInferenceConfig(
        n_radial=2,
        cutoff=5.0,
        descriptor_id="pdm-spectrum-v1",
        projection_id="native-shell-v1",
        coordinate_unit="bohr",
        energy_unit="hartree",
        supported_atomic_numbers=(1, 8),
        supported_states=((-1, 2), (0, 1), (0, 2)),
        scc_settings={
            "method": "GFN2-xTB",
            "electronic_temperature": 0.0,
            "max_scc_iterations": 250,
            "charge_tolerance": 1.0e-6,
            "energy_tolerance": 1.0e-8,
        },
        library_identity={"name": "test-cpu-fixture", "version": "1"},
    )


def _save(tmp_path):
    torch.manual_seed(17)
    model = DeepXTBDPA4Model(
        radial_feature_dim(2),
        2,
        hidden_dim=6,
        max_atomic_number=8,
        output_scale=0.25,
    ).double()
    with torch.no_grad():
        model.element_constants[1] = 0.125
        model.element_constants[8] = -0.375
    path = tmp_path / "radial-bundle"
    save_radial_inference_bundle(model, path, config=_config())
    return model, path


def test_radial_bundle_round_trip_preserves_energy_and_potential(tmp_path) -> None:
    model, path = _save(tmp_path)
    bundle = load_radial_inference_bundle(path)

    numbers = torch.tensor([[8, 1]], dtype=torch.long)
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
    )
    condition = ChargeSpinCondition(charge=0, multiplicity=1)
    electronic = torch.tensor([[[0.2, -0.1], [0.3, 0.4]]], dtype=torch.float64)
    expected = model.forward_from_features(
        bundle.geometry_features(numbers, positions),
        electronic,
        numbers,
        condition,
    )
    actual = bundle.predict_from_features(numbers, positions, electronic, condition)
    torch.testing.assert_close(actual, expected)

    density = torch.tensor([[[0.8, 0.1], [0.1, 0.5]]], dtype=torch.float64)
    overlap = torch.eye(2, dtype=torch.float64).reshape(2, 2, 1)
    expected_result = model.correction_from_density(
        bundle.geometry_features(numbers, positions),
        numbers,
        condition,
        density,
        [overlap],
    )
    actual_result = bundle.correction_from_density(
        numbers,
        positions,
        condition,
        density,
        [overlap],
    )
    torch.testing.assert_close(actual_result.energy, expected_result.energy)
    torch.testing.assert_close(
        actual_result.potential_alpha, expected_result.potential_alpha
    )
    torch.testing.assert_close(
        actual_result.potential_beta, expected_result.potential_beta
    )
    assert bundle.config.scc_settings["method"] == "GFN2-xTB"
    assert bundle.model.output_scale == pytest.approx(0.25)
    assert bundle.model.element_constants is not None
    assert bundle.model.element_constants[1].item() == pytest.approx(0.125)


def test_radial_bundle_rejects_unknown_representation_and_cuda(tmp_path) -> None:
    _, path = _save(tmp_path)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["config"]["descriptor_id"] = "smooth-trace-v2"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported descriptor_id"):
        load_radial_inference_bundle(path)

    _, path = _save(tmp_path / "cuda")
    with pytest.raises(ValueError, match="device='cpu'"):
        load_radial_inference_bundle(path, device="cuda")


def test_radial_bundle_rejects_object_arrays_and_bad_shapes(tmp_path) -> None:
    _, path = _save(tmp_path)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    first = metadata["model"]["tensors"][0]
    object_payload = {
        name: np.array([{"not": "numeric"}], dtype=object)
        for name in [first["array"]]
    }
    np.savez_compressed(path / "weights.npz", **object_payload)
    with pytest.raises(ValueError, match="numeric bundle weights"):
        load_radial_inference_bundle(path)

    _, path = _save(tmp_path / "shape")
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model"]["tensors"][0]["shape"] = [0]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected shape"):
        load_radial_inference_bundle(path)


def test_radial_bundle_reload_works_in_a_fresh_process(tmp_path) -> None:
    _, path = _save(tmp_path)
    script = """
import sys
import torch
from deepxtb import ChargeSpinCondition, load_radial_inference_bundle

bundle = load_radial_inference_bundle(sys.argv[1])
numbers = torch.tensor([[8, 1]], dtype=torch.long)
positions = torch.tensor(
    [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
)
electronic = torch.tensor([[[0.2, -0.1], [0.3, 0.4]]], dtype=torch.float64)
value = bundle.predict_from_features(
    numbers,
    positions,
    electronic,
    ChargeSpinCondition(charge=0, multiplicity=1),
)
assert torch.isfinite(value).all()
print(float(value.sum()))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip()
