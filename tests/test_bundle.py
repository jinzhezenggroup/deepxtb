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
    PDMDescriptorConfig,
    RadialInferenceConfig,
    load_radial_inference_bundle,
    radial_feature_dim,
    radial_geometry_features,
    save_radial_inference_bundle,
)


def _config(
    *,
    supported_states: tuple[tuple[int, int], ...] = ((-1, 2), (0, 1), (0, 2)),
    shell_sizes: tuple[int, ...] = (1,),
) -> RadialInferenceConfig:
    return RadialInferenceConfig(
        n_radial=2,
        cutoff=5.0,
        descriptor_id="pdm-spectrum-v1",
        projection_id="native-shell-v1",
        projection_parameters={"shell_sizes": list(shell_sizes)},
        coordinate_unit="bohr",
        energy_unit="hartree",
        supported_atomic_numbers=(1, 8),
        supported_states=supported_states,
        scc_settings={
            "method": "GFN2-xTB",
            "electronic_temperature": 0.0,
            "max_scc_iterations": 250,
            "charge_tolerance": 1.0e-6,
            "energy_tolerance": 1.0e-8,
        },
        library_identity={"name": "test-cpu-fixture", "version": "1"},
    )


def _save(tmp_path, config: RadialInferenceConfig | None = None):
    torch.manual_seed(17)
    config = _config() if config is None else config
    model = DeepXTBDPA4Model(
        radial_feature_dim(2),
        config.electronic_dim,
        hidden_dim=6,
        max_atomic_number=8,
        output_scale=0.25,
    ).double()
    with torch.no_grad():
        model.element_constants[1] = 0.125
        model.element_constants[8] = -0.375
    path = tmp_path / "radial-bundle"
    save_radial_inference_bundle(model, path, config=config)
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
    model, path = _save(tmp_path)
    numbers = torch.tensor([[8, 1]], dtype=torch.long)
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
    )
    electronic = torch.tensor([[[0.2, -0.1], [0.3, 0.4]]], dtype=torch.float64)
    condition = ChargeSpinCondition(charge=0, multiplicity=1)
    density = torch.tensor([[[0.8, 0.1], [0.1, 0.5]]], dtype=torch.float64)
    overlap = torch.eye(2, dtype=torch.float64).reshape(2, 2, 1)
    expected_value = model.forward_from_features(
        model_geometry := radial_geometry_features_for_test(numbers, positions),
        electronic,
        numbers,
        condition,
    )
    expected_result = model.correction_from_density(
        model_geometry,
        numbers,
        condition,
        density,
        [overlap],
    )
    script = """
import json
import sys
import torch
from deepxtb import ChargeSpinCondition, load_radial_inference_bundle

bundle = load_radial_inference_bundle(sys.argv[1])
numbers = torch.tensor([[8, 1]], dtype=torch.long)
positions = torch.tensor(
    [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
)
electronic = torch.tensor([[[0.2, -0.1], [0.3, 0.4]]], dtype=torch.float64)
condition = ChargeSpinCondition(charge=0, multiplicity=1)
value = bundle.predict_from_features(numbers, positions, electronic, condition)
expected_value = torch.tensor(json.loads(sys.argv[2]), dtype=torch.float64)
torch.testing.assert_close(value, expected_value)
density = torch.tensor([[[0.8, 0.1], [0.1, 0.5]]], dtype=torch.float64)
overlap = torch.eye(2, dtype=torch.float64).reshape(2, 2, 1)
result = bundle.correction_from_density(
    numbers, positions, condition, density, [overlap]
)
torch.testing.assert_close(
    result.potential_alpha,
    torch.tensor(json.loads(sys.argv[3]), dtype=torch.float64),
)
torch.testing.assert_close(
    result.potential_beta,
    torch.tensor(json.loads(sys.argv[4]), dtype=torch.float64),
)
print("round-trip-ok")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(path),
            json.dumps(expected_value.detach().cpu().tolist()),
            json.dumps(expected_result.potential_alpha.detach().cpu().tolist()),
            json.dumps(expected_result.potential_beta.detach().cpu().tolist()),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "round-trip-ok"


def radial_geometry_features_for_test(numbers, positions):
    """Build the same radial features used by the saved bundle."""

    return radial_geometry_features(numbers, positions, cutoff=5.0, n_radial=2)


def test_radial_bundle_enforces_states_and_representation(tmp_path) -> None:
    config = _config(supported_states=((0, 1),))
    _, path = _save(tmp_path / "states", config)
    bundle = load_radial_inference_bundle(path)
    numbers = torch.tensor([[8, 1]], dtype=torch.long)
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
    )
    electronic = torch.zeros((1, 2, 2), dtype=torch.float64)
    density = torch.eye(2, dtype=torch.float64).reshape(1, 2, 2)
    overlap = torch.eye(2, dtype=torch.float64).reshape(2, 2, 1)
    with pytest.raises(ValueError, match="outside the bundle domain"):
        bundle.predict_from_features(
            numbers,
            positions,
            electronic,
            ChargeSpinCondition(charge=0, multiplicity=2),
        )
    with pytest.raises(ValueError, match="outside the bundle domain"):
        bundle.correction_from_density(
            numbers,
            positions,
            torch.tensor([0.0, 1.0, 2.0]),
            density,
            [overlap],
        )

    _, projection_path = _save(tmp_path / "projection")
    projection_bundle = load_radial_inference_bundle(projection_path)
    bad_overlap = torch.ones((2, 2, 2), dtype=torch.float64)
    with pytest.raises(ValueError, match="declared native-shell projection"):
        projection_bundle.correction_from_density(
            numbers,
            positions,
            ChargeSpinCondition(charge=0, multiplicity=1),
            density,
            [bad_overlap],
        )
    metadata_path = projection_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["config"]["projection_id"] = "deeptab-108-v1"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported projection_id"):
        load_radial_inference_bundle(projection_path)


def test_radial_bundle_rejects_nonfinite_runtime_inputs(tmp_path) -> None:
    _, path = _save(tmp_path)
    bundle = load_radial_inference_bundle(path)
    numbers = torch.tensor([[8, 1]], dtype=torch.long)
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]], dtype=torch.float64
    )
    condition = ChargeSpinCondition(charge=0, multiplicity=1)
    electronic = torch.zeros((1, 2, 2), dtype=torch.float64)
    electronic[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="electronic_features"):
        bundle.predict_from_features(numbers, positions, electronic, condition)
    density = torch.eye(2, dtype=torch.float64).reshape(1, 2, 2)
    density[0, 0, 0] = float("nan")
    overlap = torch.eye(2, dtype=torch.float64).reshape(2, 2, 1)
    with pytest.raises(ValueError, match="density_charge"):
        bundle.correction_from_density(
            numbers, positions, condition, density, [overlap]
        )
    overlap[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="overlap_shells"):
        bundle.correction_from_density(
            numbers,
            positions,
            condition,
            torch.eye(2, dtype=torch.float64).reshape(1, 2, 2),
            [overlap],
        )


@pytest.mark.parametrize("bad_version", [True, 1.0])
def test_radial_bundle_rejects_non_integer_schema_version(
    tmp_path, bad_version
) -> None:
    _, path = _save(tmp_path / str(bad_version))
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["version"] = bad_version
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported radial inference bundle format"):
        load_radial_inference_bundle(path)


@pytest.mark.parametrize("mutation", [
    "missing_config",
    "unknown_config",
    "path_only_identity",
    "duplicate_tensor_name",
    "duplicate_tensor_array",
    "unknown_tensor_array",
    "tensor_dtype",
])
def test_radial_bundle_rejects_malformed_metadata_fields(tmp_path, mutation) -> None:
    _, path = _save(tmp_path / mutation)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if mutation == "missing_config":
        metadata["config"].pop("scc_settings")
    elif mutation == "unknown_config":
        metadata["config"]["unexpected"] = 1
    elif mutation == "path_only_identity":
        metadata["config"]["library_identity"] = {"path": "/tmp/libxtbloom.so"}
    elif mutation == "duplicate_tensor_name":
        metadata["model"]["tensors"][1]["name"] = metadata["model"]["tensors"][0][
            "name"
        ]
    elif mutation == "duplicate_tensor_array":
        metadata["model"]["tensors"][1]["array"] = metadata["model"]["tensors"][0][
            "array"
        ]
    elif mutation == "unknown_tensor_array":
        metadata["model"]["tensors"][0]["array"] = "missing-array"
    elif mutation == "tensor_dtype":
        metadata["model"]["tensors"][0]["dtype"] = "|u1"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        load_radial_inference_bundle(path)


def test_radial_bundle_validates_model_init_args_before_construction(tmp_path) -> None:
    for name, value in (("geometry", 5.9), ("hidden", 10_000_000)):
        _, path = _save(tmp_path / name)
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        key = "geometry_dim" if name == "geometry" else "hidden_dim"
        metadata["model"]["init_args"][key] = value
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(ValueError, match="model init_args"):
            load_radial_inference_bundle(path)


def test_radial_bundle_save_rejects_projection_width_mismatch(tmp_path) -> None:
    model = DeepXTBDPA4Model(
        radial_feature_dim(2), 4, hidden_dim=6, max_atomic_number=8
    ).double()
    with pytest.raises(ValueError, match="native-shell projection"):
        save_radial_inference_bundle(model, tmp_path / "bad", config=_config())


@pytest.mark.parametrize("representation", ["smooth", "other_projection"])
def test_radial_bundle_rejects_model_representation_mismatch(
    tmp_path, representation: str
) -> None:
    """Equal feature widths cannot make incompatible representations portable."""

    config = _config(shell_sizes=(2,))
    descriptor_config = PDMDescriptorConfig(
        mode="smooth_trace" if representation == "smooth" else "spectrum",
        projection_id=(
            "other-projection-v1"
            if representation == "other_projection"
            else "native-shell-v1"
        ),
        charge_orders=(1, 2),
        spin_orders=(1, 2),
    )
    model = DeepXTBDPA4Model(
        radial_feature_dim(config.n_radial),
        config.electronic_dim,
        hidden_dim=4,
        descriptor_config=descriptor_config,
    ).double()
    target = tmp_path / "mismatched-bundle"
    with pytest.raises(ValueError, match="descriptor|projection"):
        save_radial_inference_bundle(model, target, config=config)
    assert not target.exists()
