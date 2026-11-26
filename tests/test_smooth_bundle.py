"""Safe smooth descriptor persistence and native SCC reconstruction."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from deepxtb import (
    ChargeSpinCondition,
    DeepXTBDPA4Model,
    NativeSCCBridge,
    RadialInferenceConfig,
    StructureInput,
    XTBloomBackend,
    load_radial_inference_bundle,
    radial_geometry_features,
    save_radial_inference_bundle,
)
from deepxtb.bundle import RadialInferenceBundle
from deepxtb.native_config import inspect_native_library


def _config(*, projection_id="native-shell-active-ao-v2", library_hash=None):
    return RadialInferenceConfig(
        n_radial=2, cutoff=4.3,
        descriptor_id=(
            "pdm-smooth-trace-v2" if projection_id.endswith("v2")
            else "pdm-smooth-trace-v1"
        ),
        projection_id=projection_id,
        projection_parameters={"shell_sizes": [4]},
        descriptor_parameters={
            "scale": 4.0, "charge_orders": [1, 3], "spin_orders": [1, 2]
        },
        coordinate_unit="bohr", energy_unit="hartree",
        supported_atomic_numbers=(1, 8), supported_states=((0, 1),),
        scc_settings={
            "method": "GFN2-xTB", "electronic_temperature": 0.0,
            "electronic_temperature_unit": "kelvin", "energy_kind": "internal_energy",
            "cpu_threads": 1, "max_scc_iterations": 500,
            "charge_tolerance": 1e-10, "energy_tolerance": 1e-12,
        },
        library_identity={
            "name": "xtbloom", "version": "fixture-or-pinned-cpu",
            **({"library_sha256": library_hash} if library_hash is not None else {}),
        },
    )


def _model(config):
    torch.manual_seed(71)
    model = DeepXTBDPA4Model(
        5, config.electronic_dim, hidden_dim=6, max_atomic_number=8,
        output_scale=0.1, descriptor_config=config.descriptor_config,
    ).double()
    with torch.no_grad():
        model.element_constants[1] = 0.01
        model.element_constants[8] = -0.02
    return model


def _capture_callback_potentials(model):
    """Snapshot the last actual callback output; do not differentiate a surrogate.

    The energy-only SCC's last model evaluation is its final energy callback.
    These are the explicit NN alpha/beta AO potentials, not complete SCC state
    derivatives. Copies remain valid after the native context is closed.
    """

    captured = {}
    original = model.correction_from_density

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured["alpha"] = result.potential_alpha.detach().clone()
        captured["beta"] = result.potential_beta.detach().clone()
        return result

    model.correction_from_density = capture
    return captured, original


@pytest.mark.parametrize(
    "projection_id", ["native-shell-v1", "native-shell-active-ao-v2"]
)
def test_smooth_round_trip_density_potentials(tmp_path, projection_id):
    config = _config(projection_id=projection_id)
    model = _model(config)
    save_radial_inference_bundle(model, tmp_path, config=config)
    bundle = load_radial_inference_bundle(tmp_path)
    assert bundle.config.as_dict() == config.as_dict()
    assert bundle.model.descriptor_config == model.descriptor_config
    assert bundle.model.output_scale == model.output_scale
    torch.testing.assert_close(bundle.model.element_constants, model.element_constants)
    numbers = torch.tensor([[8, 1, 1]])
    positions = torch.tensor(
        [[[0., 0, 0], [1.81, 0, 0], [-.45, 1.75, 0]]], dtype=torch.float64
    )
    density = torch.eye(6, dtype=torch.float64).unsqueeze(0)
    overlap = torch.randn(6, 3, 4, dtype=torch.float64)
    counts = [4, 1, 1] if projection_id.endswith("v2") else None
    expected = model.correction_from_density(
        radial_geometry_features(numbers, positions, n_radial=2, cutoff=4.3),
        numbers, ChargeSpinCondition(), density, [overlap], active_ao_counts=counts,
    )
    actual = bundle.correction_from_density(
        numbers, positions, ChargeSpinCondition(), density, [overlap],
        active_ao_counts=counts,
    )
    assert abs(actual.energy.item()) > 1e-6
    assert actual.potential_alpha.abs().max() > 1e-8
    torch.testing.assert_close(actual.energy, expected.energy)
    torch.testing.assert_close(actual.potential_alpha, expected.potential_alpha)
    torch.testing.assert_close(actual.potential_beta, expected.potential_beta)


def test_smooth_rejects_missing_or_wrong_same_width_parameters(tmp_path):
    config = _config()
    model = _model(config)
    with pytest.raises(ValueError, match="descriptor parameters"):
        save_radial_inference_bundle(
            model, tmp_path / "wrong", config=replace(
                config,
                descriptor_parameters={**config.descriptor_parameters, "scale": 2.0},
            ),
        )
    with pytest.raises(ValueError, match="require scale"):
        replace(config, descriptor_parameters={})
    save_radial_inference_bundle(model, tmp_path, config=config)
    payload = json.loads((tmp_path / "metadata.json").read_text())
    payload["config"].pop("descriptor_parameters")
    (tmp_path / "metadata.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="missing or unknown"):
        load_radial_inference_bundle(tmp_path)


def test_native_contract_requires_identity_and_supported_domain():
    config = _config()
    bundle = RadialInferenceBundle(_model(config), config)
    with pytest.raises(ValueError, match="library_sha256"):
        bundle.make_bridge(library_path="missing.so")
    with pytest.raises(ValueError, match="outside the bundle domain"):
        bundle.validate_structure(StructureInput([6, 1, 1, 1, 1], np.zeros((5, 3))))
    with pytest.raises(ValueError, match="outside the bundle domain"):
        bundle.validate_structure(StructureInput([1], np.zeros((1, 3)), multiplicity=2))
    with pytest.raises(ValueError, match="energy_kind"):
        replace(config, scc_settings={**config.scc_settings, "energy_kind": "wrong"})


def test_legacy_spectrum_bundle_remains_explicit_and_readable(tmp_path):
    smooth = _config()
    config = replace(
        smooth, descriptor_id="pdm-spectrum-v1", projection_id="native-shell-v1",
        descriptor_parameters={},
    )
    model = _model(config)
    save_radial_inference_bundle(model, tmp_path, config=config)
    payload = json.loads((tmp_path / "metadata.json").read_text())
    payload["version"] = 1
    payload["config"].pop("descriptor_parameters")
    for key in ("cpu_threads", "electronic_temperature_unit", "energy_kind"):
        payload["config"]["scc_settings"].pop(key)
    (tmp_path / "metadata.json").write_text(json.dumps(payload))
    loaded = load_radial_inference_bundle(tmp_path)
    assert loaded.config.descriptor_id == "pdm-spectrum-v1"
    assert loaded.config.electronic_dim == 8
    assert loaded.config.scc_settings["electronic_temperature_unit"] == "hartree"
    torch.testing.assert_close(loaded.model.element_constants, model.element_constants)


@pytest.mark.native_cpu
def test_native_smooth_bundle_fresh_process(tmp_path, native_cpu_library):
    report = inspect_native_library(native_cpu_library)
    assert report.usable
    config = _config(library_hash=report.library_sha256)
    model = _model(config)
    direct_potentials, original = _capture_callback_potentials(model)
    numbers = np.array([8, 1, 1])
    positions = np.array([[0., 0, 0], [1.81, 0, 0], [-.45, 1.75, 0]])
    structure = StructureInput(numbers, positions)
    direct = NativeSCCBridge(
        model, library_path=native_cpu_library, n_radial=2,
        geometry_builder=lambda z, r: radial_geometry_features(
            z, r, n_radial=2, cutoff=4.3
        ),
        projection_mode="native-shell", projection_width=4,
        max_scc_iterations=500, charge_tolerance=1e-10, energy_tolerance=1e-12,
    )
    try:
        expected = direct.self_consistent_torch(
            structure, correction_model=model, backend=XTBloomBackend(sc_bridge=direct),
        )
    finally:
        direct.close()
        model.correction_from_density = original
    save_radial_inference_bundle(model, tmp_path, config=config)
    loaded = load_radial_inference_bundle(tmp_path)
    loaded_potentials, _ = _capture_callback_potentials(loaded.model)
    with torch.no_grad():
        actual = loaded.self_consistent(structure, library_path=native_cpu_library)
    assert abs(actual.metadata["correction_energy"]) > 1e-6
    assert actual.metadata["scc_converged"]
    torch.testing.assert_close(actual.energy, expected.energy, atol=1e-11, rtol=0)
    for channel in ("alpha", "beta"):
        assert direct_potentials[channel].abs().max() > 1e-8
        torch.testing.assert_close(
            loaded_potentials[channel], direct_potentials[channel], atol=1e-11, rtol=0,
        )
    descriptor = actual.metadata["callback_metadata"]["descriptor"]
    assert descriptor["active_ao_counts"] == [4, 1, 1]
    assert descriptor["shell_sizes"] == [4]
    assert descriptor["scale"] == 4.0
    script = """
import json, sys
from deepxtb import StructureInput, load_radial_inference_bundle
bundle = load_radial_inference_bundle(sys.argv[1])
potentials = {}
original = bundle.model.correction_from_density
def capture(*args, **kwargs):
    result = original(*args, **kwargs)
    potentials["alpha"] = result.potential_alpha.detach().tolist()
    potentials["beta"] = result.potential_beta.detach().tolist()
    return result
bundle.model.correction_from_density = capture
result = bundle.self_consistent(
    StructureInput([8,1,1], [[0,0,0],[1.81,0,0],[-.45,1.75,0]]),
    library_path=sys.argv[2],
)
print(json.dumps({"energy": result.energy.item(),
                  "iterations": result.metadata["scc_iterations"],
                  "representation": result.metadata["representation"],
                  "temperature": result.metadata["native_electronic_temperature"],
                  "energy_kind": result.metadata["energy_kind"],
                  "potentials": potentials}))
"""
    process = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(native_cpu_library)],
        check=True, text=True, capture_output=True,
    )
    fresh = json.loads(process.stdout)
    assert fresh["energy"] == pytest.approx(expected.energy.item(), abs=1e-11)
    assert fresh["iterations"] == actual.metadata["scc_iterations"]
    assert fresh["representation"] == config.descriptor_config.to_dict()
    assert fresh["energy_kind"] == "internal_energy"
    assert fresh["temperature"] == 0
    for channel in ("alpha", "beta"):
        torch.testing.assert_close(
            torch.tensor(fresh["potentials"][channel], dtype=torch.float64),
            direct_potentials[channel], atol=1e-11, rtol=0,
        )
    bad = replace(
        config,
        library_identity={**config.library_identity, "library_sha256": "0" * 64},
    )
    with pytest.raises(ValueError, match="SHA-256 differs"):
        RadialInferenceBundle(model, bad).make_bridge(library_path=native_cpu_library)
    print("native-bundle", json.dumps({
        **{key: value for key, value in fresh.items() if key != "potentials"},
        "max_abs_alpha_potential": direct_potentials["alpha"].abs().max().item(),
    }, sort_keys=True))
