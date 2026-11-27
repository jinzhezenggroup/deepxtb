"""Real CUDA NN safe-artifact workflow; tiny-set metrics are pipeline evidence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import train_cli
from deepxtb.prediction import read_predictions, run_prediction
from tools import import_spice_des_monomers as importer


@pytest.mark.native_cpu_cuda
def test_gpu_training_safe_reload_fresh_prediction_and_offline_metrics(
    tmp_path, monkeypatch, native_cpu_library, native_cuda_runtime, record_property
):
    del native_cuda_runtime
    data = tmp_path / "data"
    monkeypatch.setattr("sys.argv", [
        "import_spice_des_monomers", "--first-per-group", "--output", str(data),
    ])
    assert importer.main() == 0
    config = json.loads((
        Path(__file__).resolve().parents[1] / "examples" / "spice_energy_gpu.json"
    ).read_text())
    config["manifest"] = str(data / "manifest.json")
    config["optimization"].update({"epochs": 1, "batch_size": 4})
    config_path = tmp_path / "training.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "run"
    history = train_cli.run_training(
        config_path, library_path=native_cpu_library, output=output
    )
    assert history["status"] == "PASS"
    assert history["identity"]["execution"]["actual_nn_device"].startswith("cuda:")
    assert history["test_partition_used_for_training_or_selection"] is False
    evidence = {"cuda_nn_forward_calls": 0}

    def forward(module, inputs, result):
        if isinstance(module, torch.nn.Linear):
            assert result.device.type == "cuda"
            assert result.dtype == torch.float64
            assert all(p.device.type == "cuda" for p in module.parameters())
            evidence["cuda_nn_forward_calls"] += 1

    summaries = []
    for mode in ("native", "finite_difference"):
        direct_path = tmp_path / f"direct-{mode}.jsonl"
        handle = torch.nn.modules.module.register_module_forward_hook(forward)
        try:
            direct = run_prediction(
                bundle_path=output / "best", manifest=data / "manifest.json",
                library_path=native_cpu_library, output=direct_path,
                partition="test", calibration_path=output / "initial_calibration.json",
                nn_device="cuda", request_forces=True, force_mode=mode,
                finite_difference_step=1e-4,
            )
        finally:
            handle.remove()
        fresh_path = tmp_path / f"fresh-{mode}.jsonl"
        result = subprocess.run([
            sys.executable, "-m", "deepxtb.predict_cli",
            "--bundle", str(output / "best"),
            "--manifest", str(data / "manifest.json"),
            "--library", str(native_cpu_library), "--partition", "test",
            "--calibration", str(output / "initial_calibration.json"),
            "--nn-device", "cuda", "--forces", "--force-mode", mode,
            "--finite-difference-step", "1e-4", "--output", str(fresh_path),
        ], capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr + result.stdout
        fresh = read_predictions(fresh_path)
        # FP64 callbacks and the same CPU library/settings justify this absolute
        # allowance for process-local CUDA/BLAS rounding; identities stay exact.
        assert len(fresh) == len(direct)
        for actual, expected in zip(fresh, direct, strict=True):
            for key in (
                "frame_id", "structure_sha256", "group_id", "natom", "charge",
                "multiplicity", "units", "provenance", "calibration", "work",
            ):
                assert actual[key] == expected[key]
            for name, route in actual["predictions"].items():
                reference = expected["predictions"][name]
                assert route["status"] == reference["status"] == "success"
                assert route["execution"] == reference["execution"]
                assert route["work"] == reference["work"]
                assert route["energy"] == pytest.approx(
                    reference["energy"], rel=0, abs=1e-9
                )
                np.testing.assert_allclose(
                    route["forces"], reference["forces"], rtol=0, atol=1e-9
                )
        for record in fresh:
            runtime = record["provenance"]["execution"]
            assert runtime["nn_device"] == "cuda"
            assert runtime["actual_nn_device"].startswith("cuda:")
            assert runtime["actual_scc_backend"] == "cpu"
            assert runtime["nn_precision"] == runtime["native_precision"] == "float64"
            routes = record["predictions"]
            assert all(r["status"] == "success" for r in routes.values())
            assert routes["raw"]["execution"]["nn_device"] is None
            assert routes["raw"]["forces"] == routes["calibrated"]["forces"]
            assert record["work"]["total_scc_solves"] == 3 + 6 * record["natom"]
        reports = []
        offline_env = dict(os.environ)
        offline_env["CUDA_VISIBLE_DEVICES"] = ""
        for key in (
            "DEEPXTB_XTBLOOM_LIBRARY", "DEEPXTB_XTBLOOM_CUDA_LIBRARY", "XTBLOOM_LIBRARY"
        ):
            offline_env.pop(key, None)
        for label in ("first", "replay"):
            report_path = tmp_path / f"{label}-{mode}-report.json"
            result = subprocess.run([
                sys.executable, "-m", "deepxtb.eval_cli",
                "--manifest", str(data / "manifest.json"),
                "--predictions", str(fresh_path), "--partition", "test",
                "--output", str(report_path),
            ], capture_output=True, text=True, env=offline_env, timeout=30)
            assert result.returncode == 0, result.stderr + result.stdout
            reports.append(json.loads(report_path.read_text()))
        assert reports[0] == reports[1]
        report = reports[0]
        assert report["complete_coverage"] is True
        assert report["force_evaluation"]["requested"] is True
        assert report["force_evaluation"]["labeled_count"] == report["expected_count"]
        assert set(report["routes"]) == {"raw", "calibrated", "learned"}
        for route in report["routes"].values():
            assert route["forces"]["coverage"] == 1.0
            assert route["forces"]["conditional_metrics"]["force_rmse"] is not None
        summaries.append({
            "force_mode": mode, "expected_count": report["expected_count"],
            "work": report["work"],
            "energy_rmse": {
                name: route["conditional_metrics"]["total_energy_rmse"]
                for name, route in report["routes"].items()
            },
            "force_rmse": {
                name: route["forces"]["conditional_metrics"]["force_rmse"]
                for name, route in report["routes"].items()
            },
        })
    assert evidence["cuda_nn_forward_calls"] > 0
    record_property("gpu_saved_model_workflow", json.dumps({
        **evidence, "energy_and_force_reproduction_atol": 1e-9,
        "energy_and_force_reproduction_rtol": 0,
        "offline_identical_saved_predictions_reproduce_exactly": True,
        "offline_gpu_and_library_environment_removed": True,
        "modes": summaries,
    }))
