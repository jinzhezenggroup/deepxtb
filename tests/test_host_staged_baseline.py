"""Keep host-staged corrections paired with an explicit same-library CPU solve."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from deepxtb import (
    DeepXTBDPA4Model,
    NativeSCCBridge,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
)


class _DispatchLibrary:
    """Model native dispatch, with deliberately different CPU/CUDA baselines."""

    def __init__(self, *, fail_cpu_context: bool = False) -> None:
        self.fail_cpu_context = fail_cpu_context
        self.cpu_converged = True
        self.contexts: dict[int, tuple[int, int]] = {}
        self.callbacks: dict[int, bool] = {}
        self.destroyed: list[int] = []
        self.computes: list[dict[str, Any]] = []
        self.bridge: NativeSCCBridge | None = None

    @staticmethod
    def xtbloom_context_options_init(_options, _size):
        return 0

    def xtbloom_context_create(self, options_pointer, context_pointer):
        options = options_pointer._obj
        if options.backend == 1 and self.fail_cpu_context:
            return 6
        context_id = len(self.contexts) + 1
        self.contexts[context_id] = (options.backend, options.cpu_threads)
        context_pointer._obj.value = context_id
        return 0

    def xtbloom_context_destroy(self, context):
        self.destroyed.append(context.value)

    def xtbloom_context_set_external_energy_callback(self, context, callback, _data):
        self.callbacks[context.value] = bool(callback)
        return 0

    @staticmethod
    def xtbloom_get_last_error():
        return b"CPU reference unavailable"

    @staticmethod
    def xtbloom_batch_init(_batch, _size):
        return 0

    @staticmethod
    def xtbloom_compute_options_init(_options, _size):
        return 0

    @staticmethod
    def xtbloom_batch_result_init(_result, _size):
        return 0

    @staticmethod
    def _write(buffer, ctype, values):
        pointer = ctypes.cast(buffer.data, ctypes.POINTER(ctype))
        for index, value in enumerate(values):
            pointer[index] = value

    def xtbloom_compute(self, context, batch_pointer, options_pointer, result_pointer):
        batch = batch_pointer._obj
        options = options_pointer._obj
        result = result_pointer._obj
        backend, _threads = self.contexts[context.value]
        callback = self.callbacks.get(context.value, False)
        route = "cpu-host-staged" if backend == 2 and callback else (
            "cpu" if backend == 1 else "cuda"
        )
        self.computes.append({
            "route": route,
            "callback": callback,
            "model": options.model,
            "temperature": options.electronic_temperature,
            "iterations": options.max_scc_iterations,
            "charge_tolerance": options.charge_tolerance,
            "energy_tolerance": options.energy_tolerance,
        })
        energy = -1.125 if callback else -1.25 if backend == 1 else -9.0
        converged = callback or backend != 1 or self.cpu_converged
        self._write(result.energies, ctypes.c_double, [energy])
        self._write(result.atomic_charges, ctypes.c_double, [0.0] * batch.total_atoms)
        self._write(result.scc_iterations, ctypes.c_int32, [4])
        self._write(result.scc_converged, ctypes.c_uint8, [int(converged)])
        self._write(result.per_system_status, ctypes.c_int32, [0])
        if options.flags & 2:
            self._write(result.forces, ctypes.c_double, [0.0] * (3 * batch.total_atoms))
        if callback:
            assert self.bridge is not None
            self.bridge._last_density_charge = np.eye(batch.total_atoms)
            self.bridge._last_density_spin = np.zeros((batch.total_atoms,) * 2)
            parameter = next(self.bridge.model.parameters())
            self.bridge._last_correction_energy_tensor = parameter.sum() * 0 + 0.125
        return 0


def _structure() -> StructureInput:
    return StructureInput(
        np.array([1, 1]),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        charge=0.0,
        multiplicity=1,
    )


def _fake_bridge(monkeypatch, library: _DispatchLibrary) -> NativeSCCBridge:
    monkeypatch.setenv("XTBLOOM_CPU_ISA", "baseline")
    monkeypatch.setattr(
        NativeSCCBridge, "_load_library",
        staticmethod(lambda *_args, **_kwargs: library),
    )
    monkeypatch.setattr(NativeSCCBridge, "_configure_library", lambda _self: None)
    bridge = NativeSCCBridge(
        DeepXTBDPA4Model(19, 2, hidden_dim=4).double(),
        native_backend="cuda-host-staged",
        cpu_threads=2,
        max_scc_iterations=250,
        charge_tolerance=1.0e-8,
        energy_tolerance=1.0e-10,
        projection_mode="native-shell",
        force_mode="native",
    )
    library.bridge = bridge
    return bridge


def _backend(bridge: NativeSCCBridge) -> XTBloomBackend:
    return XTBloomBackend(
        sc_bridge=bridge,
        cpu_threads=bridge.cpu_threads,
        max_scc_iterations=bridge.max_scc_iterations,
        charge_tolerance=bridge.charge_tolerance,
        energy_tolerance=bridge.energy_tolerance,
        electronic_temperature=bridge.electronic_temperature,
    )


@pytest.mark.parametrize("differentiable", [False, True])
def test_host_staged_pairs_cpu_baseline_and_reports_both_routes(
    monkeypatch, differentiable: bool,
) -> None:
    library = _DispatchLibrary()
    bridge = _fake_bridge(monkeypatch, library)
    try:
        compute = (
            bridge.self_consistent_torch if differentiable else bridge.self_consistent
        )
        result = compute(
            _structure(), correction_model=bridge.model,
            backend=_backend(bridge),
        )
        energy = result.energy.item() if differentiable else result.energy
        assert energy == -1.125
        assert result.metadata["base_energy"] == -1.25
        assert result.metadata["correction_energy"] == 0.125
        assert result.metadata["scc_backend"] == "cpu-host-staged"
        assert result.metadata["context_backend"] == "cuda"
        assert result.metadata["baseline_scc_backend"] == "cpu"
        assert result.metadata["baseline_context_backend"] == "cpu"
        assert result.metadata["baseline_scc_converged"] is True
        assert result.metadata["baseline_scc_iterations"] == 4
        assert result.metadata["baseline_scc_status"] == 0
        assert [item["route"] for item in library.computes] == [
            "cpu-host-staged", "cpu",
        ]
        corrected, baseline = library.computes
        assert {key: value for key, value in corrected.items()
                if key not in {"route", "callback"}} == {
            key: value for key, value in baseline.items()
            if key not in {"route", "callback"}
        }
        assert sorted(library.contexts.values()) == [(1, 2), (2, 2)]
    finally:
        bridge.close()
        bridge.close()
    assert sorted(library.destroyed) == sorted(library.contexts)


def test_host_staged_rejects_failed_cpu_reference_without_cuda_fallback(monkeypatch):
    library = _DispatchLibrary()
    bridge = _fake_bridge(monkeypatch, library)
    library.cpu_converged = False
    try:
        with pytest.raises(SCCValidationError, match="baseline SCC solve"):
            bridge.self_consistent(
                _structure(), correction_model=bridge.model,
                backend=_backend(bridge),
            )
    finally:
        bridge.close()
    assert [item["route"] for item in library.computes] == ["cpu-host-staged", "cpu"]


def test_host_staged_requires_cpu_context_before_computation(monkeypatch):
    library = _DispatchLibrary(fail_cpu_context=True)
    with pytest.raises(RuntimeError, match="CPU reference unavailable"):
        _fake_bridge(monkeypatch, library)
    assert library.computes == []
    assert library.destroyed == list(library.contexts)


@pytest.mark.parametrize("cpu_isa", [None, "auto", "avx2"])
def test_host_staged_requires_declared_baseline_isa_before_loading(
    monkeypatch, cpu_isa: str | None,
) -> None:
    if cpu_isa is None:
        monkeypatch.delenv("XTBLOOM_CPU_ISA", raising=False)
    else:
        monkeypatch.setenv("XTBLOOM_CPU_ISA", cpu_isa)

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("an incompatible CPU ISA must fail before loading native code")

    monkeypatch.setattr(NativeSCCBridge, "_load_library", staticmethod(unexpected_load))
    with pytest.raises(ValueError, match="XTBLOOM_CPU_ISA=baseline"):
        NativeSCCBridge(
            DeepXTBDPA4Model(19, 2, hidden_dim=4).double(),
            native_backend="cuda-host-staged",
        )
    assert os.environ.get("XTBLOOM_CPU_ISA") == cpu_isa


def test_host_staged_missing_cpu_context_cannot_use_cuda_baseline(monkeypatch):
    library = _DispatchLibrary()
    bridge = _fake_bridge(monkeypatch, library)
    baseline_context = bridge._baseline_context
    bridge._baseline_context = None
    try:
        with pytest.raises(RuntimeError, match="CPU baseline context unavailable"):
            bridge.self_consistent(
                _structure(), correction_model=bridge.model, backend=_backend(bridge),
            )
    finally:
        bridge._baseline_context = baseline_context
        bridge.close()
    assert [item["route"] for item in library.computes] == ["cpu-host-staged"]


@pytest.mark.native_cuda
def test_host_staged_zero_model_matches_same_build_cpu_oracle(
    native_cuda_library: Path, monkeypatch,
) -> None:
    """Certify only baseline routing, with actual GPU-context construction."""
    # This reference deliberately uses the CUDA build's CPU context, even when
    # the user separately configured a different CPU-only shared library.
    monkeypatch.delenv("DEEPXTB_XTBLOOM_LIBRARY", raising=False)
    monkeypatch.delenv("XTBLOOM_LIBRARY", raising=False)
    model = DeepXTBDPA4Model(19, 2, hidden_dim=8).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    settings = {
        "cpu_threads": 1,
        "max_scc_iterations": 250,
        "charge_tolerance": 1.0e-8,
        "energy_tolerance": 1.0e-10,
        "electronic_temperature": 0.0,
        "projection_mode": "native-shell",
    }
    staged = NativeSCCBridge(
        model, library_path=native_cuda_library,
        native_backend="cuda-host-staged", **settings,
    )
    try:
        cpu = NativeSCCBridge(
            model, library_path=native_cuda_library, native_backend="cpu", **settings,
        )
        try:
            oracle = cpu.baseline_singlepoint(_structure())
            paired = staged.self_consistent_torch(
                _structure(), correction_model=model,
                backend=_backend(staged),
            )
        finally:
            cpu.close()
    finally:
        staged.close()

    assert paired.metadata["scc_backend"] == "cpu-host-staged"
    assert paired.metadata["baseline_scc_backend"] == "cpu"
    assert paired.metadata["scc_converged"] is True
    assert paired.metadata["baseline_scc_converged"] is True
    assert oracle.metadata["scc_backend"] == "cpu"
    assert oracle.metadata["scc_converged"] is True
    assert paired.energy.item() == pytest.approx(oracle.energy, rel=0, abs=1.0e-10)
    assert paired.base_energy == pytest.approx(oracle.energy, rel=0, abs=1.0e-10)
    assert paired.metadata["correction_energy"] == pytest.approx(0, rel=0, abs=1.0e-10)
    print(json.dumps({
        "library_sha256": hashlib.sha256(native_cuda_library.read_bytes()).hexdigest(),
        "system": "H2, Q=0, M=1, R=1.4 bohr, nonperiodic",
        "native_precision": "FP64",
        "model_dtype": str(next(model.parameters()).dtype),
        "representation": model.descriptor_config.to_dict(),
        "settings": settings,
        "energy_unit": "Hartree",
        "absolute_tolerance": 1.0e-10,
        "corrected_energy": paired.energy.item(),
        "baseline_energy": paired.base_energy,
        "oracle_energy": oracle.energy,
        "corrected_scc_iterations": paired.metadata["scc_iterations"],
        "baseline_scc_iterations": paired.metadata["baseline_scc_iterations"],
        "oracle_scc_iterations": oracle.metadata["scc_iterations"],
    }, sort_keys=True))
