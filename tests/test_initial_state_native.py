from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    DEEPXTB_INITIAL_STATE_KERNEL_ENV,
    CompiledLocalEquivariantPredictor,
    LocalEquivariantInitialStateModel,
    StructureInput,
    build_initial_state_kernel,
    load_initial_state_kernel,
)


def _water() -> StructureInput:
    return StructureInput(
        np.array([8, 1, 1], dtype=np.int32),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.3, 1.2, 0.0]]),
    )


def _unpack(values: np.ndarray, structure: StructureInput):
    shells = sum(1 if int(z) == 1 else 2 for z in structure.atomic_numbers)
    natom = len(structure.atomic_numbers)
    return (
        values[:shells],
        values[shells : shells + 3 * natom].reshape(-1, 3),
        values[shells + 3 * natom :].reshape(-1, 6),
    )


def _sym6_to_matrix(values: np.ndarray) -> np.ndarray:
    return np.stack([
        np.array([
            [v[0], v[1], v[3]],
            [v[1], v[2], v[4]],
            [v[3], v[4], v[5]],
        ])
        for v in values
    ])


@pytest.fixture(scope="module")
def built_kernel_native(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cpp_kernel_native") / "liblocal_eq_native.so"
    return build_initial_state_kernel(out, march_native=True)


@pytest.fixture(scope="module")
def built_kernel_portable(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cpp_kernel_portable") / "liblocal_eq_portable.so"
    return build_initial_state_kernel(out, march_native=False)


@pytest.mark.parametrize(
    ("hidden_dim", "radial_centers", "num_layers"),
    [
        (5, 5, 1),
        (5, 7, 3),
        (16, 16, 3),
        (24, 16, 3),
        (32, 16, 2),
    ],
)
def test_cpp_kernel_matches_torch_and_numpy_across_shapes(
    built_kernel_native: Path,
    hidden_dim: int,
    radial_centers: int,
    num_layers: int,
) -> None:
    torch.manual_seed(101 + hidden_dim + num_layers)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=hidden_dim,
        radial_centers=radial_centers,
        num_layers=num_layers,
        cutoff=7.0,
    ).eval()

    rng = np.random.default_rng(7 + hidden_dim)
    large_z = rng.choice(np.array([1, 6, 7, 8], dtype=np.int32), size=48)
    if int(large_z.sum()) % 2 != 0:
        large_z[0] = 6 if large_z[0] in (1, 7) else 1
    large_xyz = rng.uniform(-9.0, 9.0, size=(48, 3))
    candidates = (
        _water(),
        # Disconnected fragments + isolated atom (0 neighbors within cutoff).
        StructureInput(
            np.array([8, 1, 1, 6, 8, 8], dtype=np.int32),
            np.array([
                [0.0, 0.0, 0.0],
                [1.4, 0.0, 0.0],
                [-0.3, 1.2, 0.0],
                [20.0, 0.0, 0.0],
                [22.3, 0.0, 0.0],
                [50.0, 10.0, 0.0],
            ]),
        ),
        # Zero edges at all.
        StructureInput(
            np.array([6, 8], dtype=np.int32),
            np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
        ),
        # Single atom.
        StructureInput(np.array([6], dtype=np.int32), np.array([[1.0, -2.0, 0.5]])),
        # Dense random geometry exercising multi-tile AVX2 GEMM paths.
        StructureInput(large_z, large_xyz),
    )

    for structure in candidates:
        ref = model.predict(structure)
        np32 = model.predict_cpu_numpy(structure, precision="fp32")
        cpp64 = model.predict_cpu_native(
            structure, precision="fp64", library_path=built_kernel_native
        )
        cpp32 = model.predict_cpu_native(
            structure, precision="fp32", library_path=built_kernel_native
        )
        np.testing.assert_allclose(cpp64.values, ref.values, atol=1e-12, rtol=0)
        np.testing.assert_allclose(cpp32.values, ref.values, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(cpp32.values, np32.values, atol=1e-5, rtol=1e-5)
        assert cpp64.values.dtype == np.dtype(np.float64)
        assert cpp32.values.dtype == np.dtype(np.float64)
        assert np.sum(cpp64.values[: cpp64.shell_count]) == pytest.approx(
            0.0, abs=1e-14
        )
        assert np.sum(cpp32.values[: cpp32.shell_count]) == pytest.approx(
            0.0, abs=1e-14
        )
        _, _, q64 = _unpack(cpp64.values, structure)
        _, _, q32 = _unpack(cpp32.values, structure)
        np.testing.assert_allclose(
            q64[:, 0] + q64[:, 2] + q64[:, 5], 0.0, atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            q32[:, 0] + q32[:, 2] + q32[:, 5], 0.0, atol=1e-5, rtol=0
        )
        assert cpp64.coordinate_sha256 == ref.coordinate_sha256
        assert cpp32.coordinate_sha256 == ref.coordinate_sha256


def test_cpp_kernel_portable_matches_native_build(
    built_kernel_native: Path,
    built_kernel_portable: Path,
) -> None:
    torch.manual_seed(19)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=16, radial_centers=16, num_layers=3, cutoff=7.0
    ).eval()
    rng = np.random.default_rng(42)
    z32 = rng.choice(np.array([1, 6, 7, 8], dtype=np.int32), size=32)
    if int(z32.sum()) % 2 != 0:
        z32[0] = 6 if z32[0] in (1, 7) else 1
    structure = StructureInput(z32, rng.uniform(-7.0, 7.0, size=(32, 3)))
    nat64 = model.predict_cpu_native(
        structure, precision="fp64", library_path=built_kernel_native
    )
    por64 = model.predict_cpu_native(
        structure, precision="fp64", library_path=built_kernel_portable
    )
    nat32 = model.predict_cpu_native(
        structure, precision="fp32", library_path=built_kernel_native
    )
    por32 = model.predict_cpu_native(
        structure, precision="fp32", library_path=built_kernel_portable
    )
    np.testing.assert_allclose(nat64.values, por64.values, atol=1e-13, rtol=0)
    np.testing.assert_allclose(nat32.values, por32.values, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpp_kernel_preserves_o3_and_permutation_equivariance(
    built_kernel_native: Path,
    precision: str,
) -> None:
    torch.manual_seed(31)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=16, radial_centers=12, num_layers=3, cutoff=8.0
    ).eval()
    structure = StructureInput(
        np.array([6, 8, 1, 1], dtype=np.int32),
        np.array([
            [0.0, 0.0, 0.0],
            [2.28, 0.0, 0.0],
            [-1.1, 1.75, 0.15],
            [-1.05, -1.72, -0.22],
        ]),
    )
    atol = 1e-11 if precision == "fp64" else 1e-5
    with model.compile_cpu_native(
        precision=precision, library_path=built_kernel_native
    ) as predictor:
        assert isinstance(predictor, CompiledLocalEquivariantPredictor)
        assert len(predictor.weights_sha256) == 64
        assert len(predictor.library_sha256) == 64
        base = predictor.predict(structure)
        charge, dipole, quad = _unpack(base.values, structure)
        q_mat = _sym6_to_matrix(quad)

        shifted = StructureInput(
            structure.atomic_numbers, structure.positions + [3.5, -1.2, 7.0]
        )
        np.testing.assert_allclose(
            predictor.predict(shifted).values, base.values, atol=atol, rtol=0
        )

        theta = 0.71
        proper = np.array([
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ])
        improper = proper @ np.diag([-1.0, 1.0, 1.0])
        for transform in (proper, improper):
            rotated = StructureInput(
                structure.atomic_numbers, structure.positions @ transform.T
            )
            r_q, r_d, r_quad = _unpack(predictor.predict(rotated).values, rotated)
            np.testing.assert_allclose(r_q, charge, atol=atol, rtol=0)
            np.testing.assert_allclose(r_d, dipole @ transform.T, atol=atol, rtol=0)
            np.testing.assert_allclose(
                _sym6_to_matrix(r_quad), transform @ q_mat @ transform.T,
                atol=atol, rtol=0,
            )

        perm = np.array([2, 0, 3, 1])
        permuted = StructureInput(
            structure.atomic_numbers[perm], structure.positions[perm]
        )
        p_q, p_d, p_quad = _unpack(predictor.predict(permuted).values, permuted)
        shell_indices = np.array([4, 0, 1, 5, 2, 3])
        np.testing.assert_allclose(p_q, charge[shell_indices], atol=atol, rtol=0)
        np.testing.assert_allclose(p_d, dipole[perm], atol=atol, rtol=0)
        np.testing.assert_allclose(p_quad, quad[perm], atol=atol, rtol=0)

    assert predictor.closed
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict(structure)


def test_cpp_kernel_cache_invalidates_on_weight_update_and_fails_closed(
    built_kernel_native: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=8, radial_centers=6, num_layers=2, cutoff=6.0
    ).eval()
    structure = _water()

    before = model.predict_cpu_native(
        structure, precision="fp64", library_path=built_kernel_native
    )
    # In-place weight update increments tensor._version and must rebuild plan.
    with torch.no_grad():
        model.atom_head[2].weight.add_(0.25)
    after = model.predict_cpu_native(
        structure, precision="fp64", library_path=built_kernel_native
    )
    ref_after = model.predict(structure)
    assert not np.allclose(before.values, after.values)
    np.testing.assert_allclose(after.values, ref_after.values, atol=1e-12, rtol=0)

    model.invalidate_cpu_native_cache()

    # Fail closed on missing explicit library or unavailable auto_build=False.
    missing = tmp_path / "missing.so"
    with pytest.raises(FileNotFoundError):
        load_initial_state_kernel(library_path=missing)
    monkeypatch.delenv(DEEPXTB_INITIAL_STATE_KERNEL_ENV, raising=False)
    monkeypatch.setenv("DEEPXTB_KERNEL_CACHE_DIR", str(tmp_path / "empty_cache"))
    with pytest.raises(RuntimeError, match="unavailable"):
        load_initial_state_kernel(auto_build=False)

    # Fail closed on invalid precision, unsupported elements, or train mode.
    with pytest.raises(ValueError, match="precision"):
        model.predict_cpu_native(
            structure, precision="fp16", library_path=built_kernel_native
        )
    with pytest.raises(ValueError, match="H/C/N/O"):
        model.predict_cpu_native(
            StructureInput(np.array([2, 6], dtype=np.int32), np.zeros((2, 3))),
            precision="fp64",
            library_path=built_kernel_native,
        )
    model.train()
    with pytest.raises(ValueError, match="eval-mode CPU FP64"):
        model.predict_cpu_native(
            structure, precision="fp64", library_path=built_kernel_native
        )
