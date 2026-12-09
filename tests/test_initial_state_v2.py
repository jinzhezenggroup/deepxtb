from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from deepxtb import (
    LocalEquivariantInitialStateModel,
    LocalEquivariantV2InitialStateModel,
    StructureInput,
    build_initial_state_kernel,
    load_initial_state_bundle,
    make_initial_state_model,
    save_initial_state_bundle,
)
from deepxtb.initial_state_train import _batch_loss, _loss, _scheduled_learning_rate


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


def _formaldehyde() -> StructureInput:
    return StructureInput(
        np.array([6, 8, 1, 1], dtype=np.int32),
        np.array([
            [0.0, 0.0, 0.0],
            [2.28, 0.0, 0.0],
            [-1.1, 1.75, 0.15],
            [-1.05, -1.72, -0.22],
        ]),
    )


def _water() -> StructureInput:
    return StructureInput(
        np.array([8, 1, 1], dtype=np.int32),
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.3, 1.2, 0.0]]),
    )


@pytest.fixture(scope="module")
def built_kernel_v2(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cpp_kernel_v2") / "liblocal_eq_v2.so"
    return build_initial_state_kernel(out, march_native=True)


def test_v2_preserves_o3_permutation_charge_and_traceless() -> None:
    torch.manual_seed(41)
    structure = _formaldehyde()
    model = make_initial_state_model(
        "local-equivariant-v2",
        hidden_dim=16,
        radial_centers=8,
        num_layers=3,
        cutoff=7.0,
        lr_channels=8,
    )
    assert isinstance(model, LocalEquivariantV2InitialStateModel)
    assert model.architecture == "local-equivariant-v2"
    model.eval()
    # Non-zero LR gates so the long-range paths actively contribute.
    with torch.no_grad():
        for lr in model.lr_layers:
            lr.v_gate.bias.fill_(0.3)
            lr.t_gate.bias.fill_(0.25)

    base = model.predict(structure)
    charge, dipole, quad = _unpack(base.values, structure)
    assert np.sum(charge) == pytest.approx(0.0, abs=1e-14)
    np.testing.assert_allclose(
        quad[:, 0] + quad[:, 2] + quad[:, 5], 0.0, atol=1e-14, rtol=0
    )

    shifted = StructureInput(
        structure.atomic_numbers, structure.positions + [3.5, -1.2, 7.0]
    )
    np.testing.assert_allclose(
        model.predict(shifted).values, base.values, atol=1e-12, rtol=0
    )

    theta = 0.71
    proper = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    improper = proper @ np.diag([-1.0, 1.0, 1.0])
    q_mat = _sym6_to_matrix(quad)
    for transform in (proper, improper):
        rotated = StructureInput(
            structure.atomic_numbers, structure.positions @ transform.T
        )
        r_q, r_d, r_quad = _unpack(model.predict(rotated).values, rotated)
        np.testing.assert_allclose(r_q, charge, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r_d, dipole @ transform.T, atol=1e-11, rtol=0)
        np.testing.assert_allclose(
            _sym6_to_matrix(r_quad), transform @ q_mat @ transform.T,
            atol=1e-11, rtol=0,
        )

    perm = np.array([2, 0, 3, 1])
    permuted = StructureInput(
        structure.atomic_numbers[perm], structure.positions[perm]
    )
    p_q, p_d, p_quad = _unpack(model.predict(permuted).values, permuted)
    shell_indices = np.array([4, 0, 1, 5, 2, 3])
    np.testing.assert_allclose(p_q, charge[shell_indices], atol=1e-12, rtol=0)
    np.testing.assert_allclose(p_d, dipole[perm], atol=1e-12, rtol=0)
    np.testing.assert_allclose(p_quad, quad[perm], atol=1e-12, rtol=0)


def test_v2_long_range_layer_couples_fragments_beyond_local_cutoff() -> None:
    torch.manual_seed(13)
    model = LocalEquivariantV2InitialStateModel(
        hidden_dim=12, radial_centers=6, num_layers=3, cutoff=5.0, lr_channels=6
    ).eval()
    with torch.no_grad():
        for lr in model.lr_layers:
            lr.v_gate.bias.fill_(0.5)
            lr.t_gate.bias.fill_(0.5)
            lr.s_mlp[2].weight.mul_(5.0)
    water_xyz = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.3, 1.2, 0.0]])
    # Both placements are > 5.0 bohr cutoff away from the water molecule.
    frag_a = StructureInput(
        np.array([8, 1, 1, 6, 8], dtype=np.int32),
        np.vstack([water_xyz, [[10.0, 0.0, 0.0], [12.2, 0.0, 0.0]]]),
    )
    frag_b = StructureInput(
        np.array([8, 1, 1, 6, 8], dtype=np.int32),
        np.vstack([water_xyz, [[10.0, 0.0, 0.0], [10.0, 2.2, 0.0]]]),
    )
    _, dip_a, quad_a = _unpack(model.predict(frag_a).values, frag_a)
    _, dip_b, quad_b = _unpack(model.predict(frag_b).values, frag_b)
    # Unlike local-only v1, rotating the distant CO dipole induces nonzero
    # long-range electric field & EFG response on the probe water molecule.
    assert np.max(np.abs(dip_a[:3] - dip_b[:3])) > 1e-6
    assert np.max(np.abs(quad_a[:3] - quad_b[:3])) > 1e-6


def test_forward_batch_matches_single_forward_for_v1_and_v2() -> None:
    rng = np.random.default_rng(17)
    z12 = rng.choice(np.array([1, 6, 7, 8], dtype=np.int32), size=12)
    if int(z12.sum()) % 2 != 0:
        z12[0] = 6 if z12[0] in (1, 7) else 1
    batch = [
        _water(),
        _formaldehyde(),
        StructureInput(z12, rng.uniform(-5.0, 5.0, size=(12, 3))),
    ]
    for arch in ("local-equivariant-v1", "local-equivariant-v2"):
        torch.manual_seed(55)
        model = make_initial_state_model(
            arch, hidden_dim=16, radial_centers=8, num_layers=3, cutoff=7.0,
            lr_channels=8,
        ).eval()
        if isinstance(model, LocalEquivariantV2InitialStateModel):
            with torch.no_grad():
                for lr in model.lr_layers:
                    lr.v_gate.bias.fill_(0.25)
                    lr.t_gate.bias.fill_(0.25)
        singles = [model(st).values for st in batch]
        batched = [out.values for out in model.forward_batch(batch)]
        for s_val, b_val in zip(singles, batched, strict=True):
            np.testing.assert_allclose(
                b_val.detach().numpy(), s_val.detach().numpy(), atol=1e-12, rtol=0
            )


@pytest.mark.parametrize(
    ("hidden_dim", "radial_centers", "num_layers", "lr_channels"),
    [
        (5, 5, 1, 5),
        (16, 16, 3, 8),
        (24, 16, 3, 8),
        (32, 16, 2, 8),
    ],
)
def test_v2_numpy_and_cpp_kernels_match_torch_fp64(
    built_kernel_v2: Path,
    hidden_dim: int,
    radial_centers: int,
    num_layers: int,
    lr_channels: int,
) -> None:
    torch.manual_seed(77 + hidden_dim + lr_channels)
    model = LocalEquivariantV2InitialStateModel(
        hidden_dim=hidden_dim,
        radial_centers=radial_centers,
        num_layers=num_layers,
        cutoff=7.0,
        lr_channels=lr_channels,
    ).eval()
    with torch.no_grad():
        for lr in model.lr_layers:
            lr.v_gate.bias.fill_(0.35)
            lr.t_gate.bias.fill_(0.2)
            lr.s_mlp[2].weight.mul_(4.0)

    rng = np.random.default_rng(99 + hidden_dim)
    z40 = rng.choice(np.array([1, 6, 7, 8], dtype=np.int32), size=40)
    if int(z40.sum()) % 2 != 0:
        z40[0] = 6 if z40[0] in (1, 7) else 1
    candidates = (
        _water(),
        _formaldehyde(),
        StructureInput(np.array([6], dtype=np.int32), np.array([[0.0, 1.0, -0.5]])),
        StructureInput(z40, rng.uniform(-8.0, 8.0, size=(40, 3))),
    )
    for st in candidates:
        ref = model.predict(st)
        np64 = model.predict_cpu_numpy(st, precision="fp64")
        np32 = model.predict_cpu_numpy(st, precision="fp32")
        cpp64 = model.predict_cpu_native(
            st, precision="fp64", library_path=built_kernel_v2
        )
        cpp32 = model.predict_cpu_native(
            st, precision="fp32", library_path=built_kernel_v2
        )
        np.testing.assert_allclose(np64.values, ref.values, atol=1e-12, rtol=0)
        np.testing.assert_allclose(cpp64.values, ref.values, atol=1e-12, rtol=0)
        np.testing.assert_allclose(np32.values, ref.values, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(cpp32.values, ref.values, atol=1e-5, rtol=1e-5)
        assert np.sum(cpp32.values[: cpp32.shell_count]) == pytest.approx(
            0.0, abs=1e-14
        )


def test_v2_gradients_are_finite_and_bundle_roundtrips(tmp_path: Path) -> None:
    torch.manual_seed(9)
    model = LocalEquivariantV2InitialStateModel(
        hidden_dim=8, radial_centers=6, num_layers=3, cutoff=7.0, lr_channels=4
    )
    with torch.no_grad():
        for lr in model.lr_layers:
            lr.v_gate.bias.fill_(0.2)
            lr.t_gate.bias.fill_(0.2)
    out = model(_formaldehyde())
    out.values.square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        assert param.grad.dtype == torch.float64

    model.eval()
    identity = {
        "geometry_identity": {"manifest_sha256": "a" * 64, "dataset_sha256": "b" * 64},
        "label_manifest_sha256": "c" * 64,
        "split_sha256": "d" * 64,
        "label_provenance": {"library_sha256": "e" * 64},
        "execution": {"actual_device": "cpu"},
        "seed": 9,
        "normalization": {"block_rms": [1.0, 1.0, 1.0]},
    }
    manifest = save_initial_state_bundle(
        model, tmp_path / "bundle_v2", training_identity=identity, validation_loss=0.1
    )
    reloaded = load_initial_state_bundle(
        manifest, device="cpu", expected_training_identity=identity
    )
    assert isinstance(reloaded.model, LocalEquivariantV2InitialStateModel)
    assert reloaded.model.lr_channels == 4
    np.testing.assert_allclose(
        model.predict(_formaldehyde()).values,
        reloaded.model.predict(_formaldehyde()).values,
        atol=1e-14,
        rtol=0,
    )


def test_warmup_schedule_and_weighted_batch_loss() -> None:
    assert _scheduled_learning_rate(
        1e-3, epoch=1, total_epochs=10, schedule="cosine", warmup_epochs=2
    ) == pytest.approx(5e-4)
    assert _scheduled_learning_rate(
        1e-3, epoch=2, total_epochs=10, schedule="cosine", warmup_epochs=2
    ) == pytest.approx(1e-3)
    assert _scheduled_learning_rate(
        1e-3, epoch=3, total_epochs=10, schedule="cosine", warmup_epochs=2
    ) == pytest.approx(1e-3)
    assert _scheduled_learning_rate(
        1e-3, epoch=10, total_epochs=10, schedule="cosine", warmup_epochs=2
    ) == pytest.approx(1e-5)

    # Verify _batch_loss with block weights matches manual per-frame weighted mean.
    from deepxtb import ReferenceFrame
    from deepxtb.initial_state_model import SupervisedStateFrame

    torch.manual_seed(11)
    model = LocalEquivariantInitialStateModel(
        hidden_dim=8, radial_centers=6, num_layers=2, cutoff=6.0
    ).eval()
    sts = [_water(), _formaldehyde()]
    items = []
    for idx, st in enumerate(sts):
        frame = ReferenceFrame.from_arrays(
            f"f{idx}",
            f"g{idx}",
            st.atomic_numbers,
            st.positions,
            charge=0,
            multiplicity=1,
            method="geometry-only",
            source="unit-test",
            source_version="1",
            position_unit="bohr",
            electronic_temperature=0.0,
        )
        state = model.predict(st)
        # Perturb target slightly to get non-zero block errors.
        perturbed = state.values.copy()
        perturbed[0] += 0.05
        perturbed[1] -= 0.05
        perturbed[state.shell_count :] += 0.02
        from deepxtb import GFN2SCCState

        items.append(SupervisedStateFrame(frame, GFN2SCCState(st, perturbed), "train"))

    scale = torch.tensor([0.2, 0.1, 0.15], dtype=torch.float64)
    weights = torch.tensor([2.5, 1.0, 1.0], dtype=torch.float64)
    l_single = torch.stack([_loss(model, it, scale, weights) for it in items]).mean()
    l_batch = _batch_loss(model, items, scale, weights)
    assert float(l_batch.item()) == pytest.approx(float(l_single.item()), abs=1e-13)
