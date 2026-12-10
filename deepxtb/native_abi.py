"""ctypes layouts shared by native dependency preflight and the SCC bridge.

Only the published CPU initializer contract is probed here. The callback and
CUDA device-model ABI still require a pinned companion build.
"""

from __future__ import annotations

import ctypes

NATIVE_ABI_VERSION = 1
GFN2_SCC_STATE_SCHEMA_REDUCED_V1 = 1


class _ContextOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("cpu_threads", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("stream", ctypes.c_void_p),
    ]


class _ConstBuffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("size_bytes", ctypes.c_size_t),
        ("memory_space", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class _Buffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("size_bytes", ctypes.c_size_t),
        ("memory_space", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class _Batch(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_point_charges", ctypes.c_int64),
        ("total_charge_response_elements", ctypes.c_int64),
        ("atom_offsets", _ConstBuffer),
        ("atomic_numbers", _ConstBuffer),
        ("positions", _ConstBuffer),
        ("molecular_charges", _ConstBuffer),
        ("unpaired_electrons", _ConstBuffer),
        ("point_charge_offsets", _ConstBuffer),
        ("point_charge_positions", _ConstBuffer),
        ("point_charge_values", _ConstBuffer),
        ("point_charge_gammas", _ConstBuffer),
        ("atomic_potential_shifts", _ConstBuffer),
        ("charge_response_offsets", _ConstBuffer),
        ("charge_response_matrix", _ConstBuffer),
        ("spin_channels", _ConstBuffer),
        ("total_interactions", ctypes.c_int64),
        ("interaction_descriptors", _ConstBuffer),
        ("interaction_payload", _ConstBuffer),
        ("cell_matrices", _ConstBuffer),
        ("periodic_axes", _ConstBuffer),
    ]


class _ComputeOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("model", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("max_scc_iterations", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("charge_tolerance", ctypes.c_double),
        ("energy_tolerance", ctypes.c_double),
        ("electronic_temperature", ctypes.c_double),
        ("scc_start_mode", ctypes.c_int32),
        ("reserved_v2", ctypes.c_uint32),
        ("scc_mixer", ctypes.c_int32),
        ("scc_mixer_history", ctypes.c_int32),
        ("scc_mixer_damping", ctypes.c_double),
        ("determinism", ctypes.c_int32),
        ("reserved_v3", ctypes.c_uint32),
    ]


class _BatchResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("energies", _Buffer),
        ("forces", _Buffer),
        ("atomic_charges", _Buffer),
        ("point_charge_forces", _Buffer),
        ("scc_iterations", _Buffer),
        ("scc_converged", _Buffer),
        ("per_system_status", _Buffer),
        ("dipole_moments", _Buffer),
        ("quadrupole_moments", _Buffer),
        ("wiberg_orders", _Buffer),
        ("spin_populations", _Buffer),
    ]


class _Gfn2SccStateInfo(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_state_info_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_shells", ctypes.c_int64),
        ("total_orbitals", ctypes.c_int64),
        ("total_spin_shells", ctypes.c_int64),
        ("total_spin_atoms", ctypes.c_int64),
        ("total_hamiltonian_elements", ctypes.c_int64),
        ("representation_hash", ctypes.c_uint64),
    ]


class _Gfn2SccStateView(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_state_view_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_shells", ctypes.c_int64),
        ("total_orbitals", ctypes.c_int64),
        ("total_spin_shells", ctypes.c_int64),
        ("total_spin_atoms", ctypes.c_int64),
        ("representation_hash", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("shell_offsets", _ConstBuffer),
        ("orbital_offsets", _ConstBuffer),
        ("valence_electrons", _ConstBuffer),
        ("shell_charges", _ConstBuffer),
        ("atomic_dipoles", _ConstBuffer),
        ("atomic_quadrupoles", _ConstBuffer),
    ]


class _Gfn2SccStateExport(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_state_export_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_shells", ctypes.c_int64),
        ("total_orbitals", ctypes.c_int64),
        ("total_spin_shells", ctypes.c_int64),
        ("total_spin_atoms", ctypes.c_int64),
        ("representation_hash", ctypes.c_uint64),
        ("valid", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("shell_offsets", _Buffer),
        ("orbital_offsets", _Buffer),
        ("valence_electrons", _Buffer),
        ("shell_charges", _Buffer),
        ("atomic_dipoles", _Buffer),
        ("atomic_quadrupoles", _Buffer),
    ]


class _Gfn2SccObservation(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_observation_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("consumed_shell_charges", _Buffer),
        ("consumed_atomic_charges", _Buffer),
        ("consumed_atomic_dipoles", _Buffer),
        ("consumed_atomic_quadrupoles", _Buffer),
        ("first_hamiltonian", _Buffer),
        ("first_residual_rms", _Buffer),
        ("first_residual_max", _Buffer),
    ]


class _DeviceModel(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("geometry_dim", ctypes.c_int64),
        ("electronic_dim", ctypes.c_int64),
        ("hidden_dim", ctypes.c_int64),
        ("max_atomic_number", ctypes.c_int64),
        ("projection_width", ctypes.c_int64),
        ("radial_count", ctypes.c_int64),
        ("output_scale", ctypes.c_double),
        ("parameters", _ConstBuffer),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


_CPU_ABI_SPECS: tuple[tuple[str, str, type[ctypes.Structure]], ...] = (
    ("context_options", "xtbloom_context_options_init", _ContextOptions),
    ("batch", "xtbloom_batch_init", _Batch),
    ("compute_options", "xtbloom_compute_options_init", _ComputeOptions),
    ("batch_result", "xtbloom_batch_result_init", _BatchResult),
)
