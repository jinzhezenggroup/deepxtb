"""Raw paired native SCC evaluation of a frozen GPU initial-state predictor."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .initial_state import GFN2SCCState
from .initial_state_bundle import load_initial_state_bundle
from .initial_state_model import SupervisedStateFrame, load_supervised_states
from .initial_state_train import _require_clean_source
from .model import DeepXTBDPA4Model
from .native_abi import NATIVE_ABI_VERSION
from .native_bridge import NativeSCCBridge
from .prediction import canonical_hash, file_hash, structure_hash

_ENERGY_ATOL = 1e-9
_STATE_ATOL = 1e-8
_WARMUPS = 2
_REPEATS = 30
_TEST_IDS = (
    "cco-0", "cco-12", "cco-25", "cco-37",
    "cc#n-0", "cc#n-12", "cc#n-25", "cc#n-37",
)


def _schedule(frames: tuple[SupervisedStateFrame, ...]) -> list[dict]:
    schedule = []
    for frame_index, item in enumerate(frames):
        for phase, count in (("warmup", _WARMUPS), ("measured", _REPEATS)):
            for repeat in range(count):
                routes = (
                    ("default", "learned")
                    if (frame_index + repeat) % 2 == 0
                    else ("learned", "default")
                )
                schedule.append({
                    "phase": phase, "frame_id": item.frame.frame_id,
                    "repeat": repeat, "routes": list(routes),
                })
    return schedule


def _attempt(
    item: SupervisedStateFrame,
    bridge: NativeSCCBridge,
    model,
    *,
    route: str,
    phase: str,
    repeat: int,
    order: int,
    attempt_id: str,
    protocol_sha256: str,
    initial_override: GFN2SCCState | None = None,
    parent_attempt_id: str | None = None,
) -> dict:
    structure = None
    start = None
    initial = initial_override
    stage = "structure"
    started_native = False
    try:
        structure = item.frame.as_structure_input()
        stage = "pre_sync"
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        if route == "learned":
            # No per-frame feature or prediction cache: this executes every time.
            stage = "prediction"
            initial = model.predict(structure)
            stage = "post_prediction_sync"
            torch.cuda.synchronize()
        stage = "native"
        started_native = True
        result = bridge.gfn2_scc_state_singlepoint(
            structure, initial_state=initial, request_forces=False
        )
        wall_ns = time.perf_counter_ns() - start
        stage = "result_record"
        outcome = {
            "attempt_status": "PASS", "failure_stage": None, "reason": None,
            "native_status": result.result.metadata["scc_status"],
            "scc_converged": result.result.metadata["scc_converged"],
            "scc_iterations": result.result.metadata["scc_iterations"],
            "first_residual_rms": result.first_residual_rms,
            "energy_hartree": result.result.energy,
            "final_state": result.state.values.tolist(),
            "final_state_version": result.state.state_version,
            "state_validation": "PASS",
        }
    except Exception as error:
        if stage != "result_record":
            wall_ns = None if start is None else time.perf_counter_ns() - start
        outcome = {
            "attempt_status": "FAIL", "failure_stage": stage,
            "reason": f"{type(error).__name__}: {error}",
            "native_status": None, "scc_converged": False,
            "scc_iterations": None, "first_residual_rms": None,
            "energy_hartree": None, "final_state": None,
            "final_state_version": None, "state_validation": "UNAVAILABLE",
        }
    return {
        "attempt_id": attempt_id, "protocol_sha256": protocol_sha256,
        "parent_attempt_id": parent_attempt_id,
        "phase": phase, "profile": "cuda_fp64_nn_cpu_fp64_scc",
        "frame_id": item.frame.frame_id, "group_id": item.frame.group_id,
        "structure_sha256": structure_hash(item.frame),
        "natom": int(item.frame.atomic_numbers.size),
        "charge": item.frame.charge, "multiplicity": item.frame.multiplicity,
        "repeat": repeat, "order": order, "route": route,
        "initial_state_source": (
            "predicted" if route == "learned" else
            "oracle_replay" if route == "oracle_replay" else "default"
        ),
        "initial_state_sha256": None if initial is None else initial.state_sha256,
        "residual_trace": {"status": "UNAVAILABLE",
                           "reason": "native state I/O exports first residual only"},
        "scc_attempts": int(started_native),
        "wall_ns": wall_ns, **outcome,
    }


def _not_run(item, *, route: str, phase: str, repeat: int, order: int,
             attempt_id: str, protocol_sha256: str, reason: str) -> dict:
    return {
        "attempt_id": attempt_id, "protocol_sha256": protocol_sha256,
        "parent_attempt_id": None, "phase": phase,
        "profile": "cuda_fp64_nn_cpu_fp64_scc",
        "frame_id": item.frame.frame_id, "group_id": item.frame.group_id,
        "structure_sha256": structure_hash(item.frame),
        "natom": int(item.frame.atomic_numbers.size),
        "charge": item.frame.charge, "multiplicity": item.frame.multiplicity,
        "repeat": repeat, "order": order, "route": route,
        "initial_state_source": "predicted" if route == "learned" else "default",
        "initial_state_sha256": None, "attempt_status": "NOT_RUN",
        "failure_stage": "runner", "reason": reason, "native_status": None,
        "scc_converged": False, "scc_iterations": None,
        "first_residual_rms": None, "residual_trace": {"status": "UNAVAILABLE",
            "reason": "attempt did not start"}, "energy_hartree": None,
        "final_state": None, "scc_attempts": 0, "wall_ns": None,
        "final_state_version": None, "state_validation": "UNAVAILABLE",
    }


def _compare(default: dict, learned: dict, shell_count: int) -> dict:
    """Compare independent strict results using predeclared absolute gates."""

    base = {
        "protocol_sha256": default["protocol_sha256"],
        "profile": default["profile"],
        "comparison_scope": "gfn2_reduced_v1_only",
        "ao_density_status": "UNAVAILABLE",
        "frame_id": default["frame_id"], "group_id": default["group_id"],
        "repeat": default["repeat"], "phase": default["phase"],
        "default_attempt_id": default["attempt_id"],
        "learned_attempt_id": learned["attempt_id"],
        "default_wall_ns": default["wall_ns"],
        "learned_wall_ns": learned["wall_ns"],
        "default_iterations": default["scc_iterations"],
        "learned_iterations": learned["scc_iterations"],
    }
    if default["attempt_status"] != "PASS" or learned["attempt_status"] != "PASS":
        return {**base, "comparison_status": "FAIL", "reason": "attempt failure",
                "energy_abs_hartree": None, "shell_max_abs_e": None,
                "dipole_max_abs_e_bohr": None,
                "quadrupole_max_abs_e_bohr2": None, "iteration_delta": None,
                "time_ratio_default_over_learned": None}
    first = np.asarray(default["final_state"], dtype=np.float64)
    second = np.asarray(learned["final_state"], dtype=np.float64)
    natom = default["natom"]
    for row in (default, learned):
        if (
            row["protocol_sha256"] != base["protocol_sha256"]
            or row["profile"] != base["profile"]
            or row["charge"] != 0 or row["multiplicity"] != 1
            or row["final_state_version"] != 1
            or row["state_validation"] != "PASS"
            or row["native_status"] != 0 or row["scc_converged"] is not True
            or type(row["scc_iterations"]) is not int
            or row["scc_iterations"] < 1
            or not isinstance(row["energy_hartree"], (int, float))
            or not np.isfinite(row["energy_hartree"])
        ):
            raise ValueError("paired PASS attempt lacks strict native evidence")
    if first.shape != second.shape or first.shape != (shell_count + 9 * natom,):
        raise ValueError("paired final-state representation mismatch")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("paired final state is non-finite")
    if abs(float(first[:shell_count].sum())) > _STATE_ATOL or abs(
        float(second[:shell_count].sum())
    ) > _STATE_ATOL:
        raise ValueError("paired shell charge violates neutral state contract")
    difference = np.abs(first - second)
    energy = abs(default["energy_hartree"] - learned["energy_hartree"])
    maxima = [
        float(difference[:shell_count].max()),
        float(difference[shell_count : shell_count + 3 * natom].max()),
        float(difference[shell_count + 3 * natom :].max()),
    ]
    comparable = energy <= _ENERGY_ATOL and all(
        value <= _STATE_ATOL for value in maxima
    )
    return {
        **base,
        "comparison_status": (
            "same_final_state" if comparable else "different_final_state"
        ),
        "reason": None if comparable else "absolute energy or state gate failed",
        "energy_abs_hartree": energy,
        "shell_max_abs_e": maxima[0],
        "dipole_max_abs_e_bohr": maxima[1],
        "quadrupole_max_abs_e_bohr2": maxima[2],
        "iteration_delta": learned["scc_iterations"] - default["scc_iterations"],
        "time_ratio_default_over_learned": (
            default["wall_ns"] / learned["wall_ns"]
            if learned["wall_ns"] > 0 else None
        ),
    }


def _summary(pairs: list[dict], attempts: list[dict]) -> dict:
    measured = [row for row in pairs if row["phase"] == "measured"]
    same = [row for row in measured if row["comparison_status"] == "same_final_state"]
    times = {
        route: [
            row["wall_ns"] / 1e9 for row in attempts
            if row["phase"] == "measured" and row["route"] == route
            and row["wall_ns"] is not None
        ]
        for route in ("default", "learned")
    }
    latency = {
        route: ({
            "median_seconds": float(np.median(values)),
            "iqr_seconds": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
            "p95_seconds": float(np.quantile(values, 0.95)),
        } if values else None)
        for route, values in times.items()
    }
    route_coverage = {}
    for route in ("default", "learned"):
        rows = [
            row for row in attempts
            if row["phase"] == "measured" and row["route"] == route
        ]
        route_coverage[route] = {
            "planned": len(rows),
            "passed": sum(row["attempt_status"] == "PASS" for row in rows),
            "failed": sum(row["attempt_status"] != "PASS" for row in rows),
            "not_run": sum(row["attempt_status"] == "NOT_RUN" for row in rows),
        }
    frames = {}
    for frame_id in dict.fromkeys(row["frame_id"] for row in measured):
        rows = [row for row in same if row["frame_id"] == frame_id]
        frames[frame_id] = {
            "same_state_pairs": len(rows),
            "median_iteration_delta": (
                float(np.median([row["iteration_delta"] for row in rows]))
                if rows else None
            ),
            "median_time_ratio_default_over_learned": (
                float(np.median([
                    row["time_ratio_default_over_learned"] for row in rows
                ])) if rows else None
            ),
        }
    return {
        "scheduled_pairs": len(measured),
        "same_final_state_pairs": len(same),
        "same_final_state_frames": len({row["frame_id"] for row in same}),
        "same_final_state_molecules": len({row["group_id"] for row in same}),
        "failed_pairs": sum(row["comparison_status"] == "FAIL" for row in measured),
        "different_final_state_pairs": sum(
            row["comparison_status"] == "different_final_state" for row in measured
        ),
        "non_improving_iteration_pairs": sum(
            row["iteration_delta"] >= 0 for row in same
        ),
        "slower_or_equal_time_pairs": sum(
            row["time_ratio_default_over_learned"] <= 1 for row in same
        ),
        "all_attempt_latency": latency,
        "route_coverage": route_coverage,
        "same_state_by_frame": frames,
    }


def _run_identity(library_path: str | Path, native_header: str | Path) -> dict:
    """Capture the actual compute allocation and dependency identities."""

    root = Path(__file__).resolve().parents[1]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"paired timing requires {name}=1")
    if os.environ.get("XTBLOOM_CPU_ISA") != "baseline":
        raise ValueError("paired timing requires XTBLOOM_CPU_ISA=baseline")
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("paired timing requires a Slurm compute allocation")
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("paired timing requires affinity pinned to one CPU core")
    library = Path(library_path).resolve(strict=True)
    header = Path(native_header).resolve(strict=True)
    if header.name != "xtbloom.h" or header.parent.name != "xtbloom":
        raise ValueError("native header must be include/xtbloom/xtbloom.h")
    source_root = header.parents[2]
    source_commit = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True,
    ).strip()
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version",
         "--format=csv,noheader"], capture_output=True, text=True,
        check=False, timeout=10,
    )
    linked = subprocess.run(
        ["ldd", str(library)], capture_output=True, text=True,
        check=False, timeout=10,
    )
    if gpu.returncode != 0 or linked.returncode != 0:
        raise RuntimeError("GPU driver or native provider identity unavailable")
    providers = {}
    for line in linked.stdout.splitlines():
        if "=>" not in line:
            continue
        name, value = line.split("=>", 1)
        path = value.strip().split(" ", 1)[0]
        if path.startswith("/") and Path(path).is_file():
            providers[name.strip()] = {"path": path, "sha256": file_hash(path)}
    return {
        "uv_lock_sha256": file_hash(root / "uv.lock"),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "torch_version": str(torch.__version__),
        "torch_cuda_runtime": torch.version.cuda,
        "gpu_driver_query": gpu.stdout.strip(),
        "gpu_name": torch.cuda.get_device_name(0),
        "native_library_path": str(library),
        "native_library_sha256": file_hash(library),
        "native_abi_version": NATIVE_ABI_VERSION,
        "native_python_abi_layout_sha256": file_hash(
            root / "deepxtb" / "native_abi.py"
        ),
        "native_header_path": str(header),
        "native_header_sha256": file_hash(header),
        "native_header_source_commit": source_commit,
        "native_dynamic_providers": linked.stdout.strip(),
        "native_provider_files": providers,
        "cpu_isa_env": os.environ.get("XTBLOOM_CPU_ISA"),
        "blas_threads_env": {
            name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            )
        },
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "hostname": platform.node(),
        "slurm": {name: os.environ.get(name) for name in (
            "SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
            "SLURM_JOB_GPUS", "SLURM_TIMELIMIT",
        )},
    }


def run_paired_evaluation(
    geometry_manifest: str | Path,
    label_manifest: str | Path,
    bundle_manifest: str | Path,
    library_path: str | Path,
    native_header: str | Path,
    output: str | Path,
    *,
    code_commit: str,
) -> dict:
    """Run fixed 8-frame/30-pair protocol; preserve failures and raw attempts."""

    _require_clean_source(code_commit)
    start_wall = datetime.now(timezone.utc).isoformat()
    load_start = time.perf_counter_ns()
    dataset = load_supervised_states(geometry_manifest, label_manifest)
    frames = dataset.partitions["test"]
    if (
        len(dataset.splits["test"]) != 8 or len(frames) != 8
        or len({item.frame.group_id for item in frames}) != 2
        or set(dataset.splits["test"]) != set(_TEST_IDS)
        or {item.frame.frame_id for item in frames} != set(_TEST_IDS)
        or {item.frame.group_id for item in frames} != {"cco", "cc#n"}
        or {record.frame.group_id for partition in ("train", "validation")
            for record in dataset.partitions[partition]} & {"cco", "cc#n"}
    ):
        raise ValueError("v1 paired evaluation requires the frozen eight test frames")
    bundle = load_initial_state_bundle(bundle_manifest, device="cuda:0")
    parameter = next(bundle.model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype != torch.float64:
        raise ValueError("paired profile requires actual CUDA FP64 NN")
    identity = bundle.manifest["training_identity"]
    if (
        identity["geometry_identity"] != dataset.geometry_identity
        or identity["label_manifest_sha256"] != dataset.label_manifest_sha256
        or identity["split_sha256"] != canonical_hash(dataset.splits)
        or identity["label_provenance"] != dataset.provenance
    ):
        raise ValueError("predictor lineage does not match evaluation cohort")
    bundle_source = Path(bundle_manifest)
    if bundle_source.is_dir():
        bundle_source = bundle_source / "manifest.json"
    library_sha = file_hash(library_path)
    if identity["label_provenance"]["library_sha256"] != library_sha:
        raise ValueError("native library differs from training label provenance")
    execution = _run_identity(library_path, native_header)
    if execution["native_header_source_commit"] != identity[
        "label_provenance"
    ]["native_source_commit"]:
        raise ValueError("native header source differs from label provenance")
    bridge = NativeSCCBridge(
        DeepXTBDPA4Model(19, 2, hidden_dim=8).double(),
        library_path=library_path, native_backend="cpu", cpu_threads=1,
        electronic_temperature=0.0, max_scc_iterations=500,
        charge_tolerance=1e-10, energy_tolerance=1e-12,
        projection_mode="native-shell",
    )
    if bridge.calculation_settings.as_dict() != identity["label_provenance"][
        "scc_settings"
    ]:
        bridge.close()
        raise ValueError("native SCC settings differ from label provenance")
    load_seconds = (time.perf_counter_ns() - load_start) / 1e9
    schedule = _schedule(frames)
    oracle_frames = []
    seen_groups = set()
    for item in frames:
        if item.frame.group_id not in seen_groups:
            oracle_frames.append(item)
            seen_groups.add(item.frame.group_id)
    protocol = {
        "format": "deepxtb.initial_state_paired_protocol", "version": 1,
        "code_commit": code_commit,
        "bundle_manifest_sha256": file_hash(bundle_source),
        "geometry_manifest_sha256": file_hash(geometry_manifest),
        "label_manifest_sha256": file_hash(label_manifest),
        "split_ids": dataset.splits,
        "training_identity": identity,
        "test_frames": [
            {"frame_id": item.frame.frame_id, "group_id": item.frame.group_id,
             "structure_sha256": structure_hash(item.frame)} for item in frames
        ],
        "native_library_sha256": library_sha,
        "native_source_commit": identity["label_provenance"]["native_source_commit"],
        "execution": execution,
        "scc_settings": bridge.calculation_settings.as_dict(),
        "request_forces": False,
        "tolerances": {"energy_abs_hartree": _ENERGY_ATOL,
                       "state_component_abs": _STATE_ATOL, "relative": 0},
        "timing": {
            "clock": "perf_counter_ns", "cuda_sync_before_each_attempt": True,
            "cuda_sync_after_prediction": True,
            "warmups_per_arm_per_frame": _WARMUPS,
            "measured_pairs_per_frame": _REPEATS,
            "model_load_excluded": True,
            "features_prediction_transfer_and_native_included": True,
            "native_context_destruction_included": True,
        },
        "schedule": schedule,
        "oracle_frames": [item.frame.frame_id for item in oracle_frames],
        "oracle_timing": "diagnostic_only_excluded_from_performance",
        "command": sys.argv,
    }
    protocol_sha = canonical_hash(protocol)
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    (target / "protocol.json").write_text(
        json.dumps(protocol, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    attempts = []
    pairs = []
    runner_error = None
    frame_by_id = {item.frame.frame_id: item for item in frames}
    try:
        with (target / "attempts.jsonl").open("w", encoding="utf-8") as stream:
            for scheduled in schedule:
                item = frame_by_id[scheduled["frame_id"]]
                pair_rows = {}
                for order, route in enumerate(scheduled["routes"]):
                    row = _attempt(
                        item, bridge, bundle.model, route=route,
                        phase=scheduled["phase"], repeat=scheduled["repeat"],
                        order=order, attempt_id=f"a{len(attempts):06d}",
                        protocol_sha256=protocol_sha,
                    )
                    attempts.append(row)
                    pair_rows[route] = row
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                try:
                    pair = _compare(
                        pair_rows["default"], pair_rows["learned"],
                        item.state.shell_count,
                    )
                except Exception as error:
                    pair = {
                        "frame_id": item.frame.frame_id,
                        "group_id": item.frame.group_id,
                        "phase": scheduled["phase"],
                        "repeat": scheduled["repeat"],
                        "default_attempt_id": pair_rows["default"]["attempt_id"],
                        "learned_attempt_id": pair_rows["learned"]["attempt_id"],
                        "comparison_status": "FAIL",
                        "reason": f"comparison error: {type(error).__name__}: {error}",
                    }
                    runner_error = pair["reason"]
                pairs.append(pair)
            for item in oracle_frames:
                generated = _attempt(
                    item, bridge, bundle.model, route="oracle_generation",
                    phase="oracle", repeat=0, order=0,
                    attempt_id=f"a{len(attempts):06d}",
                    protocol_sha256=protocol_sha,
                )
                stream.write(json.dumps(generated, allow_nan=False) + "\n")
                stream.flush()
                attempts.append(generated)
                if generated["attempt_status"] == "PASS":
                    converged = GFN2SCCState(
                        item.frame.as_structure_input(),
                        np.asarray(generated["final_state"], dtype=np.float64),
                    )
                    replay = _attempt(
                        item, bridge, bundle.model, route="oracle_replay",
                        phase="oracle", repeat=0, order=1,
                        attempt_id=f"a{len(attempts):06d}",
                        protocol_sha256=protocol_sha,
                        initial_override=converged,
                        parent_attempt_id=generated["attempt_id"],
                    )
                else:
                    replay = {
                        **generated,
                        "attempt_id": f"a{len(attempts):06d}",
                        "parent_attempt_id": generated["attempt_id"],
                        "route": "oracle_replay", "order": 1,
                        "initial_state_source": "oracle_replay",
                        "initial_state_sha256": None,
                        "attempt_status": "NOT_RUN", "failure_stage": "prerequisite",
                        "reason": "oracle generation failed", "scc_attempts": 0,
                        "native_status": None, "scc_converged": False,
                        "scc_iterations": None, "first_residual_rms": None,
                        "energy_hartree": None, "final_state": None,
                        "wall_ns": None,
                    }
                stream.write(json.dumps(replay, allow_nan=False) + "\n")
                stream.flush()
                attempts.append(replay)
    except Exception as error:
        runner_error = f"{type(error).__name__}: {error}"
        # A runner failure must retain every scheduled attempt in the record.
        for scheduled in schedule:
            item = frame_by_id[scheduled["frame_id"]]
            existing = {
                (row["phase"], row["frame_id"], row["repeat"], row["route"])
                for row in attempts
            }
            for order, route in enumerate(scheduled["routes"]):
                key = (scheduled["phase"], scheduled["frame_id"],
                       scheduled["repeat"], route)
                if key not in existing:
                    attempts.append(_not_run(
                        item, route=route, phase=scheduled["phase"],
                        repeat=scheduled["repeat"], order=order,
                        attempt_id=f"a{len(attempts):06d}",
                        protocol_sha256=protocol_sha, reason=runner_error,
                    ))
            pair_key = (scheduled["phase"], scheduled["frame_id"],
                        scheduled["repeat"])
            if pair_key not in {
                (row["phase"], row["frame_id"], row["repeat"]) for row in pairs
            }:
                rows = [row for row in attempts if
                        (row["phase"], row["frame_id"], row["repeat"]) == pair_key]
                by_route = {row["route"]: row for row in rows}
                pairs.append(_compare(
                    by_route["default"], by_route["learned"],
                    item.state.shell_count,
                ))
        (target / "attempts.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in attempts),
            encoding="utf-8",
        )
    finally:
        bridge.close()
    with (target / "pairs.jsonl").open("w", encoding="utf-8") as stream:
        for row in pairs:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    report = {
        "format": "deepxtb.initial_state_paired_raw", "version": 1,
        "status": "FAIL" if runner_error else "COMPLETE",
        "exit_status": 1 if runner_error else 0,
        "runner_error": runner_error,
        "protocol_sha256": protocol_sha,
        "code_commit": code_commit, "started_utc": start_wall,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_count": os.cpu_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "model_and_bridge_load_seconds": load_seconds,
        "attempts_sha256": file_hash(target / "attempts.jsonl"),
        "pairs_sha256": file_hash(target / "pairs.jsonl"),
        "oracle_attempts": [
            {"attempt_id": row["attempt_id"], "frame_id": row["frame_id"],
             "route": row["route"], "status": row["attempt_status"]}
            for row in attempts if row["phase"] == "oracle"
        ],
        "summary": _summary(pairs, attempts),
    }
    (target / "run.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry_manifest", type=Path)
    parser.add_argument("label_manifest", type=Path)
    parser.add_argument("bundle_manifest", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--native-header", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    result = run_paired_evaluation(
        args.geometry_manifest, args.label_manifest, args.bundle_manifest,
        args.library, args.native_header, args.output, code_commit=args.code_commit,
    )
    print(json.dumps(result["summary"], sort_keys=True))
    return result["exit_status"]


if __name__ == "__main__":
    raise SystemExit(main())
