"""Paired CPU/CUDA GFN2 state-I/O timing for the frozen Issue #143 cohort."""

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

from deepxtb.initial_state_bundle import load_initial_state_bundle
from deepxtb.initial_state_model import index_supervised_states
from deepxtb.initial_state_pair import _compare
from deepxtb.initial_state_train import _require_clean_source
from deepxtb.model import DeepXTBDPA4Model
from deepxtb.native_bridge import NativeSCCBridge
from deepxtb.prediction import canonical_hash, file_hash, structure_hash

ROUTES = (
    "cpu_default",
    "cpu_precomputed",
    "cpu_online",
    "cuda_default",
    "cuda_precomputed",
    "cuda_online",
)
ENERGY_ATOL = 1.0e-9
STATE_ATOL = 1.0e-8


def _stats(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "median_ms": None, "p05_ms": None, "p95_ms": None}
    ms = np.asarray(values, dtype=np.float64) / 1.0e6
    return {
        "count": len(ms),
        "median_ms": float(np.median(ms)),
        "p05_ms": float(np.quantile(ms, 0.05)),
        "p95_ms": float(np.quantile(ms, 0.95)),
    }


def _attempt(
    item,
    structure,
    route,
    model,
    bridges,
    precomputed,
    *,
    phase,
    repeat,
    order,
    protocol_sha,
):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    native_start = None
    stage = "prediction"
    initial = None
    result = None
    try:
        if route.endswith("_precomputed"):
            initial = precomputed[item.frame.frame_id]
        elif route.endswith("_online"):
            initial = model.predict(structure)
            torch.cuda.synchronize()
        elif route.endswith("_oracle"):
            initial = item.state
        native_start = time.perf_counter_ns()
        stage = "native"
        backend = route.split("_", 1)[0]
        result = bridges[backend].gfn2_scc_state_singlepoint(
            structure, initial_state=initial, request_forces=False
        )
        end = time.perf_counter_ns()
        status = "PASS"
        reason = None
    except Exception as error:
        end = time.perf_counter_ns()
        status = "FAIL"
        reason = f"{type(error).__name__}: {error}"
    return {
        "attempt_id": f"{phase}:{item.frame.frame_id}:{repeat}:{route}",
        "protocol_sha256": protocol_sha,
        "phase": phase,
        "repeat": repeat,
        "order": order,
        "route": route,
        "profile": f"cuda_fp64_nn_{route.split('_', 1)[0]}_fp64_scc",
        "frame_id": item.frame.frame_id,
        "group_id": item.frame.group_id,
        "structure_sha256": structure_hash(item.frame),
        "natom": int(structure.atomic_numbers.size),
        "charge": structure.charge,
        "multiplicity": structure.multiplicity,
        "initial_state_sha256": None if initial is None else initial.state_sha256,
        "prediction_ns": None if native_start is None else native_start - start,
        "native_ns": None if result is None else end - native_start,
        "wall_ns": end - start,
        "attempt_status": status,
        "failure_stage": stage if reason else None,
        "reason": reason,
        "native_status": None
        if result is None
        else result.result.metadata["scc_status"],
        "scc_converged": False
        if result is None
        else result.result.metadata["scc_converged"],
        "scc_iterations": None
        if result is None
        else result.result.metadata["scc_iterations"],
        "first_residual_rms": None if result is None else result.first_residual_rms,
        "energy_hartree": None if result is None else result.result.energy,
        "final_state": None if result is None else result.state.values.tolist(),
        "final_state_version": None if result is None else result.state.state_version,
        "state_validation": "PASS" if result is not None else "UNAVAILABLE",
    }


def _cross_backend(first: dict, second: dict) -> dict:
    record = {
        "frame_id": first["frame_id"],
        "repeat": first["repeat"],
        "phase": first["phase"],
        "cpu_attempt_id": first["attempt_id"],
        "cuda_attempt_id": second["attempt_id"],
        "status": "UNAVAILABLE",
        "energy_abs_hartree": None,
        "state_max_abs": None,
    }
    if first["attempt_status"] == second["attempt_status"] == "PASS":
        x = np.asarray(first["final_state"], dtype=np.float64)
        y = np.asarray(second["final_state"], dtype=np.float64)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("cross-backend states differ in shape or finiteness")
        record.update(
            {
                "status": (
                    "same_final_state"
                    if abs(first["energy_hartree"] - second["energy_hartree"])
                    <= ENERGY_ATOL
                    and float(np.max(np.abs(x - y))) <= STATE_ATOL
                    else "different_final_state"
                ),
                "energy_abs_hartree": abs(
                    first["energy_hartree"] - second["energy_hartree"]
                ),
                "state_max_abs": float(np.max(np.abs(x - y))),
            }
        )
    return record


def run(args):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("benchmark requires an n4 Slurm GPU allocation")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("benchmark requires one pinned CPU core")
    _require_clean_source(args.code_commit)
    if args.output.exists():
        raise FileExistsError(args.output)
    reference = json.loads(args.reference_protocol.read_text(encoding="utf-8"))
    if reference.get("status") != "diagnostic_only" or len(reference["frames"]) != 11:
        raise ValueError("expected frozen 11-frame Issue #136 protocol")
    for path, key in (
        (args.geometry, "geometry_manifest_sha256"),
        (args.labels, "label_manifest_sha256"),
        (args.bundle, "bundle_manifest_sha256"),
    ):
        if file_hash(path) != reference[key]:
            raise ValueError(f"reference input identity differs: {path}")
    bundle_manifest = json.loads(args.bundle.read_text(encoding="utf-8"))
    training_identity = bundle_manifest["training_identity"]
    label_provenance = training_identity["label_provenance"]
    if (
        reference["code_commit"] != training_identity["code_commit"]
        or reference["header_sha256"] != label_provenance["native_header_sha256"]
        or reference["library_sha256"] != label_provenance["library_sha256"]
        or reference["stage"] != 10250
    ):
        raise ValueError("frozen protocol disagrees with model or label provenance")
    dataset = index_supervised_states(
        args.geometry,
        args.labels,
        expected_library_sha256=reference["library_sha256"],
        expected_source_commit=label_provenance["native_source_commit"],
    )
    by_id = {item.frame.frame_id: item for item in dataset.partitions["test"]}
    frames = tuple(by_id[row["frame_id"]] for row in reference["frames"])
    if [
        (item.frame.frame_id, item.frame.group_id, structure_hash(item.frame))
        for item in frames
    ] != [
        (row["frame_id"], row["group_id"], row["structure_sha256"])
        for row in reference["frames"]
    ]:
        raise ValueError("frozen frames differ")
    bundle = load_initial_state_bundle(args.bundle, device="cuda:0")
    identity = bundle.manifest["training_identity"]
    if (
        identity["geometry_identity"] != dataset.geometry_identity
        or identity["label_manifest_sha256"] != dataset.label_manifest_sha256
        or identity["split_sha256"] != canonical_hash(dataset.splits)
        or identity["label_provenance"] != dataset.provenance
        or identity != training_identity
        or next(bundle.model.parameters()).dtype != torch.float64
        or next(bundle.model.parameters()).device.type != "cuda"
    ):
        raise ValueError("model, split, labels or dtype differ")
    header_root = args.header.resolve(strict=True).parents[2]
    native_commit = subprocess.check_output(
        ["git", "-C", str(header_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if native_commit != args.fork_commit:
        raise ValueError("native header checkout differs from requested fork commit")
    settings = dict(
        library_path=args.library,
        cpu_threads=1,
        electronic_temperature=0.0,
        max_scc_iterations=500,
        charge_tolerance=1.0e-10,
        energy_tolerance=1.0e-12,
        projection_mode="native-shell",
    )
    bridges = {}
    try:
        for backend, kind in (("cpu", "cpu"), ("cuda", "cuda-device")):
            bridges[backend] = NativeSCCBridge(
                DeepXTBDPA4Model(19, 2, hidden_dim=8).double(),
                native_backend=kind,
                **settings,
            )
            if (
                bridges[backend].calculation_settings.as_dict()
                != dataset.provenance["scc_settings"]
            ):
                raise ValueError(f"{backend} SCC settings differ from label provenance")
        structures = {
            item.frame.frame_id: item.frame.as_structure_input() for item in frames
        }
        shell_counts = {item.frame.frame_id: item.state.shell_count for item in frames}
        model = bundle.model.eval()
        precomputed = {}
        for item in frames:
            precomputed[item.frame.frame_id] = model.predict(
                structures[item.frame.frame_id]
            )
        torch.cuda.synchronize()
        schedule = [
            {
                "phase": phase,
                "frame_id": item.frame.frame_id,
                "repeat": repeat,
                "routes": list(
                    ROUTES[(index + repeat) % len(ROUTES) :]
                    + ROUTES[: (index + repeat) % len(ROUTES)]
                ),
            }
            for index, item in enumerate(frames)
            for phase, count in (("warmup", args.warmups), ("measured", args.repeats))
            for repeat in range(count)
        ]
        protocol = {
            "format": "deepxtb.issue143.gpu_scc_benchmark",
            "version": 1,
            "status": "diagnostic_only",
            "command": sys.argv,
            "code_commit": args.code_commit,
            "fork_commit": args.fork_commit,
            "label_fork_commit": label_provenance["native_source_commit"],
            "script_sha256": file_hash(__file__),
            "reference_protocol_sha256": file_hash(args.reference_protocol),
            "geometry_manifest_sha256": file_hash(args.geometry),
            "label_manifest_sha256": file_hash(args.labels),
            "bundle_manifest_sha256": file_hash(args.bundle),
            "library_sha256": file_hash(args.library),
            "header_sha256": file_hash(args.header),
            "uv_lock_sha256": file_hash(
                Path(__file__).resolve().parents[1] / "uv.lock"
            ),
            "model_training_identity": identity,
            "execution": {
                "host": platform.node(),
                "job": os.environ["SLURM_JOB_ID"],
                "gpu": torch.cuda.get_device_name(0),
                "gpu_driver_query": subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,uuid,driver_version",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip(),
                "python": sys.version,
                "torch": torch.__version__,
                "torch_cuda_runtime": torch.version.cuda,
                "numpy": np.__version__,
                "native_dynamic_providers": subprocess.check_output(
                    ["ldd", str(args.library)], text=True
                ),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "cpu_isa": os.environ.get("XTBLOOM_CPU_ISA"),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "blas_threads": {
                    key: os.environ.get(key)
                    for key in (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                },
            },
            "scc_settings": bridges["cpu"].calculation_settings.as_dict(),
            "model_precomputed_state_sha256": {
                frame_id: state.state_sha256 for frame_id, state in precomputed.items()
            },
            "tolerances": {
                "energy_abs_hartree": ENERGY_ATOL,
                "reduced_state_abs": STATE_ATOL,
                "relative": 0,
            },
            "timing": {
                "clock": "perf_counter_ns",
                "cuda_sync_before_attempt": True,
                "model_load_and_precomputation_excluded": True,
                "online_includes_prediction_and_transfer": True,
                "native_includes_fresh_context_and_owned_results": True,
                "disk_output_excluded": True,
            },
            "schedule": schedule,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        protocol_sha = canonical_hash(protocol)
        attempts = []
        comparisons = []
        cross_backend = []
        timing_pairs = []
        for scheduled in schedule:
            item = by_id[scheduled["frame_id"]]
            structure = structures[item.frame.frame_id]
            rows = {}
            for order, route in enumerate(scheduled["routes"]):
                row = _attempt(
                    item,
                    structure,
                    route,
                    model,
                    bridges,
                    precomputed,
                    phase=scheduled["phase"],
                    repeat=scheduled["repeat"],
                    order=order,
                    protocol_sha=protocol_sha,
                )
                rows[route] = row
                attempts.append(row)
            shell_count = shell_counts[item.frame.frame_id]
            for backend in ("cpu", "cuda"):
                for kind in ("precomputed", "online"):
                    pair = _compare(
                        rows[f"{backend}_default"],
                        rows[f"{backend}_{kind}"],
                        shell_count,
                    )
                    pair["route"] = f"{backend}_{kind}"
                    comparisons.append(pair)
            for kind in ("default", "online"):
                cross_backend.append(
                    _cross_backend(rows[f"cpu_{kind}"], rows[f"cuda_{kind}"])
                )
            for first_route, second_route in (
                ("cpu_default", "cuda_default"),
                ("cpu_online", "cuda_online"),
                ("cuda_default", "cuda_online"),
                ("cpu_default", "cpu_online"),
            ):
                first = rows[first_route]
                second = rows[second_route]
                both_pass = (
                    first["attempt_status"] == second["attempt_status"] == "PASS"
                )
                timing_pairs.append(
                    {
                        "frame_id": item.frame.frame_id,
                        "phase": scheduled["phase"],
                        "repeat": scheduled["repeat"],
                        "first_route": first_route,
                        "second_route": second_route,
                        "first_attempt_id": first["attempt_id"],
                        "second_attempt_id": second["attempt_id"],
                        "status": "MEASURED" if both_pass else "UNAVAILABLE",
                        "second_minus_first_ns": (
                            second["wall_ns"] - first["wall_ns"] if both_pass else None
                        ),
                    }
                )
        oracle_attempts = []
        oracle_comparisons = []
        for item in frames:
            frame_id = item.frame.frame_id
            defaults = {
                backend: next(
                    row
                    for row in attempts
                    if row["phase"] == "measured"
                    and row["frame_id"] == frame_id
                    and row["route"] == f"{backend}_default"
                )
                for backend in ("cpu", "cuda")
            }
            for backend in ("cpu", "cuda"):
                oracle = _attempt(
                    item,
                    structures[frame_id],
                    f"{backend}_oracle",
                    model,
                    bridges,
                    precomputed,
                    phase="validation",
                    repeat=0,
                    order=0,
                    protocol_sha=protocol_sha,
                )
                oracle_attempts.append(oracle)
                oracle_comparisons.append(
                    _compare(defaults[backend], oracle, shell_counts[frame_id])
                )
            cross_backend.append(
                _cross_backend(oracle_attempts[-2], oracle_attempts[-1])
            )
        measured = [row for row in attempts if row["phase"] == "measured"]
        summary = {
            "protocol_sha256": protocol_sha,
            "acceptance_status": (
                "PASS"
                if all(row["attempt_status"] == "PASS" for row in measured)
                and all(
                    row["comparison_status"] == "same_final_state"
                    for row in comparisons
                    if row["phase"] == "measured"
                )
                and all(
                    row["comparison_status"] == "same_final_state"
                    for row in oracle_comparisons
                )
                and all(
                    row["status"] == "same_final_state"
                    for row in cross_backend
                    if row["phase"] in {"measured", "validation"}
                )
                else "FAIL"
            ),
            "routes": {
                route: {
                    "attempts": len([r for r in measured if r["route"] == route]),
                    "passed": len(
                        [
                            r
                            for r in measured
                            if r["route"] == route and r["attempt_status"] == "PASS"
                        ]
                    ),
                    "wall": _stats(
                        [
                            r["wall_ns"]
                            for r in measured
                            if r["route"] == route and r["attempt_status"] == "PASS"
                        ]
                    ),
                    "native": _stats(
                        [
                            r["native_ns"]
                            for r in measured
                            if r["route"] == route and r["attempt_status"] == "PASS"
                        ]
                    ),
                    "prediction": _stats(
                        [
                            r["prediction_ns"]
                            for r in measured
                            if r["route"] == route
                            and r["attempt_status"] == "PASS"
                            and route.endswith("_online")
                        ]
                    ),
                }
                for route in ROUTES
            },
            "same_backend": {
                route: {
                    "pairs": len(
                        [
                            c
                            for c in comparisons
                            if c["phase"] == "measured" and c["route"] == route
                        ]
                    ),
                    "same_final_state": len(
                        [
                            c
                            for c in comparisons
                            if c["phase"] == "measured"
                            and c["route"] == route
                            and c["comparison_status"] == "same_final_state"
                        ]
                    ),
                }
                for route in (
                    "cpu_precomputed",
                    "cpu_online",
                    "cuda_precomputed",
                    "cuda_online",
                )
            },
            "cross_backend": {
                "measured": len(
                    [
                        c
                        for c in cross_backend
                        if c["phase"] == "measured"
                        and c["status"] in {"same_final_state", "different_final_state"}
                    ]
                ),
                "same_final_state": sum(
                    c["phase"] == "measured" and c["status"] == "same_final_state"
                    for c in cross_backend
                ),
                "max_energy_abs_hartree": max(
                    (
                        c["energy_abs_hartree"]
                        for c in cross_backend
                        if c["phase"] == "measured"
                        and c["status"] in {"same_final_state", "different_final_state"}
                    ),
                    default=None,
                ),
                "max_state_abs": max(
                    (
                        c["state_max_abs"]
                        for c in cross_backend
                        if c["phase"] == "measured"
                        and c["status"] in {"same_final_state", "different_final_state"}
                    ),
                    default=None,
                ),
            },
            "oracle_validation": {
                "attempts": len(oracle_attempts),
                "passed": sum(
                    row["attempt_status"] == "PASS" for row in oracle_attempts
                ),
                "same_backend_final_state": sum(
                    row["comparison_status"] == "same_final_state"
                    for row in oracle_comparisons
                ),
                "cross_backend_same_final_state": sum(
                    row["phase"] == "validation"
                    and row["status"] == "same_final_state"
                    for row in cross_backend
                ),
            },
            "paired_timing": {
                f"{first}_to_{second}": {
                    "count": len(values),
                    "median_second_minus_first_ms": (
                        float(np.median(values) / 1.0e6) if values else None
                    ),
                    "second_faster": sum(value < 0 for value in values),
                }
                for first, second in (
                    ("cpu_default", "cuda_default"),
                    ("cpu_online", "cuda_online"),
                    ("cuda_default", "cuda_online"),
                    ("cpu_default", "cpu_online"),
                )
                for values in [
                    [
                        row["second_minus_first_ns"]
                        for row in timing_pairs
                        if row["phase"] == "measured"
                        and row["first_route"] == first
                        and row["second_route"] == second
                        and row["status"] == "MEASURED"
                    ]
                ]
            },
        }
        args.output.mkdir(parents=True)
        (args.output / "protocol.json").write_text(
            json.dumps(protocol, indent=2) + "\n"
        )
        for filename, rows in (
            ("attempts.jsonl", attempts),
            ("comparisons.jsonl", comparisons),
            ("oracle_attempts.jsonl", oracle_attempts),
            ("oracle_comparisons.jsonl", oracle_comparisons),
            ("cross_backend.jsonl", cross_backend),
            ("paired_timings.jsonl", timing_pairs),
        ):
            with (args.output / filename).open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if summary["acceptance_status"] != "PASS":
            raise RuntimeError(
                "paired CUDA/CPU SCC benchmark failed strict same-state gates"
            )
        return summary
    finally:
        for bridge in bridges.values():
            bridge.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "reference-protocol",
        "geometry",
        "labels",
        "bundle",
        "library",
        "header",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--fork-commit", required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1:
        parser.error("warmups and repeats must be positive")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
