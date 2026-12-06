"""Four-route, same-allocation timing of the frozen Issue #136 SCC cohort."""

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
from deepxtb.initial_state_pair import _compare, _run_identity
from deepxtb.initial_state_train import _require_clean_source
from deepxtb.model import DeepXTBDPA4Model
from deepxtb.native_bridge import NativeSCCBridge
from deepxtb.prediction import canonical_hash, file_hash, structure_hash

ROUTES = ("default", "precomputed_model", "online_model", "converged_diagnostic")
ENERGY_ATOL = 1e-9
STATE_ATOL = 1e-8


def _distribution(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "median_ms": None, "p05_ms": None,
                "p95_ms": None, "iqr_ms": None}
    milliseconds = np.asarray(values, dtype=np.float64) / 1e6
    return {
        "count": len(values),
        "median_ms": float(np.median(milliseconds)),
        "p05_ms": float(np.quantile(milliseconds, 0.05)),
        "p95_ms": float(np.quantile(milliseconds, 0.95)),
        "iqr_ms": float(np.quantile(milliseconds, 0.75)
                        - np.quantile(milliseconds, 0.25)),
    }


def _measure(item, structure, bridge, model, route, initial, phase, repeat,
             order, protocol_sha, *, cpu_only=False):
    if not cpu_only:
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    prediction_ns = None
    native_ns = None
    online_routes = ("online_model", "cpu_online_model", "cpu_numpy_model")
    stage = "prediction" if route in online_routes else "native"
    result = None
    try:
        if route in online_routes:
            initial = (model.predict_cpu_numpy(structure)
                       if route == "cpu_numpy_model" else model.predict(structure))
            if route == "online_model":
                torch.cuda.synchronize()
            prediction_ns = time.perf_counter_ns() - start
            stage = "native"
        native_start = time.perf_counter_ns()
        result = bridge.gfn2_scc_state_singlepoint(
            structure, initial_state=initial, request_forces=False
        )
        native_end = time.perf_counter_ns()
        native_ns = native_end - native_start
        wall_ns = native_end - start
        status = "PASS"
        failure = None
    except Exception as error:
        wall_ns = time.perf_counter_ns() - start
        status = "FAIL"
        failure = f"{type(error).__name__}: {error}"
    return {
        "attempt_id": f"{phase}:{item.frame.frame_id}:{repeat}:{route}",
        "protocol_sha256": protocol_sha,
        "phase": phase, "repeat": repeat, "order": order,
        "profile": (
            "cpu_fp64_nn_cpu_fp64_scc"
            if cpu_only or route in online_routes[1:]
            else "cuda_fp64_nn_cpu_fp64_scc"
        ),
        "frame_id": item.frame.frame_id, "group_id": item.frame.group_id,
        "structure_sha256": structure_hash(item.frame),
        "natom": int(structure.atomic_numbers.size),
        "charge": structure.charge, "multiplicity": structure.multiplicity,
        "route": route,
        "initial_state_sha256": None if initial is None else initial.state_sha256,
        "prediction_ns": prediction_ns, "native_ns": native_ns,
        "wall_ns": wall_ns,
        "attempt_status": status, "failure_stage": stage if failure else None,
        "reason": failure,
        "native_status": (
            None if result is None else result.result.metadata["scc_status"]
        ),
        "scc_converged": (
            False if result is None else result.result.metadata["scc_converged"]
        ),
        "scc_iterations": (
            None if result is None else result.result.metadata["scc_iterations"]
        ),
        "first_residual_rms": None if result is None else result.first_residual_rms,
        "energy_hartree": None if result is None else result.result.energy,
        "final_state": None if result is None else result.state.values.tolist(),
        "final_state_version": None if result is None else result.state.state_version,
        "state_validation": "PASS" if result is not None else "UNAVAILABLE",
    }


def run(args) -> dict:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("benchmark requires a Slurm compute allocation")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("benchmark requires Slurm and one pinned CPU core")
    _require_clean_source(args.code_commit)
    source = json.loads(args.reference_protocol.read_text(encoding="utf-8"))
    if source.get("status") != "diagnostic_only" or len(source["frames"]) != 11:
        raise ValueError("expected the frozen 11-frame Issue #136 protocol")
    for path, key in ((args.geometry, "geometry_manifest_sha256"),
                      (args.labels, "label_manifest_sha256"),
                      (args.bundle, "bundle_manifest_sha256"),
                      (args.library, "library_sha256"),
                      (args.header, "header_sha256")):
        if file_hash(path) != source[key]:
            raise ValueError(f"reference input identity differs: {path}")
    dataset = index_supervised_states(
        args.geometry, args.labels,
        expected_library_sha256=source["library_sha256"],
        expected_source_commit=args.fork_commit,
    )
    by_id = {item.frame.frame_id: item for item in dataset.partitions["test"]}
    frames = tuple(by_id[row["frame_id"]] for row in source["frames"])
    if [
        (item.frame.frame_id, item.frame.group_id, structure_hash(item.frame))
        for item in frames
    ] != [
        (row["frame_id"], row["group_id"], row["structure_sha256"])
        for row in source["frames"]
    ]:
        raise ValueError("frozen frame IDs, groups or structures changed")
    bundle = load_initial_state_bundle(
        args.bundle, device="cpu" if args.cpu_only else "cuda:0"
    )
    identity = bundle.manifest["training_identity"]
    if (identity["geometry_identity"] != dataset.geometry_identity
            or identity["label_manifest_sha256"] != dataset.label_manifest_sha256
            or identity["split_sha256"] != canonical_hash(dataset.splits)
            or identity["label_provenance"] != dataset.provenance
            or identity["code_commit"] != source["code_commit"]
            or next(bundle.model.parameters()).dtype != torch.float64
            or next(bundle.model.parameters()).device.type
            != ("cpu" if args.cpu_only else "cuda")):
        raise ValueError("model, split, native labels or dtype differ")
    if args.cpu_only:
        source_root = args.header.resolve(strict=True).parents[2]
        source_commit = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
        ).strip()
        execution = {
            "native_header_source_commit": source_commit,
            "native_library_sha256": file_hash(args.library),
            "native_header_sha256": file_hash(args.header),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "hostname": platform.node(),
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "uv_lock_sha256": file_hash(
                Path(__file__).resolve().parents[1] / "uv.lock"
            ),
            "cpu_isa_env": os.environ.get("XTBLOOM_CPU_ISA"),
            "blas_threads_env": {
                name: os.environ.get(name) for name in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"
                )
            },
        }
    else:
        execution = _run_identity(args.library, args.header)
    if (execution["native_header_source_commit"] != args.fork_commit
            or execution["native_library_sha256"] != source["library_sha256"]):
        raise ValueError("fork header or native library differs")
    bridge = NativeSCCBridge(
        DeepXTBDPA4Model(19, 2, hidden_dim=8).double(),
        library_path=args.library, native_backend="cpu", cpu_threads=1,
        electronic_temperature=0.0, max_scc_iterations=500,
        charge_tolerance=1e-10, energy_tolerance=1e-12,
        projection_mode="native-shell",
    )
    if bridge.calculation_settings.as_dict() != dataset.provenance["scc_settings"]:
        bridge.close()
        raise ValueError("SCC settings differ from label provenance")
    model = bundle.model.eval()
    cpu_model = model if args.cpu_only else None
    if not args.cpu_only and (args.include_cpu_online or args.include_cpu_numpy):
        cpu_bundle = load_initial_state_bundle(args.bundle, device="cpu")
        if cpu_bundle.manifest != bundle.manifest:
            raise ValueError("CPU and CUDA bundles differ")
        cpu_model = cpu_bundle.model.eval()
    structures = {
        item.frame.frame_id: item.frame.as_structure_input() for item in frames
    }
    precomputed = {}
    precompute_ns = {}
    for item in frames:
        frame_id = item.frame.frame_id
        if not args.cpu_only:
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        precomputed[frame_id] = model.predict(structures[frame_id])
        if not args.cpu_only:
            torch.cuda.synchronize()
        precompute_ns[frame_id] = time.perf_counter_ns() - start
        if cpu_model is not None and not args.cpu_only:
            cpu_state = cpu_model.predict(structures[frame_id])
            if not np.allclose(cpu_state.values, precomputed[frame_id].values,
                               rtol=0, atol=1e-10):
                raise ValueError("CPU and CUDA FP64 predicted states differ")
            if args.include_cpu_numpy:
                numpy_state = cpu_model.predict_cpu_numpy(structures[frame_id])
                if not np.allclose(numpy_state.values, cpu_state.values,
                                   rtol=0, atol=1e-10):
                    raise ValueError("NumPy and Torch FP64 states differ")
        elif args.cpu_only:
            numpy_state = cpu_model.predict_cpu_numpy(structures[frame_id])
            if not np.allclose(numpy_state.values, precomputed[frame_id].values,
                               rtol=0, atol=1e-10):
                raise ValueError("NumPy and Torch FP64 states differ")
    routes = (("default", "precomputed_model", "converged_diagnostic")
              if args.cpu_only else ROUTES)
    if args.include_cpu_online or args.cpu_only:
        routes += ("cpu_online_model",)
    if args.include_cpu_numpy or args.cpu_only:
        routes += ("cpu_numpy_model",)
    schedule = [
        {"phase": phase, "frame_id": item.frame.frame_id, "repeat": repeat,
         "routes": list(routes[(index + repeat) % len(routes):]
                        + routes[:(index + repeat) % len(routes)])}
        for index, item in enumerate(frames)
        for phase, count in (("warmup", args.warmups), ("measured", args.repeats))
        for repeat in range(count)
    ]
    protocol = {
        "format": "deepxtb.issue136.staged_scc_benchmark", "version": 1,
        "status": "diagnostic_only", "code_commit": args.code_commit,
        "fork_commit": args.fork_commit,
        "reference_protocol_sha256": file_hash(args.reference_protocol),
        "script_sha256": file_hash(__file__),
        "geometry_manifest_sha256": file_hash(args.geometry),
        "label_manifest_sha256": file_hash(args.labels),
        "bundle_manifest_sha256": file_hash(args.bundle),
        "library_sha256": file_hash(args.library),
        "header_sha256": file_hash(args.header),
        "model_training_identity": identity,
        "execution": execution,
        "scc_settings": bridge.calculation_settings.as_dict(),
        "frame_ids": [item.frame.frame_id for item in frames],
        "schedule": schedule,
        "cpu_only": args.cpu_only,
        "cpu_online_diagnostic": cpu_model is not None,
        "cpu_numpy_diagnostic": args.include_cpu_numpy or args.cpu_only,
        "tolerances": {"energy_abs_hartree": ENERGY_ATOL,
                       "state_component_abs": STATE_ATOL, "relative": 0},
        "timing": {
            "clock": "perf_counter_ns",
            "cuda_sync_before_each_attempt": not args.cpu_only,
            "cuda_sync_after_cuda_online_prediction": not args.cpu_only,
            "model_load_and_precomputation_excluded": True,
            "native_ns": (
                "bridge call including Python validation, fresh context and teardown"
            ),
            "prediction_ns": (
                "online predict through state construction; "
                "CUDA route also synchronizes"
            ),
            "wall_ns": "after pre-sync through returned owned native result",
            "converged_route": "diagnostic_only_excluded_from_speedup_claim",
            "request_forces": False,
        },
        "command": sys.argv,
    }
    digest = canonical_hash(protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    rows = []
    comparisons = []
    try:
        with (args.output / "attempts.jsonl").open("w") as stream:
            for scheduled in schedule:
                item = by_id[scheduled["frame_id"]]
                frame_id = item.frame.frame_id
                observed = {}
                for order, route in enumerate(scheduled["routes"]):
                    initial = (
                        None if route in (
                            "default", "online_model", "cpu_online_model",
                            "cpu_numpy_model",
                        )
                        else precomputed[frame_id] if route == "precomputed_model"
                        else item.state
                    )
                    row = _measure(
                        item, structures[frame_id], bridge,
                        cpu_model if route in ("cpu_online_model", "cpu_numpy_model")
                        else model,
                        route, initial,
                        scheduled["phase"], scheduled["repeat"], order, digest,
                        cpu_only=args.cpu_only,
                    )
                    if (route == "online_model" and row["attempt_status"] == "PASS"
                            and row["initial_state_sha256"]
                            != precomputed[frame_id].state_sha256):
                        row["attempt_status"] = "FAIL"
                        row["reason"] = (
                            "online prediction differs from precomputed state"
                        )
                        row["failure_stage"] = "prediction_identity"
                    observed[route] = row
                    rows.append(row)
                    stream.write(
                        json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                    )
                    stream.flush()
                if scheduled["phase"] == "measured":
                    for route in routes[1:]:
                        try:
                            comparison = _compare(
                                {**observed["default"],
                                 "profile": observed[route]["profile"]},
                                observed[route],
                                item.state.shell_count,
                            )
                        except Exception as error:
                            comparison = {"comparison_status": "FAIL",
                                          "reason": f"{type(error).__name__}: {error}"}
                        comparisons.append({"frame_id": frame_id,
                                            "repeat": scheduled["repeat"],
                                            "route": route, **comparison})
    finally:
        bridge.close()
    with (args.output / "comparisons.jsonl").open("w") as stream:
        for row in comparisons:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    measured = [row for row in rows if row["phase"] == "measured"]
    summary = {
        route: {
            "coverage": {
                status: sum(row["attempt_status"] == status for row in selected)
                for status in ("PASS", "FAIL")
            },
            "iterations": sorted({row["scc_iterations"] for row in selected
                                  if row["attempt_status"] == "PASS"}),
            "wall": _distribution([row["wall_ns"] for row in selected]),
            "native": _distribution([row["native_ns"] for row in selected
                                     if row["native_ns"] is not None]),
            "prediction": _distribution([row["prediction_ns"] for row in selected
                                         if row["prediction_ns"] is not None]),
        }
        for route in routes
        for selected in ([row for row in measured if row["route"] == route],)
    }
    by_frame = {
        item.frame.frame_id: {
            route: {
                "wall": _distribution([row["wall_ns"] for row in measured
                                       if row["frame_id"] == item.frame.frame_id
                                       and row["route"] == route]),
                "native": _distribution([row["native_ns"] for row in measured
                                         if row["frame_id"] == item.frame.frame_id
                                         and row["route"] == route
                                         and row["native_ns"] is not None]),
                "iterations": sorted({row["scc_iterations"] for row in measured
                                      if row["frame_id"] == item.frame.frame_id
                                      and row["route"] == route
                                      and row["scc_iterations"] is not None}),
            }
            for route in routes
        }
        for item in frames
    }
    failed = any(row["attempt_status"] != "PASS" for row in rows)
    changed = any(row["comparison_status"] != "same_final_state"
                  for row in comparisons)
    report = {
        "format": protocol["format"], "version": 1,
        "status": "FAIL" if failed or changed else "PASS",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "hostname": platform.node(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": digest,
        "attempts_sha256": file_hash(args.output / "attempts.jsonl"),
        "comparisons_sha256": file_hash(args.output / "comparisons.jsonl"),
        "precomputation_ns_by_frame": precompute_ns,
        "comparison_counts": {
            status: sum(row["comparison_status"] == status for row in comparisons)
            for status in ("same_final_state", "different_final_state", "FAIL")
        },
        "summary": summary, "by_frame": by_frame,
    }
    (args.output / "summary.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_protocol", "geometry", "labels", "bundle",
                 "library", "header", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--fork-commit", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--include-cpu-online", action="store_true")
    parser.add_argument("--include-cpu-numpy", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1:
        parser.error("warmups and repeats must be positive")
    result = run(args)
    print(json.dumps({"status": result["status"],
                      "job_id": result["slurm_job_id"],
                      "summary": result["summary"],
                      "comparison_counts": result["comparison_counts"]},
                     sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
