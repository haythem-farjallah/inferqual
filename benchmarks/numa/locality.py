"""NUMA locality experimental protocol: local vs remote memory placement, bandwidth, and latency.

Protocol rules (SPEC.md):
- Discover actual NUMA node/CPU topology and allowed affinity; never run unpermitted allocations.
- Require >= 2 accessible NUMA nodes; otherwise emit explicit NOT_RUN (never fabricate numbers).
- Distinguish physical NUMA validation from virtual NUMA (e.g. QEMU/KVM) functionality tests.
- Verify memory placement via /proc/<pid>/numa_maps (and numastat if available).
- Separately capture /sys/devices/system/node/node*/vmstat deltas (numa_hit/numa_miss) as
  allocation fallback metrics; do NOT treat numa_miss as remote memory-access counts.
- Never apply global sysctl changes or risk host memory exhaustion.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.discovery import (
    discover_environment,
    parse_node_vmstat_numa,
)
from benchmarks.metrics import aggregate_trials, summarize_latencies
from benchmarks.schema import (
    SCHEMA_VERSION,
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    build_not_run_report,
    build_provenance,
    strict_v1_metrics,
    unsupported_telemetry,
)
from benchmarks.workloads import (
    WorkloadSpec,
    build_deterministic_parameters_numpy,
    compute_cpu_reference_numpy,
    verify_numerical_correctness,
)

MAX_SAFE_BUFFER_MIB = 256
_NUMA_NODE_PAGE_RE = re.compile(r"\bN(\d+)=(\d+)\b")


def parse_numa_maps(numa_maps_text: str, anon_only: bool = True) -> dict[str, Any]:
    """Parse /proc/<pid>/numa_maps to summarize resident page counts per NUMA node."""
    pages_by_node: dict[int, int] = {}
    matched_mappings = 0
    for line in numa_maps_text.splitlines():
        if anon_only and " anon=" not in f" {line} ":
            continue
        matches = _NUMA_NODE_PAGE_RE.findall(line)
        if not matches:
            continue
        matched_mappings += 1
        for node_s, pages_s in matches:
            nid = int(node_s)
            pages_by_node[nid] = pages_by_node.get(nid, 0) + int(pages_s)

    total_pages = sum(pages_by_node.values())
    node_shares = {
        str(nid): round(cnt / total_pages, 4) if total_pages > 0 else 0.0
        for nid, cnt in sorted(pages_by_node.items())
    }
    return {
        "supported": True,
        "anon_only": anon_only,
        "matched_mappings": matched_mappings,
        "total_resident_pages": total_pages,
        "pages_by_node": {str(k): v for k, v in sorted(pages_by_node.items())},
        "page_share_by_node": node_shares,
    }


def snapshot_node_vmstat(root: Path = Path("/"), node_ids: list[int] | None = None) -> dict[str, dict[str, int]]:
    """Read /sys/devices/system/node/nodeX/vmstat NUMA allocation counters."""
    node_root = root / "sys/devices/system/node"
    result: dict[str, dict[str, int]] = {}
    if not node_root.is_dir():
        return result
    targets = (
        [node_root / f"node{nid}" for nid in node_ids]
        if node_ids is not None
        else sorted(node_root.glob("node[0-9]*"))
    )
    for ndir in targets:
        vmstat_path = ndir / "vmstat"
        if not vmstat_path.is_file():
            continue
        try:
            text = vmstat_path.read_text(encoding="utf-8", errors="replace")
            result[ndir.name] = parse_node_vmstat_numa(text)
        except OSError:
            continue
    return result


def compute_vmstat_deltas(
    before: dict[str, dict[str, int]],
    after: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Compute per-node vmstat counter deltas between before and after snapshots."""
    deltas: dict[str, dict[str, int]] = {}
    for node_name, after_vals in sorted(after.items()):
        before_vals = before.get(node_name, {})
        node_delta: dict[str, int] = {}
        for k, v in after_vals.items():
            if k in before_vals:
                node_delta[k] = v - before_vals[k]
        deltas[node_name] = node_delta
    return deltas


def _safe_buffer_mib(requested_mib: int, numa_info: dict[str, Any], target_nodes: list[int]) -> int:
    """Cap memory bandwidth test buffer so it never risks host memory exhaustion."""
    cap = min(max(4, requested_mib), MAX_SAFE_BUFFER_MIB)
    nodes_by_id = {n["node_id"]: n for n in numa_info.get("nodes", [])}
    free_values = []
    for nid in target_nodes:
        mem = nodes_by_id.get(nid, {}).get("memory_mib", {})
        free_mib = mem.get("free_mib")
        if isinstance(free_mib, (int, float)) and free_mib > 0:
            free_values.append(free_mib)
    if free_values:
        dynamic_cap = max(4, int(min(free_values) * 0.05))
        cap = min(cap, dynamic_cap)
    return cap


def _run_worker_once(
    *,
    buffer_mib: int,
    stream_passes: int,
    spec: WorkloadSpec,
    iterations: int,
    warmup: int,
    threads: int,
) -> dict[str, Any]:
    """Execute inside a NUMA-pinned subprocess to measure bandwidth, latency, and page placement."""
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    num_floats = max(1024, (buffer_mib * 1024 * 1024) // 4)
    a = np.ones(num_floats, dtype=np.float32)
    b = np.full(num_floats, 2.0, dtype=np.float32)
    c = np.empty(num_floats, dtype=np.float32)
    c.fill(0.0)
    triad_bytes = float(3 * num_floats * 4)

    np.multiply(b, 3.0, out=c)
    np.add(c, a, out=c)

    bw_durations_s: list[float] = []
    for _ in range(stream_passes):
        t0 = time.perf_counter_ns()
        np.multiply(b, 3.0, out=c)
        np.add(c, a, out=c)
        bw_durations_s.append((time.perf_counter_ns() - t0) / 1e9)

    med_s = statistics.median(bw_durations_s)
    triad_gbps = (triad_bytes / 1e9) / med_s if med_s > 0 else 0.0

    params_np = build_deterministic_parameters_numpy(spec)
    ref_output = compute_cpu_reference_numpy(spec, params_np)
    t_params = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in params_np.items()}

    from benchmarks.workloads import run_torch_workload_once

    with torch.inference_mode():
        t_c0 = time.perf_counter_ns()
        y = run_torch_workload_once(torch, spec, t_params)
        first_call_init_ms = (time.perf_counter_ns() - t_c0) / 1e6

        rem_warm = max(0, warmup - 1)
        t_w0 = time.perf_counter_ns()
        for _ in range(rem_warm):
            y = run_torch_workload_once(torch, spec, t_params)
        warm_ms = (time.perf_counter_ns() - t_w0) / 1e6

        durations_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            y = run_torch_workload_once(torch, spec, t_params)
            durations_ms.append((time.perf_counter_ns() - t0) / 1e6)

    y_np = y.detach().cpu().numpy().astype(np.float32, copy=False)
    corr = verify_numerical_correctness(y_np, ref_output, dtype=spec.dtype)
    lat_summary = summarize_latencies(
        durations_ms,
        batch_size=spec.batch,
        flops_per_iter=spec.flops_per_iteration,
        seq_len=spec.seq_len if spec.kind == "transformer" else None,
        workload_kind=spec.kind,
    )

    numa_maps_path = Path("/proc/self/numa_maps")
    if numa_maps_path.is_file():
        placement = parse_numa_maps(numa_maps_path.read_text(encoding="utf-8", errors="replace"), anon_only=True)
    else:
        placement = unsupported_telemetry("/proc/self/numa_maps not available")

    _ = float(c[0])

    return {
        "pid": os.getpid(),
        "bandwidth": {
            "operation": "stream_triad_fp32",
            "buffer_mib_per_array": buffer_mib,
            "working_set_mib": buffer_mib * 3,
            "passes": stream_passes,
            "median_ms": round(med_s * 1000.0, 4),
            "bandwidth_gbps": round(triad_gbps, 3),
        },
        "metrics": lat_summary,
        "startup_overhead": {
            "compilation_ms": None,
            "compilation_applicable": False,
            "first_call_init_ms": first_call_init_ms,
            "warmup_iterations": rem_warm,
            "warmup_total_ms": warm_ms,
            "measurement_method": "perf_counter_ns inside numactl-pinned process",
        },
        "placement_numa_maps": placement,
        "correctness": corr,
    }


def _invoke_pinned_worker(
    *,
    numactl_path: str,
    cpu_node: int,
    mem_node: int,
    buffer_mib: int,
    stream_passes: int,
    spec: WorkloadSpec,
    iterations: int,
    warmup: int,
    threads: int,
    timeout_s: int = 120,
) -> dict[str, Any]:
    cmd = [
        numactl_path,
        f"--cpunodebind={cpu_node}",
        f"--membind={mem_node}",
        sys.executable,
        "-m",
        "benchmarks.numa.locality",
        "--_worker",
        "--buffer-mib",
        str(buffer_mib),
        "--stream-passes",
        str(stream_passes),
        "--workload",
        spec.kind,
        "--batch",
        str(spec.batch),
        "--width",
        str(spec.width),
        "--iterations",
        str(iterations),
        "--warmup",
        str(warmup),
        "--threads",
        str(threads),
        "--seed",
        str(spec.seed),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"numactl pinned worker (cpu={cpu_node}, mem={mem_node}) failed with rc={proc.returncode}: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return json.loads(proc.stdout)


def run_numa_locality_experiment(
    *,
    spec: WorkloadSpec | None = None,
    trials: int = 5,
    iterations: int = 100,
    warmup: int = 20,
    threads: int = 2,
    buffer_mib: int = 64,
    stream_passes: int = 5,
    cpu_node: int | None = None,
    remote_mem_node: int | None = None,
    root: Path = Path("/"),
    environment: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run local vs remote NUMA locality experiment if >= 2 accessible NUMA nodes exist."""
    env = environment if environment is not None else discover_environment(root)
    prov = provenance if provenance is not None else build_provenance()
    wspec = spec or WorkloadSpec(kind="mlp", batch=32, width=512, dtype="fp32", seed=42)
    numa_info = env.get("numa", {})
    accessible_nodes = list(numa_info.get("accessible_nodes") or [])
    classification = numa_info.get("classification", "single_node")

    evidence_validity = (
        "physical_locality_validation"
        if classification == "physical_numa"
        else "virtual_functionality_test_only"
        if classification == "virtual_numa"
        else "insufficient_numa_topology"
    )

    base_workload = {
        "model": wspec.model_id,
        "batch": wspec.batch,
        "width": wspec.width,
        "threads": threads,
        "device": "cpu-numa",
        "runtime": str(env.get("runtimes", {}).get("torch") or "unavailable"),
        "hardware": str(env.get("cpu", {}).get("model_name") or "unknown"),
        "iterations": iterations,
        "warmup": warmup,
    }
    experiment_meta: dict[str, Any] = {
        "experiment_type": "numa_locality_local_vs_remote",
        "workload_identity": wspec.identity_metadata,
        "numa_classification": classification,
        "evidence_validity": evidence_validity,
        "virtual_numa_disclaimer": (
            "QEMU/KVM virtual NUMA validates placement mechanics and tooling only; "
            "it does NOT prove physical interconnect locality penalties."
            if classification == "virtual_numa"
            else None
        ),
        "vmstat_semantics_note": (
            "node_vmstat numa_hit/numa_miss measure kernel allocation preference/fallback, "
            "NOT remote memory-access counts."
        ),
        "trials_requested": trials,
        "requested_buffer_mib": buffer_mib,
        "stream_passes": stream_passes,
    }

    if len(accessible_nodes) < 2:
        reason = (
            f"Host exposes {len(accessible_nodes)} accessible NUMA node(s) "
            f"(online={numa_info.get('online_nodes')}, mems_allowed={numa_info.get('mems_allowed')}); "
            "at least 2 accessible NUMA nodes are required for local vs remote locality comparison."
        )
        experiment_meta["numa"] = {
            "topology": numa_info,
            "classification": classification,
            "evidence_validity": evidence_validity,
            "vmstat_snapshot": snapshot_node_vmstat(root, accessible_nodes or None),
            "local": None,
            "remote": None,
            "comparison": None,
        }
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=reason,
            provenance=prov,
            experiment=experiment_meta,
        )

    numactl_path = shutil.which("numactl")
    if not numactl_path:
        experiment_meta["numa"] = {"topology": numa_info, "classification": classification}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason="numactl binary not found in PATH; cannot strictly enforce --cpunodebind/--membind.",
            provenance=prov,
            experiment=experiment_meta,
        )

    local_node = accessible_nodes[0] if cpu_node is None else cpu_node
    remote_node = (
        next((n for n in accessible_nodes if n != local_node), accessible_nodes[1])
        if remote_mem_node is None
        else remote_mem_node
    )
    if local_node not in accessible_nodes or remote_node not in accessible_nodes or local_node == remote_node:
        experiment_meta["numa"] = {"topology": numa_info, "classification": classification}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"Invalid NUMA node pair (local={local_node}, remote={remote_node}) for accessible nodes {accessible_nodes}",
            provenance=prov,
            experiment=experiment_meta,
        )

    safe_mib = _safe_buffer_mib(buffer_mib, numa_info, [local_node, remote_node])
    experiment_meta["effective_buffer_mib"] = safe_mib
    experiment_meta["cpu_node"] = local_node
    experiment_meta["local_mem_node"] = local_node
    experiment_meta["remote_mem_node"] = remote_node

    def run_condition(mem_node: int) -> dict[str, Any]:
        vm_before = snapshot_node_vmstat(root, [local_node, remote_node])
        condition_trials: list[dict[str, Any]] = []
        bw_values: list[float] = []
        placements: list[dict[str, Any]] = []
        last_corr: dict[str, Any] = {"checked": False, "passed": None, "finite_outputs": None, "reason": ""}

        for t_idx in range(trials):
            worker_out = _invoke_pinned_worker(
                numactl_path=numactl_path,
                cpu_node=local_node,
                mem_node=mem_node,
                buffer_mib=safe_mib,
                stream_passes=stream_passes,
                spec=wspec,
                iterations=iterations,
                warmup=warmup,
                threads=threads,
            )
            bw_values.append(float(worker_out["bandwidth"]["bandwidth_gbps"]))
            placements.append(worker_out["placement_numa_maps"])
            last_corr = worker_out["correctness"]
            condition_trials.append(
                {
                    "trial_index": t_idx,
                    "metrics": worker_out["metrics"],
                    "startup_overhead": worker_out["startup_overhead"],
                    "bandwidth": worker_out["bandwidth"],
                    "placement_numa_maps": worker_out["placement_numa_maps"],
                    "correctness_passed": last_corr.get("passed"),
                }
            )
        vm_after = snapshot_node_vmstat(root, [local_node, remote_node])
        agg = aggregate_trials(condition_trials)
        return {
            "cpu_node": local_node,
            "mem_node": mem_node,
            "metrics": agg["metrics"],
            "extended_metrics": agg["extended_metrics"],
            "trials_summary": agg["trials_summary"],
            "bandwidth_summary": {
                "median_gbps": round(float(statistics.median(bw_values)), 3),
                "min_gbps": round(float(min(bw_values)), 3),
                "max_gbps": round(float(max(bw_values)), 3),
                "values_gbps": bw_values,
            },
            "placement_verification": placements[-1] if placements else None,
            "allocation_fallback_vmstat_deltas": compute_vmstat_deltas(vm_before, vm_after),
            "correctness": last_corr,
            "trials": condition_trials,
        }

    local_res = run_condition(local_node)
    remote_res = run_condition(remote_node)

    local_p50 = float(local_res["metrics"]["p50_ms"])
    remote_p50 = float(remote_res["metrics"]["p50_ms"])
    local_p95 = float(local_res["metrics"]["p95_ms"])
    remote_p95 = float(remote_res["metrics"]["p95_ms"])
    local_bw = float(local_res["bandwidth_summary"]["median_gbps"])
    remote_bw = float(remote_res["bandwidth_summary"]["median_gbps"])

    comparison = {
        "p50_latency_penalty_percent": round(((remote_p50 - local_p50) / local_p50) * 100.0, 2) if local_p50 > 0 else None,
        "p95_latency_penalty_percent": round(((remote_p95 - local_p95) / local_p95) * 100.0, 2) if local_p95 > 0 else None,
        "bandwidth_change_percent": round(((remote_bw - local_bw) / local_bw) * 100.0, 2) if local_bw > 0 else None,
        "local_bandwidth_gbps": local_bw,
        "remote_bandwidth_gbps": remote_bw,
    }

    both_correct = (
        bool(local_res["correctness"].get("passed"))
        and bool(remote_res["correctness"].get("passed"))
        and local_res["correctness"].get("finite_outputs") is not False
        and remote_res["correctness"].get("finite_outputs") is not False
    )
    status = STATUS_PASS if both_correct else STATUS_FAIL
    status_reason = None if both_correct else "Numerical correctness failed during NUMA experiment"

    experiment_meta["numa"] = {
        "topology": numa_info,
        "classification": classification,
        "evidence_validity": evidence_validity,
        "local": local_res,
        "remote": remote_res,
        "comparison": comparison,
    }

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "workload": base_workload,
        "environment": env,
        "provenance": prov,
        "experiment": experiment_meta,
        "correctness": {
            "checked": True,
            "passed": both_correct,
            "finite_outputs": both_correct,
            "reason": "" if both_correct else "NUMA local or remote correctness check failed",
            "local": local_res["correctness"],
            "remote": remote_res["correctness"],
        },
        "metrics": strict_v1_metrics(local_res["metrics"]) if both_correct else None,
    }
    if status_reason:
        report["status_reason"] = status_reason
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InferQual NUMA locality experiment runner.")
    parser.add_argument("--output", type=Path, help="Output JSON report path.")
    parser.add_argument("--workload", choices=["mlp", "matmul", "transformer"], default="mlp")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer-mib", type=int, default=64)
    parser.add_argument("--stream-passes", type=int, default=5)
    parser.add_argument("--cpu-node", type=int, default=None)
    parser.add_argument("--remote-mem-node", type=int, default=None)
    parser.add_argument("--allow-not-run", action="store_true", help="Exit 0 even when NUMA experiment is NOT_RUN.")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    spec = WorkloadSpec(kind=args.workload, batch=args.batch, width=args.width, dtype="fp32", seed=args.seed)

    if args._worker:
        out = _run_worker_once(
            buffer_mib=args.buffer_mib,
            stream_passes=args.stream_passes,
            spec=spec,
            iterations=args.iterations,
            warmup=args.warmup,
            threads=args.threads,
        )
        print(json.dumps(out, allow_nan=False))
        return 0

    report = run_numa_locality_experiment(
        spec=spec,
        trials=args.trials,
        iterations=args.iterations,
        warmup=args.warmup,
        threads=args.threads,
        buffer_mib=args.buffer_mib,
        stream_passes=args.stream_passes,
        cpu_node=args.cpu_node,
        remote_mem_node=args.remote_mem_node,
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")

    numa_block = report["experiment"]["numa"]
    summary = {
        "status": report["status"],
        "status_reason": report.get("status_reason"),
        "classification": numa_block["classification"],
        "comparison": numa_block.get("comparison"),
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    if report["status"] == STATUS_PASS:
        return 0
    if report["status"] == STATUS_NOT_RUN and args.allow_not_run:
        return 0
    return 2 if report["status"] == STATUS_NOT_RUN else 1


if __name__ == "__main__":
    raise SystemExit(main())
