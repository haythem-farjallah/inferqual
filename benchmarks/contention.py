"""Safe, bounded CPU resource contention and resource-limit A/B experiments.

Measures real host CPU contention or CPU affinity capping across repeated trials
without root privileges, global sysctl changes, or memory exhaustion.
Emits strict v1-compatible standalone baseline and candidate reports for internal/gate.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

from benchmarks.discovery import discover_environment
from benchmarks.metrics import aggregate_trials, summarize_latencies
from benchmarks.schema import (
    SCHEMA_VERSION,
    STATUS_FAIL,
    STATUS_PASS,
    build_provenance,
    strict_v1_metrics,
)
from benchmarks.workloads import (
    WorkloadSpec,
    build_deterministic_parameters_torch,
    compute_cpu_reference_numpy,
    run_torch_workload_once,
    torch_dtype_from_name,
    verify_numerical_correctness,
)


def _cpu_load_worker(stop_event: Any, cpu_ids: list[int], max_seconds: float) -> None:
    """Bounded pure-CPU worker used for controlled noisy-neighbor contention."""
    if hasattr(os, "sched_setaffinity") and cpu_ids:
        try:
            os.sched_setaffinity(0, set(cpu_ids))
        except OSError:
            pass
    deadline = time.monotonic() + max_seconds
    acc = 1.0001
    while not stop_event.is_set() and time.monotonic() < deadline:
        for _ in range(10000):
            acc = (acc * 1.0000003) % 1e6 + 1.0


def _run_cpu_trials(
    *,
    spec: WorkloadSpec,
    iterations: int,
    warmup: int,
    trials: int,
    threads: int,
    pinned_cpus: list[int] | None,
    verify_correctness: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    import torch

    orig_affinity: set[int] | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            orig_affinity = set(os.sched_getaffinity(0))
        except OSError:
            orig_affinity = None

    try:
        if pinned_cpus and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(pinned_cpus))

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        t_dtype = torch_dtype_from_name(torch, spec.dtype)
        cpu_params = build_deterministic_parameters_torch(torch, spec)
        ref_output = None
        if verify_correctness:
            params_np = {k: v.detach().cpu().numpy() for k, v in cpu_params.items()}
            ref_output = compute_cpu_reference_numpy(spec, params_np)

        trial_records: list[dict[str, Any]] = []
        last_corr: dict[str, Any] = {
            "checked": False,
            "passed": None,
            "finite_outputs": None,
            "reason": "",
        }
        outputs_ok = True

        for trial_idx in range(trials):
            params = {k: v.to(dtype=t_dtype) for k, v in cpu_params.items()}
            with torch.inference_mode():
                t_c0 = time.perf_counter_ns()
                y = run_torch_workload_once(torch, spec, params)
                first_call_init_ms = (time.perf_counter_ns() - t_c0) / 1e6

                rem_warm = max(0, warmup - 1)
                t_w0 = time.perf_counter_ns()
                for _ in range(rem_warm):
                    y = run_torch_workload_once(torch, spec, params)
                warm_ms = (time.perf_counter_ns() - t_w0) / 1e6

                durations_ms: list[float] = []
                for _ in range(iterations):
                    t0 = time.perf_counter_ns()
                    y = run_torch_workload_once(torch, spec, params)
                    durations_ms.append((time.perf_counter_ns() - t0) / 1e6)

            y_np = y.detach().to(dtype=torch.float32).numpy()
            if verify_correctness and ref_output is not None:
                corr = verify_numerical_correctness(y_np, ref_output, dtype=spec.dtype)
                trial_ok = bool(corr.get("passed")) and bool(corr.get("finite_outputs"))
            else:
                all_finite = bool(torch.isfinite(y).all().item())
                corr = {
                    "checked": False,
                    "passed": None,
                    "finite_outputs": all_finite,
                    "reason": "" if all_finite else "non-finite CPU output detected",
                }
                trial_ok = all_finite
            last_corr = corr
            outputs_ok = outputs_ok and trial_ok

            metrics = summarize_latencies(
                durations_ms,
                batch_size=spec.batch,
                flops_per_iter=spec.flops_per_iteration,
                seq_len=spec.seq_len if spec.kind == "transformer" else None,
                workload_kind=spec.kind,
            )
            trial_records.append(
                {
                    "trial_index": trial_idx,
                    "metrics": metrics,
                    "startup_overhead": {
                        "compilation_ms": None,
                        "compilation_applicable": False,
                        "compilation_note": "Eager PyTorch CPU execution (no AOT/JIT graph compilation); see first_call_init_ms.",
                        "first_call_init_ms": first_call_init_ms,
                        "warmup_iterations": rem_warm,
                        "warmup_total_ms": warm_ms,
                        "measurement_method": "perf_counter_ns synchronous CPU execution",
                        "units": "milliseconds",
                    },
                    "correctness_passed": corr.get("passed"),
                }
            )
            if not trial_ok:
                break

        return trial_records, last_corr, outputs_ok
    finally:
        if orig_affinity is not None and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, orig_affinity)
            except OSError:
                pass


def _build_v1_condition_report(
    *,
    workload: dict[str, Any],
    env: dict[str, Any],
    prov: dict[str, Any],
    experiment: dict[str, Any],
    trials: list[dict[str, Any]],
    correctness: dict[str, Any],
    outputs_ok: bool,
) -> dict[str, Any]:
    agg = aggregate_trials(trials)
    first_startup = trials[0]["startup_overhead"]
    full_exp = dict(experiment)
    full_exp.update(
        {
            "startup_overhead": {
                **first_startup,
                "warmup_iterations_total": workload["warmup"],
            },
            "extended_metrics": agg["extended_metrics"],
            "trials_summary": agg["trials_summary"],
            "trials": agg["trials"],
        }
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_PASS if outputs_ok else STATUS_FAIL,
        "workload": dict(workload),
        "environment": env,
        "provenance": prov,
        "experiment": full_exp,
        "correctness": correctness,
        "metrics": strict_v1_metrics(agg["metrics"]) if outputs_ok else None,
    }
    if not outputs_ok:
        report["status_reason"] = correctness.get("reason") or "correctness check failed"
    return report


def run_contention_experiment(
    *,
    mode: str = "cpu-noise",
    spec: WorkloadSpec | None = None,
    iterations: int = 120,
    warmup: int = 20,
    trials: int = 5,
    threads: int = 2,
    noise_workers: int = 2,
    max_worker_seconds: float = 30.0,
    verify_correctness: bool = True,
    environment: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a safe, bounded CPU resource contention or CPU affinity-cap A/B experiment."""
    if mode not in ("cpu-noise", "affinity-cap"):
        raise ValueError(f"unsupported contention mode: {mode!r}")

    env = environment if environment is not None else discover_environment()
    prov = provenance if provenance is not None else build_provenance()
    wspec = spec or WorkloadSpec(kind="mlp", batch=32, width=512, dtype="fp32", seed=42)

    allowed_cpus = list(env.get("cpu", {}).get("allowed_cpus") or [])
    if not allowed_cpus:
        allowed_cpus = list(range(os.cpu_count() or 1))

    safe_max_seconds = min(max(5.0, float(max_worker_seconds)), 60.0)
    safe_workers = min(max(1, int(noise_workers)), max(1, len(allowed_cpus)))

    if mode == "cpu-noise":
        pin_count = min(max(1, threads), len(allowed_cpus))
        baseline_cpus = allowed_cpus[:pin_count]
        candidate_cpus = list(baseline_cpus)
    else:
        pin_count = min(max(2, threads), len(allowed_cpus))
        baseline_cpus = allowed_cpus[:pin_count]
        candidate_cpus = [allowed_cpus[0]]

    base_workload = {
        "model": wspec.model_id,
        "batch": wspec.batch,
        "width": wspec.width,
        "threads": threads,
        "device": "cpu",
        "runtime": str(env.get("runtimes", {}).get("torch") or "unknown"),
        "hardware": str(env.get("cpu", {}).get("model_name") or "unknown"),
        "iterations": iterations,
        "warmup": warmup,
    }

    load_before = os.getloadavg() if hasattr(os, "getloadavg") else None

    base_trials, base_corr, base_ok = _run_cpu_trials(
        spec=wspec,
        iterations=iterations,
        warmup=warmup,
        trials=trials,
        threads=threads,
        pinned_cpus=baseline_cpus,
        verify_correctness=verify_correctness,
    )

    procs: list[multiprocessing.Process] = []
    ctx = multiprocessing.get_context("spawn")
    stop_event = ctx.Event()
    try:
        if mode == "cpu-noise":
            for _ in range(safe_workers):
                p = ctx.Process(
                    target=_cpu_load_worker,
                    args=(stop_event, candidate_cpus, safe_max_seconds),
                    daemon=True,
                )
                p.start()
                procs.append(p)
            time.sleep(0.15)

        cand_trials, cand_corr, cand_ok = _run_cpu_trials(
            spec=wspec,
            iterations=iterations,
            warmup=warmup,
            trials=trials,
            threads=threads,
            pinned_cpus=candidate_cpus,
            verify_correctness=verify_correctness,
        )
    finally:
        stop_event.set()
        for p in procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
            if p.is_alive():
                p.kill()

    load_after = os.getloadavg() if hasattr(os, "getloadavg") else None

    base_report = _build_v1_condition_report(
        workload=base_workload,
        env=env,
        prov=prov,
        experiment={
            "experiment_type": f"real_cpu_contention_{mode}",
            "workload_identity": wspec.identity_metadata,
            "condition": "baseline",
            "synthetic_delay": False,
            "injected_delay_ms": 0.0,
            "pinned_cpus": baseline_cpus,
            "background_workers": 0,
            "trials_requested": trials,
        },
        trials=base_trials,
        correctness=base_corr,
        outputs_ok=base_ok,
    )
    cand_report = _build_v1_condition_report(
        workload=base_workload,
        env=env,
        prov=prov,
        experiment={
            "experiment_type": f"real_cpu_contention_{mode}",
            "workload_identity": wspec.identity_metadata,
            "condition": "contended_candidate",
            "synthetic_delay": False,
            "injected_delay_ms": 0.0,
            "pinned_cpus": candidate_cpus,
            "background_workers": safe_workers if mode == "cpu-noise" else 0,
            "max_worker_seconds": safe_max_seconds if mode == "cpu-noise" else None,
            "trials_requested": trials,
        },
        trials=cand_trials,
        correctness=cand_corr,
        outputs_ok=cand_ok,
    )

    both_ok = base_report["status"] == STATUS_PASS and cand_report["status"] == STATUS_PASS
    delta: dict[str, Any] | None = None
    if both_ok and base_report["metrics"] and cand_report["metrics"]:
        bp50 = base_report["metrics"]["p50_ms"]
        cp50 = cand_report["metrics"]["p50_ms"]
        bp95 = base_report["metrics"]["p95_ms"]
        cp95 = cand_report["metrics"]["p95_ms"]
        btps = base_report["metrics"]["samples_per_second"]
        ctps = cand_report["metrics"]["samples_per_second"]
        delta = {
            "p50_change_percent": round(((cp50 - bp50) / bp50) * 100.0, 2),
            "p95_change_percent": round(((cp95 - bp95) / bp95) * 100.0, 2),
            "throughput_change_percent": round(((ctps - btps) / btps) * 100.0, 2),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_PASS if both_ok else STATUS_FAIL,
        "status_reason": None if both_ok else "Correctness failed during contention experiment",
        "kind": "resource_contention_experiment",
        "mode": mode,
        "synthetic": False,
        "safety_limits": {
            "max_worker_seconds": safe_max_seconds,
            "noise_workers": safe_workers if mode == "cpu-noise" else 0,
            "baseline_cpus": baseline_cpus,
            "candidate_cpus": candidate_cpus,
            "host_loadavg_before": list(load_before) if load_before else None,
            "host_loadavg_after": list(load_after) if load_after else None,
        },
        "provenance": prov,
        "comparison": delta,
        "baseline_report": base_report,
        "candidate_report": cand_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run safe CPU contention / affinity-cap A/B experiment.")
    parser.add_argument("--output", required=True, type=Path, help="Combined experiment JSON output.")
    parser.add_argument("--baseline-out", type=Path, help="Optional standalone v1 baseline report JSON.")
    parser.add_argument("--candidate-out", type=Path, help="Optional standalone v1 candidate report JSON.")
    parser.add_argument("--mode", choices=["cpu-noise", "affinity-cap"], default="cpu-noise")
    parser.add_argument("--workload", choices=["mlp", "matmul", "transformer"], default="mlp")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--noise-workers", type=int, default=2)
    parser.add_argument("--max-worker-seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    spec = WorkloadSpec(kind=args.workload, batch=args.batch, width=args.width, dtype="fp32", seed=args.seed)
    res = run_contention_experiment(
        mode=args.mode,
        spec=spec,
        iterations=args.iterations,
        warmup=args.warmup,
        trials=args.trials,
        threads=args.threads,
        noise_workers=args.noise_workers,
        max_worker_seconds=args.max_worker_seconds,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.baseline_out:
        args.baseline_out.parent.mkdir(parents=True, exist_ok=True)
        args.baseline_out.write_text(json.dumps(res["baseline_report"], indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.candidate_out:
        args.candidate_out.parent.mkdir(parents=True, exist_ok=True)
        args.candidate_out.write_text(json.dumps(res["candidate_report"], indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(json.dumps({"status": res["status"], "mode": res["mode"], "comparison": res["comparison"]}, indent=2, allow_nan=False))
    return 0 if res["status"] == STATUS_PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
