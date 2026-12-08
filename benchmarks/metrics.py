"""Latency, throughput, FLOPs, startup overhead separation, and multi-trial statistics."""

from __future__ import annotations

import math
import statistics
from typing import Any, Sequence


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile matching InferQual v1 behavior."""
    if not values:
        raise ValueError("percentile requires at least one measurement")
    if not (0.0 < p <= 1.0):
        raise ValueError(f"percentile p must be in (0, 1], got {p}")
    ordered = sorted(values)
    idx = max(0, math.ceil(len(ordered) * p) - 1)
    return float(ordered[min(idx, len(ordered) - 1)])


def iqr(values: Sequence[float]) -> float:
    """Interquartile range (p75 - p25)."""
    if len(values) < 2:
        return 0.0
    return float(percentile(values, 0.75) - percentile(values, 0.25))


def summarize_latencies(
    durations_ms: Sequence[float],
    batch_size: int,
    flops_per_iter: float | None = None,
    seq_len: int | None = None,
    workload_kind: str = "mlp",
) -> dict[str, Any]:
    """Compute latency percentiles, dispersion, throughput units, and optional GFLOPS."""
    if len(durations_ms) < 2:
        raise ValueError("at least 2 measured iterations are required")
    vals = [float(v) for v in durations_ms]
    if any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("all measured durations must be finite and > 0")

    total_ms = sum(vals)
    mean_ms = statistics.fmean(vals)
    stdev_ms = statistics.stdev(vals)
    p50_ms = float(statistics.median(vals))
    p95_ms = percentile(vals, 0.95)
    p99_ms = percentile(vals, 0.99)
    if p95_ms < p50_ms:
        p95_ms = p50_ms

    iters_per_second = float(len(vals) * 1000.0 / total_ms)
    samples_per_second = float(batch_size * iters_per_second)

    summary: dict[str, Any] = {
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "mean_ms": float(mean_ms),
        "min_ms": float(min(vals)),
        "max_ms": float(max(vals)),
        "stdev_ms": float(stdev_ms),
        "iqr_ms": iqr(vals),
        "cv_percent": float((stdev_ms / mean_ms) * 100.0) if mean_ms > 0 else 0.0,
        "samples_per_second": samples_per_second,
        "iterations_per_second": iters_per_second,
        "total_measured_ms": float(total_ms),
        "measured_iterations": len(vals),
    }

    if workload_kind == "matmul":
        summary["matrices_per_second"] = iters_per_second
        summary["rows_per_second"] = samples_per_second
    elif workload_kind == "transformer" and seq_len and seq_len > 0:
        summary["sequences_per_second"] = samples_per_second
        summary["tokens_per_second"] = float(samples_per_second * seq_len)

    if flops_per_iter is not None and flops_per_iter > 0:
        # GFLOPS = (flops_per_iter * N) / (total_seconds * 1e9) = (flops_per_iter * N) / (total_ms * 1e6)
        gflops = float((flops_per_iter * len(vals)) / (total_ms * 1e6))
        summary["flops_per_iteration"] = float(flops_per_iter)
        summary["gflops"] = gflops
        summary["tflops"] = gflops / 1000.0

    return summary


def _series_stats(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    mean_v = statistics.fmean(vals)
    stdev_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "median": float(statistics.median(vals)),
        "mean": float(mean_v),
        "min": float(min(vals)),
        "max": float(max(vals)),
        "stdev": float(stdev_v),
        "iqr": iqr(vals),
        "cv_percent": float((stdev_v / mean_v) * 100.0) if mean_v > 0 else 0.0,
    }


def aggregate_trials(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated independent trials into strict v1 metrics + rich extended metrics."""
    if not trials:
        raise ValueError("at least one trial is required")

    p50s = [float(t["metrics"]["p50_ms"]) for t in trials]
    p95s = [float(t["metrics"]["p95_ms"]) for t in trials]
    p99s = [float(t["metrics"]["p99_ms"]) for t in trials]
    means = [float(t["metrics"]["mean_ms"]) for t in trials]
    throughputs = [float(t["metrics"]["samples_per_second"]) for t in trials]

    comp_vals = [
        float(t["startup_overhead"]["compilation_ms"])
        for t in trials
        if t.get("startup_overhead") and t["startup_overhead"].get("compilation_ms") is not None
    ]
    init_vals = [
        float(t["startup_overhead"]["first_call_init_ms"])
        for t in trials
        if t.get("startup_overhead") and t["startup_overhead"].get("first_call_init_ms") is not None
    ]
    warmups = [
        float(t["startup_overhead"]["warmup_total_ms"])
        for t in trials
        if t.get("startup_overhead") and t["startup_overhead"].get("warmup_total_ms") is not None
    ]
    gflops_vals = [
        float(t["metrics"]["gflops"])
        for t in trials
        if t.get("metrics", {}).get("gflops") is not None
    ]
    tokens_vals = [
        float(t["metrics"]["tokens_per_second"])
        for t in trials
        if t.get("metrics", {}).get("tokens_per_second") is not None
    ]
    matrices_vals = [
        float(t["metrics"]["matrices_per_second"])
        for t in trials
        if t.get("metrics", {}).get("matrices_per_second") is not None
    ]

    agg_p50 = float(statistics.median(p50s))
    agg_p95 = float(statistics.median(p95s))
    if agg_p95 < agg_p50:
        agg_p95 = agg_p50
    agg_tps = float(statistics.median(throughputs))

    # Strict v1 top-level metrics: ONLY the 3 fields accepted by internal/gate/gate.go Parse().
    v1_metrics: dict[str, float] = {
        "p50_ms": agg_p50,
        "p95_ms": agg_p95,
        "samples_per_second": agg_tps,
    }

    extended_metrics: dict[str, Any] = {
        "p50_ms": agg_p50,
        "p95_ms": agg_p95,
        "p99_ms": float(statistics.median(p99s)),
        "mean_ms": float(statistics.median(means)),
        "samples_per_second": agg_tps,
        "units": {
            "latency": "milliseconds",
            "throughput": "samples_per_second",
            "compute": "gflops" if gflops_vals else None,
        },
    }
    if gflops_vals:
        med_gflops = float(statistics.median(gflops_vals))
        extended_metrics["gflops"] = med_gflops
        extended_metrics["tflops"] = med_gflops / 1000.0
    if tokens_vals:
        extended_metrics["tokens_per_second"] = float(statistics.median(tokens_vals))
    if matrices_vals:
        extended_metrics["matrices_per_second"] = float(statistics.median(matrices_vals))

    summary: dict[str, Any] = {
        "count": len(trials),
        "aggregation": "median_across_trials" if len(trials) > 1 else "single_trial",
        "p50_ms": _series_stats(p50s),
        "p95_ms": _series_stats(p95s),
        "samples_per_second": _series_stats(throughputs),
    }
    if comp_vals:
        summary["compilation_ms"] = _series_stats(comp_vals)
    if init_vals:
        summary["first_call_init_ms"] = _series_stats(init_vals)
    if warmups:
        summary["warmup_total_ms"] = _series_stats(warmups)
    if gflops_vals:
        summary["gflops"] = _series_stats(gflops_vals)

    return {
        "metrics": v1_metrics,
        "extended_metrics": extended_metrics,
        "trials_summary": summary,
        "trials": list(trials),
    }
