"""InferQual reproducible AI inference & matmul benchmark runner (CPU, CUDA GPU, XLA/JAX TPU)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

# Support both `python benchmarks/inference.py` and `python -m benchmarks.inference`.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.discovery import discover_environment
from benchmarks.gpu.cuda_runner import run_cuda_benchmark
from benchmarks.metrics import aggregate_trials, summarize_latencies
from benchmarks.schema import (
    SCHEMA_VERSION,
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    build_not_run_report,
    build_provenance,
    strict_v1_metrics,
    validate_v1_report,
)
from benchmarks.tpu.xla_runner import run_tpu_benchmark
from benchmarks.workloads import (
    WorkloadSpec,
    build_deterministic_parameters_torch,
    compute_cpu_reference_numpy,
    run_torch_workload_once,
    torch_dtype_from_name,
    verify_numerical_correctness,
)


def run_cpu_benchmark(
    *,
    spec: WorkloadSpec,
    iterations: int = 200,
    warmup: int = 30,
    trials: int = 1,
    threads: int = 1,
    inject_delay_ms: float = 0.0,
    verify_correctness: bool = True,
    environment: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic CPU benchmark with separated init/warmup, correctness check, and trials."""
    import torch

    env = environment if environment is not None else discover_environment()
    prov = provenance if provenance is not None else build_provenance()
    hardware_name = str(env.get("cpu", {}).get("model_name") or "unknown")

    workload = {
        "model": spec.model_id,
        "batch": spec.batch,
        "width": spec.width,
        "threads": threads,
        "device": "cpu",
        "runtime": str(torch.__version__),
        "hardware": hardware_name,
        "iterations": iterations,
        "warmup": warmup,
    }
    experiment: dict[str, Any] = {
        "workload_identity": spec.identity_metadata,
        "trials_requested": trials,
        "injected_delay_ms": inject_delay_ms,
        "synthetic_delay": inject_delay_ms > 0,
        "synthetic_delay_note": (
            "Deliberate synthetic sleep injected for gate testing; not a real infrastructure defect."
            if inject_delay_ms > 0
            else None
        ),
    }

    if spec.dtype == "fp16":
        try:
            _ = torch.matmul(torch.ones((2, 2), dtype=torch.float16), torch.ones((2, 2), dtype=torch.float16))
        except Exception as exc:
            return build_not_run_report(
                workload=workload,
                environment=env,
                reason=f"FP16 execution unsupported on CPU in this PyTorch runtime: {exc}",
                provenance=prov,
                experiment=experiment,
            )

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    t_dtype = torch_dtype_from_name(torch, spec.dtype)
    cpu_params_fp32 = build_deterministic_parameters_torch(torch, spec)
    ref_output = None
    if verify_correctness:
        params_np = {k: v.detach().cpu().numpy() for k, v in cpu_params_fp32.items()}
        ref_output = compute_cpu_reference_numpy(spec, params_np)

    trial_records: list[dict[str, Any]] = []
    overall_correctness: dict[str, Any] = {
        "checked": False,
        "passed": None,
        "finite_outputs": None,
        "reason": "",
    }
    outputs_ok = True

    for trial_idx in range(trials):
        params = {k: v.to(dtype=t_dtype) for k, v in cpu_params_fp32.items()}
        durations_ms: list[float] = []

        with torch.inference_mode():
            # Eager PyTorch CPU has no AOT/JIT compilation; first invocation measures BLAS/cache init.
            t_init0 = time.perf_counter_ns()
            y = run_torch_workload_once(torch, spec, params)
            first_call_init_ms = (time.perf_counter_ns() - t_init0) / 1e6

            remaining_warmup = max(0, warmup - 1)
            t_warm0 = time.perf_counter_ns()
            for _ in range(remaining_warmup):
                y = run_torch_workload_once(torch, spec, params)
            warmup_total_ms = (time.perf_counter_ns() - t_warm0) / 1e6

            for _ in range(iterations):
                t0 = time.perf_counter_ns()
                y = run_torch_workload_once(torch, spec, params)
                if inject_delay_ms > 0:
                    time.sleep(inject_delay_ms / 1000.0)
                durations_ms.append((time.perf_counter_ns() - t0) / 1e6)

        y_cpu = y.detach().to(dtype=torch.float32).numpy()
        if verify_correctness and ref_output is not None:
            corr = verify_numerical_correctness(y_cpu, ref_output, dtype=spec.dtype)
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
        overall_correctness = corr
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
                    "first_call_init_note": "First-call CPU BLAS/threadpool and cache cold initialization.",
                    "warmup_iterations": remaining_warmup,
                    "warmup_total_ms": warmup_total_ms,
                    "measurement_method": "time.perf_counter_ns synchronous CPU execution",
                    "units": "milliseconds",
                },
                "correctness_passed": corr.get("passed"),
            }
        )
        if not trial_ok:
            break

    agg = aggregate_trials(trial_records)
    first_startup = trial_records[0]["startup_overhead"]
    status = STATUS_PASS if outputs_ok else STATUS_FAIL
    status_reason = None if outputs_ok else (overall_correctness.get("reason") or "CPU correctness check failed")

    experiment.update(
        {
            "timing_synchronization": "synchronous CPU execution timed with time.perf_counter_ns()",
            "startup_overhead": {
                **first_startup,
                "warmup_iterations_total": warmup,
            },
            "extended_metrics": agg["extended_metrics"],
            "trials_summary": agg["trials_summary"],
            "trials": agg["trials"],
        }
    )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "workload": workload,
        "environment": env,
        "provenance": prov,
        "experiment": experiment,
        "correctness": overall_correctness,
        "metrics": strict_v1_metrics(agg["metrics"]) if outputs_ok else None,
    }
    if status_reason:
        report["status_reason"] = status_reason
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    # Existing v0.1 CLI flags preserved verbatim
    parser.add_argument("--output", required=True, type=Path, help="Output JSON report path.")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "xla", "tpu"],
        default="cpu",
        help="Target device. 'xla'/'tpu' require real TPU hardware; no silent CPU fallback.",
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument(
        "--inject-delay-ms",
        type=float,
        default=0.0,
        help="Deliberate per-batch synthetic delay for testing the gate; not a real infrastructure defect.",
    )
    # Extended qualification flags
    parser.add_argument("--workload", choices=["mlp", "matmul", "transformer"], default="mlp")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--trials", type=int, default=1, help="Number of independent repeated trials.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for weights and inputs.")
    parser.add_argument("--seq-len", type=int, default=16, help="Sequence length for transformer workload.")
    parser.add_argument("--device-index", type=int, default=0, help="Accelerator device index.")
    parser.add_argument(
        "--tpu-backend",
        choices=["auto", "jax", "torch_xla"],
        default="auto",
        help="TPU backend when --device xla or --device tpu is used.",
    )
    parser.add_argument(
        "--jax-matmul-precision",
        choices=["auto", "default", "high", "highest"],
        default="auto",
        help="Explicit JAX matmul computation precision on TPU ('auto' uses 'highest' for fp32 and 'default' for bf16/fp16).",
    )
    parser.add_argument("--xprof-trace-dir", type=Path, default=None, help="Optional directory to capture XProf trace on TPU.")
    parser.add_argument("--no-verify-correctness", action="store_true", help="Skip CPU reference diff (finite check still enforced).")
    parser.add_argument("--no-pcie-measure", action="store_true", help="Skip CUDA H2D/D2H transfer microbenchmark.")
    parser.add_argument("--execution-context", default="local", help="Provenance label (e.g. local, colab, kaggle, cloud-tpu, k8s).")
    parser.add_argument(
        "--allow-not-run",
        action="store_true",
        help="Exit 0 after writing a structured NOT_RUN report when requested accelerator is unavailable.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if (
        min(args.batch, args.width, args.threads, args.warmup, args.trials, args.seq_len) < 1
        or args.iterations < 2
        or args.device_index < 0
        or not math.isfinite(args.inject_delay_ms)
        or args.inject_delay_ms < 0
    ):
        parser.error("invalid benchmark configuration")

    spec = WorkloadSpec(
        kind=args.workload,
        batch=args.batch,
        width=args.width,
        dtype=args.dtype,
        seed=args.seed,
        seq_len=args.seq_len,
    )
    env = discover_environment()
    prov = build_provenance(execution_context=args.execution_context)
    verify_corr = not args.no_verify_correctness

    if args.device == "cpu":
        report = run_cpu_benchmark(
            spec=spec,
            iterations=args.iterations,
            warmup=args.warmup,
            trials=args.trials,
            threads=args.threads,
            inject_delay_ms=args.inject_delay_ms,
            verify_correctness=verify_corr,
            environment=env,
            provenance=prov,
        )
    elif args.device == "cuda":
        report = run_cuda_benchmark(
            spec=spec,
            iterations=args.iterations,
            warmup=args.warmup,
            trials=args.trials,
            threads=args.threads,
            device_index=args.device_index,
            inject_delay_ms=args.inject_delay_ms,
            verify_correctness=verify_corr,
            measure_pcie=not args.no_pcie_measure,
            environment=env,
            provenance=prov,
        )
    else:
        report = run_tpu_benchmark(
            spec=spec,
            backend=args.tpu_backend,
            jax_matmul_precision=args.jax_matmul_precision,
            iterations=args.iterations,
            warmup=args.warmup,
            trials=args.trials,
            threads=args.threads,
            device_index=args.device_index,
            inject_delay_ms=args.inject_delay_ms,
            verify_correctness=verify_corr,
            xprof_trace_dir=args.xprof_trace_dir,
            environment=env,
            provenance=prov,
        )

    errors = validate_v1_report(report)
    if errors:
        raise RuntimeError(f"Generated report failed v1 schema validation: {errors}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    status = report.get("status", STATUS_PASS)
    if status == STATUS_PASS:
        print(json.dumps(report["metrics"], allow_nan=False))
        return 0

    print(
        json.dumps(
            {
                "status": status,
                "status_reason": report.get("status_reason"),
                "device": report.get("workload", {}).get("device"),
            },
            allow_nan=False,
        ),
        file=sys.stderr,
    )
    if status == STATUS_NOT_RUN:
        return 0 if args.allow_not_run else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
