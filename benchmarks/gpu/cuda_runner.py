"""CUDA GPU qualification runner with synchronized timing, memory telemetry, and correctness checks."""

from __future__ import annotations

import gc
import time
from typing import Any

from benchmarks.discovery import discover_cuda, discover_environment
from benchmarks.metrics import aggregate_trials, summarize_latencies
from benchmarks.schema import (
    SCHEMA_VERSION,
    STATUS_FAIL,
    STATUS_PASS,
    build_not_run_report,
    build_provenance,
    strict_v1_metrics,
    unsupported_telemetry,
)
from benchmarks.workloads import (
    WorkloadSpec,
    build_deterministic_parameters_torch,
    compute_cpu_reference_numpy,
    run_torch_workload_once,
    torch_dtype_from_name,
    verify_numerical_correctness,
)


def measure_h2d_d2h_bandwidth(
    torch_mod: Any,
    device: Any,
    size_mib: int = 32,
    repeats: int = 5,
) -> dict[str, Any]:
    """Measure safe bounded Host-to-Device and Device-to-Host transfer bandwidth (GB/s)."""
    num_floats = max(1, (size_mib * 1024 * 1024) // 4)
    host_buf = torch_mod.ones(num_floats, dtype=torch_mod.float32)
    try:
        host_buf = host_buf.pin_memory()
        pinned = True
    except Exception:
        pinned = False

    nbytes = float(host_buf.numel() * host_buf.element_size())
    dev_buf = host_buf.to(device, non_blocking=False)
    torch_mod.cuda.synchronize(device)

    h2d_ms: list[float] = []
    d2h_ms: list[float] = []
    for _ in range(repeats):
        torch_mod.cuda.synchronize(device)
        t0 = time.perf_counter_ns()
        dev_buf = host_buf.to(device, non_blocking=False)
        torch_mod.cuda.synchronize(device)
        h2d_ms.append((time.perf_counter_ns() - t0) / 1e6)

        t1 = time.perf_counter_ns()
        _ = dev_buf.to("cpu", non_blocking=False)
        torch_mod.cuda.synchronize(device)
        d2h_ms.append((time.perf_counter_ns() - t1) / 1e6)

    del dev_buf, host_buf
    torch_mod.cuda.empty_cache()

    h2d_sorted = sorted(h2d_ms)
    d2h_sorted = sorted(d2h_ms)
    med_h2d_s = h2d_sorted[len(h2d_sorted) // 2] / 1000.0
    med_d2h_s = d2h_sorted[len(d2h_sorted) // 2] / 1000.0
    gb = nbytes / 1e9
    return {
        "supported": True,
        "buffer_mib": size_mib,
        "pinned_host_memory": pinned,
        "repeats": repeats,
        "h2d_median_ms": round(med_h2d_s * 1000.0, 4),
        "h2d_bandwidth_gbps": round(gb / med_h2d_s, 3) if med_h2d_s > 0 else None,
        "d2h_median_ms": round(med_d2h_s * 1000.0, 4),
        "d2h_bandwidth_gbps": round(gb / med_d2h_s, 3) if med_d2h_s > 0 else None,
    }


def run_cuda_benchmark(
    *,
    spec: WorkloadSpec,
    iterations: int = 200,
    warmup: int = 30,
    trials: int = 1,
    threads: int = 1,
    device_index: int = 0,
    inject_delay_ms: float = 0.0,
    verify_correctness: bool = True,
    measure_pcie: bool = True,
    environment: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute CUDA GPU qualification benchmark with explicit availability check and no CPU fallback."""
    env = environment if environment is not None else discover_environment()
    prov = provenance if provenance is not None else build_provenance()
    cuda_info = env.get("accelerators", {}).get("cuda") or discover_cuda()

    base_workload = {
        "model": spec.model_id,
        "batch": spec.batch,
        "width": spec.width,
        "threads": threads,
        "device": "cuda",
        "runtime": str(env.get("runtimes", {}).get("torch") or "unavailable"),
        "hardware": "unavailable",
        "iterations": iterations,
        "warmup": warmup,
    }

    experiment_meta: dict[str, Any] = {
        "workload_identity": spec.identity_metadata,
        "trials_requested": trials,
        "device_index": device_index,
        "injected_delay_ms": inject_delay_ms,
        "synthetic_delay": inject_delay_ms > 0,
    }

    if not cuda_info.get("available"):
        experiment_meta["accelerator"] = {"backend": "cuda", "discovery": cuda_info}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"CUDA GPU unavailable (no silent CPU fallback): {cuda_info.get('reason')}",
            provenance=prov,
            experiment=experiment_meta,
        )

    import torch

    dev_count = int(torch.cuda.device_count())
    if device_index < 0 or device_index >= dev_count:
        experiment_meta["accelerator"] = {"backend": "cuda", "discovery": cuda_info}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"Requested CUDA device index {device_index} out of range (available count: {dev_count})",
            provenance=prov,
            experiment=experiment_meta,
        )

    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    dev_meta = next(
        (d for d in cuda_info.get("devices", []) if d.get("index") == device_index),
        {"index": device_index, "name": torch.cuda.get_device_name(device_index)},
    )
    hardware_name = str(dev_meta.get("name") or torch.cuda.get_device_name(device_index))
    base_workload["hardware"] = hardware_name
    base_workload["runtime"] = str(torch.__version__)

    if spec.dtype == "bf16" and hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
        experiment_meta["accelerator"] = {"backend": "cuda", "device": dev_meta, "discovery": cuda_info}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"BF16 is not natively supported on CUDA device {hardware_name} (cc {dev_meta.get('compute_capability')})",
            provenance=prov,
            experiment=experiment_meta,
        )

    torch.set_num_threads(threads)
    torch_dtype = torch_dtype_from_name(torch, spec.dtype)

    cpu_params_torch = build_deterministic_parameters_torch(torch, spec)
    ref_output = None
    if verify_correctness:
        cpu_params_np = {k: v.detach().cpu().numpy() for k, v in cpu_params_torch.items()}
        ref_output = compute_cpu_reference_numpy(spec, cpu_params_np)

    pcie_metrics: dict[str, Any]
    if measure_pcie:
        try:
            pcie_metrics = measure_h2d_d2h_bandwidth(torch, device, size_mib=32, repeats=5)
        except Exception as exc:
            pcie_metrics = unsupported_telemetry(f"PCIe transfer measurement failed: {exc}")
    else:
        pcie_metrics = unsupported_telemetry("PCIe transfer measurement disabled by flag")

    trial_records: list[dict[str, Any]] = []
    overall_correctness: dict[str, Any] = {
        "checked": False,
        "passed": None,
        "finite_outputs": None,
        "reason": "",
    }
    outputs_ok = True

    for trial_idx in range(trials):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        try:
            free_before, total_vram = torch.cuda.mem_get_info(device)
        except Exception:
            free_before, total_vram = None, None

        gpu_params = {
            k: v.to(device=device, dtype=torch_dtype, non_blocking=False)
            for k, v in cpu_params_torch.items()
        }
        torch.cuda.synchronize(device)

        wall_durations_ms: list[float] = []
        event_durations_ms: list[float] = []

        with torch.inference_mode():
            # Eager PyTorch CUDA has no AOT/JIT compiler; first invocation measures lazy CUDA/cuBLAS init.
            torch.cuda.synchronize(device)
            t_init0 = time.perf_counter_ns()
            y = run_torch_workload_once(torch, spec, gpu_params)
            torch.cuda.synchronize(device)
            first_call_init_ms = (time.perf_counter_ns() - t_init0) / 1e6

            remaining_warmup = max(0, warmup - 1)
            t_warm0 = time.perf_counter_ns()
            for _ in range(remaining_warmup):
                y = run_torch_workload_once(torch, spec, gpu_params)
            torch.cuda.synchronize(device)
            warmup_total_ms = (time.perf_counter_ns() - t_warm0) / 1e6

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            for _ in range(iterations):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter_ns()
                start_ev.record()
                y = run_torch_workload_once(torch, spec, gpu_params)
                end_ev.record()
                end_ev.synchronize()
                torch.cuda.synchronize(device)
                if inject_delay_ms > 0:
                    time.sleep(inject_delay_ms / 1000.0)
                wall_durations_ms.append((time.perf_counter_ns() - t0) / 1e6)
                event_durations_ms.append(float(start_ev.elapsed_time(end_ev)))

        allocated = int(torch.cuda.memory_allocated(device))
        max_allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.memory_reserved(device))
        max_reserved = int(torch.cuda.max_memory_reserved(device))
        try:
            free_after, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_after = None

        y_cpu = y.detach().to(device="cpu", dtype=torch.float32).numpy()
        if verify_correctness and ref_output is not None:
            corr = verify_numerical_correctness(y_cpu, ref_output, dtype=spec.dtype)
            trial_ok = bool(corr.get("passed")) and bool(corr.get("finite_outputs"))
        else:
            all_finite = bool(torch.isfinite(y).all().item())
            corr = {
                "checked": False,
                "passed": None,
                "finite_outputs": all_finite,
                "reason": "" if all_finite else "non-finite CUDA output detected",
            }
            trial_ok = all_finite
        overall_correctness = corr
        outputs_ok = outputs_ok and trial_ok

        wall_summary = summarize_latencies(
            wall_durations_ms,
            batch_size=spec.batch,
            flops_per_iter=spec.flops_per_iteration,
            seq_len=spec.seq_len if spec.kind == "transformer" else None,
            workload_kind=spec.kind,
        )
        event_summary = summarize_latencies(
            [max(v, 1e-6) for v in event_durations_ms],
            batch_size=spec.batch,
            flops_per_iter=spec.flops_per_iteration,
            seq_len=spec.seq_len if spec.kind == "transformer" else None,
            workload_kind=spec.kind,
        )

        trial_records.append(
            {
                "trial_index": trial_idx,
                "metrics": wall_summary,
                "cuda_event_metrics": {
                    "p50_ms": event_summary["p50_ms"],
                    "p95_ms": event_summary["p95_ms"],
                    "mean_ms": event_summary["mean_ms"],
                    "gflops": event_summary.get("gflops"),
                    "measurement_scope": "device_kernel_only_via_cuda_events",
                },
                "startup_overhead": {
                    "compilation_ms": None,
                    "compilation_applicable": False,
                    "compilation_note": "Eager PyTorch CUDA execution (no AOT/JIT graph compilation); see first_call_init_ms.",
                    "first_call_init_ms": first_call_init_ms,
                    "first_call_init_note": "First-call CUDA context, cuBLAS handle, allocator, and kernel lazy initialization + device sync.",
                    "warmup_iterations": remaining_warmup,
                    "warmup_total_ms": warmup_total_ms,
                    "measurement_method": "torch.cuda.synchronize + perf_counter_ns + cuda.Event",
                    "units": "milliseconds",
                },
                "memory": {
                    "allocated_bytes": allocated,
                    "allocated_mib": round(allocated / (1024.0 * 1024.0), 3),
                    "peak_allocated_bytes": max_allocated,
                    "peak_allocated_mib": round(max_allocated / (1024.0 * 1024.0), 3),
                    "reserved_bytes": reserved,
                    "reserved_mib": round(reserved / (1024.0 * 1024.0), 3),
                    "peak_reserved_bytes": max_reserved,
                    "peak_reserved_mib": round(max_reserved / (1024.0 * 1024.0), 3),
                    "total_vram_bytes": total_vram,
                    "free_vram_before_bytes": free_before,
                    "free_vram_after_bytes": free_after,
                },
                "correctness_passed": corr.get("passed"),
            }
        )

        del gpu_params, y
        torch.cuda.empty_cache()

        if not trial_ok:
            break

    agg = aggregate_trials(trial_records)
    last_mem = trial_records[-1]["memory"]
    first_startup = trial_records[0]["startup_overhead"]

    status = STATUS_PASS if outputs_ok else STATUS_FAIL
    status_reason = None if outputs_ok else (overall_correctness.get("reason") or "CUDA correctness check failed")

    experiment_meta.update(
        {
            "timing_synchronization": "torch.cuda.synchronize(device) before/after every iteration + cuda.Event kernel timing",
            "startup_overhead": {
                **first_startup,
                "warmup_iterations_total": warmup,
            },
            "extended_metrics": agg["extended_metrics"],
            "memory": last_mem,
            "accelerator": {
                "backend": "cuda",
                "device": dev_meta,
                "cuda_runtime_version": cuda_info.get("cuda_runtime_version"),
                "cudnn_version": cuda_info.get("cudnn_version"),
                "driver_version": cuda_info.get("driver_version"),
                "pcie_transfer": pcie_metrics,
            },
            "trials_summary": agg["trials_summary"],
            "trials": agg["trials"],
        }
    )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "workload": base_workload,
        "environment": env,
        "provenance": prov,
        "experiment": experiment_meta,
        "correctness": overall_correctness,
        "metrics": strict_v1_metrics(agg["metrics"]) if outputs_ok else None,
    }
    if status_reason:
        report["status_reason"] = status_reason
    return report
