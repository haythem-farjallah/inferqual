"""Real TPU qualification runner supporting official JAX and PyTorch/XLA (TorchTPU) backends.

Design guarantees:
- Never silently falls back to CPU or GPU when TPU/XLA is requested.
- Explicitly verifies the hardware platform is a real TPU device.
- Separates XLA compilation overhead from first-call initialization, warmup, and steady state.
- Synchronizes/blocks on every timed step (jax.block_until_ready or xm.mark_step + wait_device_ops).
- Reports unsupported telemetry as null with an explicit reason, never zero.
- Emits strict v1 reports compatible with internal/gate.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.discovery import discover_environment, discover_tpu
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
    build_deterministic_parameters_numpy,
    compute_cpu_reference_numpy,
    run_torch_workload_once,
    torch_dtype_from_name,
    verify_numerical_correctness,
)


VALID_JAX_MATMUL_PRECISIONS = ("default", "high", "highest")
_JAX_PRECISION_ALIASES: dict[str, str] = {
    "default": "default",
    "bfloat16": "default",
    "fastest": "default",
    "high": "high",
    "tensorfloat32": "high",
    "highest": "highest",
    "float32": "highest",
}


def resolve_jax_matmul_precision(
    dtype: str,
    requested: str = "auto",
    env_override: str | None = None,
    spec_precision: str | None = None,
) -> dict[str, Any]:
    """Resolve explicit JAX matmul computation precision for TPU execution.

    On Cloud TPU, JAX defaults FP32 matmuls to BF16-like MXU accumulation unless
    precision is explicitly controlled. When requested='auto' and no environment
    override is set, InferQual defaults FP32 workloads to 'highest' (full FP32
    emulation on MXU) and reduced-precision dtypes (bf16/fp16) to 'default'.
    """
    env_raw = env_override.strip() if isinstance(env_override, str) and env_override.strip() else None

    if requested != "auto":
        req_norm = _JAX_PRECISION_ALIASES.get(requested.strip().lower())
        if req_norm is None:
            raise ValueError(
                f"Unsupported JAX matmul precision: {requested!r} (expected one of auto, default, high, highest)"
            )
        effective = req_norm
        source = "explicit_argument"
    elif env_raw is not None:
        env_norm = _JAX_PRECISION_ALIASES.get(env_raw.lower())
        if env_norm is None:
            raise ValueError(f"Unsupported JAX_DEFAULT_MATMUL_PRECISION environment value: {env_raw!r}")
        effective = env_norm
        source = "env_JAX_DEFAULT_MATMUL_PRECISION"
    elif spec_precision is not None:
        spec_norm = _JAX_PRECISION_ALIASES.get(spec_precision.strip().lower())
        if spec_norm is None:
            raise ValueError(f"Unsupported workload matmul_precision: {spec_precision!r}")
        effective = spec_norm
        source = "workload_spec"
    elif dtype == "fp32":
        effective = "highest"
        source = "auto_fp32_guard"
    else:
        effective = "default"
        source = "auto_reduced_dtype"

    return {
        "effective": effective,
        "requested": requested,
        "source": source,
        "env_JAX_DEFAULT_MATMUL_PRECISION": env_raw,
    }


def _jax_lax_precision(jax: Any, effective: str) -> Any:
    lax = getattr(jax, "lax", None)
    prec_enum = getattr(lax, "Precision", None)
    if prec_enum is not None:
        val = getattr(prec_enum, effective.upper(), None)
        if val is not None:
            return val
    return effective


def _jax_dtype_from_name(jnp: Any, dtype_name: str) -> Any:
    mapping = {
        "fp32": jnp.float32,
        "fp16": jnp.float16,
        "bf16": jnp.bfloat16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"unsupported dtype for JAX TPU: {dtype_name}")
    return mapping[dtype_name]


def _build_jax_forward(jax: Any, jnp: Any, spec: WorkloadSpec, precision: Any) -> Any:
    if spec.kind == "mlp":

        def fn(params: dict[str, Any]) -> Any:
            h = jnp.matmul(params["x"], params["w1"].T, precision=precision) + params["b1"]
            h = jax.nn.relu(h)
            return jnp.matmul(h, params["w2"].T, precision=precision) + params["b2"]

        return fn

    if spec.kind == "matmul":

        def fn(params: dict[str, Any]) -> Any:
            return jnp.matmul(params["a"], params["b"], precision=precision)

        return fn

    if spec.kind == "transformer":
        nhead = spec.nhead
        head_dim = spec.width // nhead
        scale = 1.0 / math.sqrt(float(head_dim))

        def fn(params: dict[str, Any]) -> Any:
            x = params["x"]
            bsz, seq_len, width = x.shape
            q = (
                jnp.matmul(x, params["wq"], precision=precision)
                .reshape(bsz, seq_len, nhead, head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                jnp.matmul(x, params["wk"], precision=precision)
                .reshape(bsz, seq_len, nhead, head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                jnp.matmul(x, params["wv"], precision=precision)
                .reshape(bsz, seq_len, nhead, head_dim)
                .transpose(0, 2, 1, 3)
            )
            scores = jnp.matmul(q, k.transpose(0, 1, 3, 2), precision=precision) * scale
            attn = jax.nn.softmax(scores, axis=-1)
            ctx = (
                jnp.matmul(attn, v, precision=precision)
                .transpose(0, 2, 1, 3)
                .reshape(bsz, seq_len, width)
            )
            h = x + jnp.matmul(ctx, params["wo"], precision=precision)
            ff = jax.nn.gelu(
                jnp.matmul(h, params["w_ff1"], precision=precision) + params["b_ff1"],
                approximate=False,
            )
            return h + jnp.matmul(ff, params["w_ff2"], precision=precision) + params["b_ff2"]

        return fn

    raise ValueError(f"unsupported workload kind: {spec.kind}")


def _run_jax_tpu_trials(
    *,
    jax: Any,
    jnp: Any,
    spec: WorkloadSpec,
    matmul_precision: str,
    params_np: dict[str, np.ndarray],
    ref_output: np.ndarray | None,
    tpu_device: Any,
    iterations: int,
    warmup: int,
    trials: int,
    inject_delay_ms: float,
    verify_correctness: bool,
    xprof_trace_dir: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], bool]:
    j_dtype = _jax_dtype_from_name(jnp, spec.dtype)
    precision_arg = _jax_lax_precision(jax, matmul_precision)
    forward_fn = _build_jax_forward(jax, jnp, spec, precision_arg)

    trial_records: list[dict[str, Any]] = []
    overall_correctness: dict[str, Any] = {
        "checked": False,
        "passed": None,
        "finite_outputs": None,
        "reason": "",
    }
    outputs_ok = True
    memory_telemetry: dict[str, Any] = unsupported_telemetry("TPU HBM live memory stats unavailable")

    for trial_idx in range(trials):
        dev_params = {
            k: jax.device_put(jnp.asarray(v, dtype=j_dtype), tpu_device)
            for k, v in params_np.items()
        }
        jitted = jax.jit(forward_fn)

        compilation_ms: float | None
        first_call_init_ms: float
        compilation_separated: bool
        if hasattr(jitted, "lower"):
            # Explicit AOT XLA compilation separated from first-call device execution.
            t_c0 = time.perf_counter_ns()
            compiled = jitted.lower(dev_params).compile()
            compilation_ms = (time.perf_counter_ns() - t_c0) / 1e6

            t_e0 = time.perf_counter_ns()
            y = compiled(dev_params)
            jax.block_until_ready(y)
            first_call_init_ms = (time.perf_counter_ns() - t_e0) / 1e6
            compilation_separated = True
            exec_fn = compiled
        else:
            t_c0 = time.perf_counter_ns()
            y = jitted(dev_params)
            jax.block_until_ready(y)
            compilation_ms = None
            first_call_init_ms = (time.perf_counter_ns() - t_c0) / 1e6
            compilation_separated = False
            exec_fn = jitted

        remaining_warmup = max(0, warmup - 1)
        t_w0 = time.perf_counter_ns()
        for _ in range(remaining_warmup):
            y = exec_fn(dev_params)
            jax.block_until_ready(y)
        warmup_total_ms = (time.perf_counter_ns() - t_w0) / 1e6

        durations_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            y = exec_fn(dev_params)
            jax.block_until_ready(y)
            if inject_delay_ms > 0:
                time.sleep(inject_delay_ms / 1000.0)
            durations_ms.append((time.perf_counter_ns() - t0) / 1e6)

        if trial_idx == 0 and xprof_trace_dir is not None and hasattr(jax, "profiler"):
            xprof_trace_dir.mkdir(parents=True, exist_ok=True)
            with jax.profiler.trace(str(xprof_trace_dir)):
                for _ in range(min(5, iterations)):
                    y_prof = exec_fn(dev_params)
                    jax.block_until_ready(y_prof)

        if hasattr(tpu_device, "memory_stats"):
            try:
                stats = tpu_device.memory_stats()
                if isinstance(stats, dict) and stats:
                    memory_telemetry = {
                        "supported": True,
                        "bytes_in_use": stats.get("bytes_in_use"),
                        "peak_bytes_in_use": stats.get("peak_bytes_in_use"),
                        "bytes_limit": stats.get("bytes_limit"),
                        "raw": stats,
                    }
                else:
                    memory_telemetry = unsupported_telemetry("tpu_device.memory_stats() returned empty/None")
            except Exception as exc:
                memory_telemetry = unsupported_telemetry(f"tpu_device.memory_stats() failed: {exc}")

        y_host = np.asarray(y, dtype=np.float32)
        if verify_correctness and ref_output is not None:
            corr = verify_numerical_correctness(y_host, ref_output, dtype=spec.dtype)
            trial_ok = bool(corr.get("passed")) and bool(corr.get("finite_outputs"))
        else:
            all_finite = bool(np.isfinite(y_host).all())
            corr = {
                "checked": False,
                "passed": None,
                "finite_outputs": all_finite,
                "reason": "" if all_finite else "non-finite JAX TPU output detected",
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
                    "compilation_ms": compilation_ms,
                    "compilation_applicable": True,
                    "compilation_separated_from_init": compilation_separated,
                    "compilation_note": (
                        "Explicit XLA AOT compilation via jax.jit(...).lower(...).compile()."
                        if compilation_separated
                        else "JIT compilation occurred during first_call_init_ms (lower() unavailable)."
                    ),
                    "first_call_init_ms": first_call_init_ms,
                    "first_call_init_note": "First compiled invocation + jax.block_until_ready() synchronization.",
                    "warmup_iterations": remaining_warmup,
                    "warmup_total_ms": warmup_total_ms,
                    "measurement_method": "jax.jit AOT lower/compile + jax.block_until_ready + perf_counter_ns",
                    "units": "milliseconds",
                },
                "correctness_passed": corr.get("passed"),
            }
        )
        if not trial_ok:
            break

    return trial_records, overall_correctness, memory_telemetry, outputs_ok


def _run_torch_xla_tpu_trials(
    *,
    torch: Any,
    xm: Any,
    spec: WorkloadSpec,
    params_np: dict[str, np.ndarray],
    ref_output: np.ndarray | None,
    xla_device: Any,
    iterations: int,
    warmup: int,
    trials: int,
    inject_delay_ms: float,
    verify_correctness: bool,
    xprof_trace_dir: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], bool]:
    t_dtype = torch_dtype_from_name(torch, spec.dtype)
    trial_records: list[dict[str, Any]] = []
    overall_correctness: dict[str, Any] = {
        "checked": False,
        "passed": None,
        "finite_outputs": None,
        "reason": "",
    }
    outputs_ok = True
    memory_telemetry: dict[str, Any] = unsupported_telemetry("PyTorch/XLA TPU memory telemetry unavailable")

    def sync_xla() -> None:
        xm.mark_step()
        if hasattr(xm, "wait_device_ops"):
            xm.wait_device_ops()

    for trial_idx in range(trials):
        dev_params = {
            k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device=xla_device, dtype=t_dtype)
            for k, v in params_np.items()
        }
        sync_xla()

        with torch.inference_mode():
            # PyTorch/XLA lazy tensors combine graph tracing, XLA compilation, and first execution in step 0.
            t_c0 = time.perf_counter_ns()
            y = run_torch_workload_once(torch, spec, dev_params)
            sync_xla()
            first_step_compile_and_init_ms = (time.perf_counter_ns() - t_c0) / 1e6

            remaining_warmup = max(0, warmup - 1)
            t_w0 = time.perf_counter_ns()
            for _ in range(remaining_warmup):
                y = run_torch_workload_once(torch, spec, dev_params)
                sync_xla()
            warmup_total_ms = (time.perf_counter_ns() - t_w0) / 1e6

            durations_ms: list[float] = []
            for _ in range(iterations):
                t0 = time.perf_counter_ns()
                y = run_torch_workload_once(torch, spec, dev_params)
                sync_xla()
                if inject_delay_ms > 0:
                    time.sleep(inject_delay_ms / 1000.0)
                durations_ms.append((time.perf_counter_ns() - t0) / 1e6)

        if trial_idx == 0 and xprof_trace_dir is not None:
            with contextlib.suppress(Exception):
                xp = importlib.import_module("torch_xla.debug.profiler")
                xprof_trace_dir.mkdir(parents=True, exist_ok=True)
                xp.start_trace(str(xprof_trace_dir))
                try:
                    with torch.inference_mode():
                        for _ in range(min(5, iterations)):
                            _ = run_torch_workload_once(torch, spec, dev_params)
                            sync_xla()
                finally:
                    xp.stop_trace()

        if hasattr(xm, "get_memory_info"):
            try:
                mem = xm.get_memory_info(xla_device)
                if isinstance(mem, dict) and mem:
                    memory_telemetry = {
                        "supported": True,
                        "kb_free": mem.get("kb_free"),
                        "kb_total": mem.get("kb_total"),
                        "raw": mem,
                    }
            except Exception as exc:
                memory_telemetry = unsupported_telemetry(f"xm.get_memory_info failed: {exc}")

        y_host = y.detach().to(device="cpu", dtype=torch.float32).numpy()
        if verify_correctness and ref_output is not None:
            corr = verify_numerical_correctness(y_host, ref_output, dtype=spec.dtype)
            trial_ok = bool(corr.get("passed")) and bool(corr.get("finite_outputs"))
        else:
            all_finite = bool(np.isfinite(y_host).all())
            corr = {
                "checked": False,
                "passed": None,
                "finite_outputs": all_finite,
                "reason": "" if all_finite else "non-finite PyTorch/XLA TPU output detected",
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
                    "compilation_applicable": True,
                    "compilation_separated_from_init": False,
                    "compilation_note": (
                        "PyTorch/XLA fuses lazy graph trace, XLA compilation, and first execution into "
                        "first_call_init_ms (first xm.mark_step() + xm.wait_device_ops())."
                    ),
                    "first_call_init_ms": first_step_compile_and_init_ms,
                    "first_call_init_note": "Combined first-step XLA compile + device initialization + sync.",
                    "warmup_iterations": remaining_warmup,
                    "warmup_total_ms": warmup_total_ms,
                    "measurement_method": "torch_xla xm.mark_step + xm.wait_device_ops + perf_counter_ns",
                    "units": "milliseconds",
                },
                "correctness_passed": corr.get("passed"),
            }
        )
        if not trial_ok:
            break

    return trial_records, overall_correctness, memory_telemetry, outputs_ok


def run_tpu_benchmark(
    *,
    spec: WorkloadSpec,
    backend: str = "auto",
    jax_matmul_precision: str = "auto",
    iterations: int = 200,
    warmup: int = 30,
    trials: int = 1,
    threads: int = 1,
    device_index: int = 0,
    inject_delay_ms: float = 0.0,
    verify_correctness: bool = True,
    xprof_trace_dir: Path | None = None,
    environment: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run real TPU qualification via JAX or PyTorch/XLA; NEVER silently fall back to CPU."""
    env = environment if environment is not None else discover_environment()
    prov = dict(provenance) if provenance is not None else build_provenance()
    tpu_info = env.get("accelerators", {}).get("tpu") or discover_tpu()

    base_workload = {
        "model": spec.model_id,
        "batch": spec.batch,
        "width": spec.width,
        "threads": threads,
        "device": "xla",
        "runtime": "unavailable",
        "hardware": "unavailable",
        "iterations": iterations,
        "warmup": warmup,
    }
    experiment_meta: dict[str, Any] = {
        "workload_identity": spec.identity_metadata,
        "trials_requested": trials,
        "requested_tpu_backend": backend,
        "requested_jax_matmul_precision": jax_matmul_precision,
        "device_index": device_index,
        "injected_delay_ms": inject_delay_ms,
        "synthetic_delay": inject_delay_ms > 0,
        "xprof_trace_enabled": xprof_trace_dir is not None,
        "scope_note": "Single-device software qualification only; does not validate physical firmware/BMC/tray health.",
    }

    if backend not in ("auto", "jax", "torch_xla"):
        experiment_meta["accelerator"] = {"backend": backend, "discovery": tpu_info}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"Unsupported TPU backend selection: {backend!r}",
            provenance=prov,
            experiment=experiment_meta,
        )

    if jax_matmul_precision not in ("auto", *VALID_JAX_MATMUL_PRECISIONS):
        experiment_meta["accelerator"] = {"backend": f"tpu-{backend}", "discovery": tpu_info}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"Unsupported JAX matmul precision: {jax_matmul_precision!r}",
            provenance=prov,
            experiment=experiment_meta,
        )

    avail_backends = list(tpu_info.get("available_backends") or [])
    chosen: str | None = None
    if backend == "auto":
        chosen = avail_backends[0] if avail_backends else None
    elif backend in avail_backends:
        chosen = backend

    if chosen is None:
        experiment_meta["accelerator"] = {"backend": f"tpu-{backend}", "discovery": tpu_info}
        return build_not_run_report(
            workload=base_workload,
            environment=env,
            reason=f"Real TPU unavailable for backend={backend!r} (no silent CPU fallback): {tpu_info.get('reason')}",
            provenance=prov,
            experiment=experiment_meta,
        )

    params_np = build_deterministic_parameters_numpy(spec)
    ref_output = compute_cpu_reference_numpy(spec, params_np) if verify_correctness else None

    if chosen == "jax":
        try:
            prec_info = resolve_jax_matmul_precision(
                spec.dtype,
                requested=jax_matmul_precision,
                env_override=os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"),
                spec_precision=spec.matmul_precision,
            )
        except ValueError as exc:
            experiment_meta["accelerator"] = {"backend": "tpu-jax", "discovery": tpu_info}
            return build_not_run_report(
                workload=base_workload,
                environment=env,
                reason=str(exc),
                provenance=prov,
                experiment=experiment_meta,
            )

        effective_spec = WorkloadSpec(
            kind=spec.kind,
            batch=spec.batch,
            width=spec.width,
            dtype=spec.dtype,
            seed=spec.seed,
            seq_len=spec.seq_len,
            matmul_precision=prec_info["effective"],
        )
        base_workload["model"] = effective_spec.model_id
        experiment_meta["workload_identity"] = effective_spec.identity_metadata
        prov["jax_matmul_precision"] = prec_info["effective"]
        prov["jax_matmul_precision_source"] = prec_info["source"]
        prov["jax_default_matmul_precision_env"] = prec_info["env_JAX_DEFAULT_MATMUL_PRECISION"]

        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        tpu_devices = [d for d in jax.devices("tpu") if str(getattr(d, "platform", "")).lower() == "tpu"]
        if device_index < 0 or device_index >= len(tpu_devices):
            experiment_meta["accelerator"] = {"backend": "tpu-jax", "discovery": tpu_info}
            return build_not_run_report(
                workload=base_workload,
                environment=env,
                reason=f"Requested TPU device index {device_index} out of range (found {len(tpu_devices)} JAX TPU devices)",
                provenance=prov,
                experiment=experiment_meta,
            )
        tpu_device = tpu_devices[device_index]
        jax_meta = tpu_info.get("jax", {})
        jax_ver = jax_meta.get("version") or getattr(jax, "__version__", "unknown")
        jaxlib_ver = jax_meta.get("jaxlib_version") or "unknown"
        device_kind = str(getattr(tpu_device, "device_kind", None) or jax_meta.get("device_kind") or "Cloud TPU")

        base_workload["device"] = "tpu-jax"
        base_workload["runtime"] = f"jax-{jax_ver}/jaxlib-{jaxlib_ver}"
        base_workload["hardware"] = device_kind

        trial_records, corr, mem_tel, outputs_ok = _run_jax_tpu_trials(
            jax=jax,
            jnp=jnp,
            spec=effective_spec,
            matmul_precision=prec_info["effective"],
            params_np=params_np,
            ref_output=ref_output,
            tpu_device=tpu_device,
            iterations=iterations,
            warmup=warmup,
            trials=trials,
            inject_delay_ms=inject_delay_ms,
            verify_correctness=verify_correctness,
            xprof_trace_dir=xprof_trace_dir,
        )
        accel_meta = {
            "backend": "tpu-jax",
            "device_kind": device_kind,
            "device_count": len(tpu_devices),
            "process_count": jax_meta.get("process_count", 1),
            "computation_precision": prec_info,
            "selected_device": {
                "index": device_index,
                "id": getattr(tpu_device, "id", None),
                "platform": getattr(tpu_device, "platform", None),
                "coords": list(getattr(tpu_device, "coords", ())) if hasattr(tpu_device, "coords") else None,
            },
            "runtime_versions": {"jax": jax_ver, "jaxlib": jaxlib_ver},
        }
        sync_desc = "jax.block_until_ready(y) on every timed step"
    else:
        torch = importlib.import_module("torch")
        xm = importlib.import_module("torch_xla.core.xla_model")
        xla_device = xm.xla_device()
        hw_type = str(xm.xla_device_hw(xla_device)).upper() if hasattr(xm, "xla_device_hw") else ""
        if hw_type and hw_type != "TPU":
            experiment_meta["accelerator"] = {"backend": "tpu-torch-xla", "discovery": tpu_info}
            return build_not_run_report(
                workload=base_workload,
                environment=env,
                reason=f"PyTorch/XLA resolved hardware type {hw_type!r}, not TPU (refusing silent fallback)",
                provenance=prov,
                experiment=experiment_meta,
            )
        txla_meta = tpu_info.get("torch_xla", {})
        txla_ver = txla_meta.get("version") or "unknown"
        device_kind = str(txla_meta.get("device_kind") or "Cloud TPU (torch_xla)")

        base_workload["device"] = "tpu-torch-xla"
        base_workload["runtime"] = f"torch-{torch.__version__}/torch_xla-{txla_ver}"
        base_workload["hardware"] = device_kind

        trial_records, corr, mem_tel, outputs_ok = _run_torch_xla_tpu_trials(
            torch=torch,
            xm=xm,
            spec=spec,
            params_np=params_np,
            ref_output=ref_output,
            xla_device=xla_device,
            iterations=iterations,
            warmup=warmup,
            trials=trials,
            inject_delay_ms=inject_delay_ms,
            verify_correctness=verify_correctness,
            xprof_trace_dir=xprof_trace_dir,
        )
        accel_meta = {
            "backend": "tpu-torch-xla",
            "device_kind": device_kind,
            "device_count": txla_meta.get("device_count", 1),
            "pjrt_device": txla_meta.get("pjrt_device"),
            "runtime_versions": {"torch": str(torch.__version__), "torch_xla": txla_ver},
        }
        sync_desc = "xm.mark_step() + xm.wait_device_ops() on every timed step"

    agg = aggregate_trials(trial_records)
    first_startup = trial_records[0]["startup_overhead"]
    status = STATUS_PASS if outputs_ok else STATUS_FAIL
    status_reason = None if outputs_ok else (corr.get("reason") or "TPU correctness check failed")

    experiment_meta.update(
        {
            "timing_synchronization": sync_desc,
            "startup_overhead": {
                **first_startup,
                "warmup_iterations_total": warmup,
            },
            "extended_metrics": agg["extended_metrics"],
            "memory": mem_tel,
            "accelerator": accel_meta,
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
        "correctness": corr,
        "metrics": strict_v1_metrics(agg["metrics"]) if outputs_ok else None,
    }
    if status_reason:
        report["status_reason"] = status_reason
    return report
