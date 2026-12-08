# InferQual Accelerator Benchmarking & Hardware Qualification

This document describes the architecture, methodology, report contract, hardware limitations, and integration requirements for InferQual's Python hardware qualification modules under `benchmarks/`.

## Architectural Design & References

The qualification stack adapts key systems principles from three open-source references without blindly copying cluster-scale wrappers:

1. **GoogleCloudPlatform/cluster-health-scanner (CHS)**
   - **Preflight-first execution**: Hardware availability, driver/runtime state, and allowed CPU/NUMA affinity are discovered before executing workloads (`benchmarks/discovery.py`).
   - **Explicit status over silent fallback**: Missing or unpermitted hardware emits a machine-readable `NOT_RUN` report with an explicit `status_reason` rather than silently executing on CPU or emitting zeros.
   - **Structured evidence**: Every run captures provenance (`timestamp_utc`, `command`, `git_commit`, `git_branch`, `git_dirty`, `execution_context`), hardware/runtime inventory, and raw per-trial metrics.

2. **AI-Hypercomputer/accelerator-microbenchmarks**
   - **Subsystem isolation**: Provides compute-focused dense GEMM (`--workload matmul`) alongside MLP (`--workload mlp`) and single-layer Transformer (`--workload transformer`) inference workloads, plus bounded Host-to-Device / Device-to-Host PCIe transfer bandwidth checks on CUDA.
   - **Repeatable synchronized timing**: Separates first-call compilation/initialization (`cold_compile_ms`) and warmup (`warmup_total_ms`) from synchronized steady-state iteration timing, reporting latency percentiles (`p50_ms`, `p95_ms`, `p99_ms`), throughput (`samples_per_second`), and compute rate (`gflops`, `tflops`).

3. **OpenXLA/XProf**
   - **Compiler/runtime separation**: On XLA/TPU backends, AOT compilation (`jax.jit(...).lower(...).compile()` or first PyTorch/XLA graph trace + `mark_step`) is measured separately from steady-state execution.
   - **Blocking synchronization**: Async accelerator dispatch is synchronized on every timed step (`torch.cuda.synchronize()` + `torch.cuda.Event` on CUDA; `jax.block_until_ready()` on JAX TPU; `xm.mark_step()` + `xm.wait_device_ops()` on PyTorch/XLA).
   - **Optional trace capture**: Supports `--xprof-trace-dir` to emit XProf-compatible profiler traces on TPU environments without overhead during default steady-state runs.

## Module Layout (Aligned with `cmd/qualplan`)

Module paths align with the change-based test selector in `internal/selection/selection.go`:

- `benchmarks/schema.py` — v1 report validation, `PASS`/`FAIL`/`NOT_RUN` invariants, provenance helpers, and `unsupported_telemetry()` (`value: null` with explicit reason, never `0`).
- `benchmarks/discovery.py` — Linux sysfs/proc discovery (CPU topology, caches, `/proc/meminfo`, virtualization detection, NUMA nodes/distances/affinity, CUDA devices/drivers, JAX & PyTorch/XLA TPU probing, runtime versions).
- `benchmarks/workloads.py` — Deterministic CPU-seeded parameter/input generation (`mlp`, `matmul`, `transformer`), FLOPs formulas, and CPU FP32 reference numerical correctness verification.
- `benchmarks/metrics.py` — Nearest-rank percentiles, dispersion (`stdev`, `iqr`, `cv_percent`), GFLOPS/TFLOPS, and multi-trial median aggregation.
- `benchmarks/inference.py` — Main CLI preserving all v0.1 flags and adding `--device xla|tpu`, `--workload`, `--dtype`, `--trials`, `--tpu-backend`, `--jax-matmul-precision`, `--xprof-trace-dir`, and `--allow-not-run`.
- `benchmarks/gpu/cuda_runner.py` — CUDA GPU qualification runner (selected by `benchmarks/gpu/`).
- `benchmarks/tpu/xla_runner.py` — Real TPU qualification runner for JAX and PyTorch/XLA (selected by `benchmarks/tpu/`).
- `benchmarks/numa/locality.py` — NUMA local-vs-remote locality protocol (selected by `benchmarks/numa/`).
- `benchmarks/contention.py` — Safe bounded CPU contention (`cpu-noise`) and CPU affinity capping (`affinity-cap`) A/B runner.
- `benchmarks/tests/` — Python `unittest` suite covering schema, Go gate compatibility, discovery, workloads, CUDA/TPU no-fallback paths, NUMA, and contention.
- `notebooks/inferqual_tpu_colab.ipynb` — Ready-to-run Google Colab notebook for real TPU qualification.

## Report Schema Compatibility (Strict v1 for `internal/gate`)

All reports conform strictly to the v1 contract parsed by `internal/gate/gate.go` (`DisallowUnknownFields`):

- **Allowed top-level keys only**: `schema_version`, `status`, `status_reason` (required on `FAIL`/`NOT_RUN`, omitted on `PASS`), `workload`, `metrics`, `environment`, `provenance`, `experiment`, `correctness`.
- **Strict `workload` keys**: `model`, `batch`, `width`, `threads`, `device`, `runtime`, `hardware`, `iterations`, `warmup`. Canonical `workload.model` encodes architecture config, dtype, explicit JAX matmul computation precision (`-mp_<precision>` when running on JAX TPU), dimensions, sequence length, attention heads, FFN dim, and seed (`mlp-2layer-{dtype}[-mp_{prec}]-seed{seed}-v1`, `matmul-gemm-m{M}xk{K}xn{N}-{dtype}[-mp_{prec}]-seed{seed}-v1`, `transformer-1layer-h{H}-s{S}-d{W}-ff{F}-{dtype}[-mp_{prec}]-seed{seed}-v1`).
- **Strict `metrics` keys**: `p50_ms`, `p95_ms`, `samples_per_second` on `PASS` (finite, `> 0`, `p95_ms >= p50_ms`); `null` on `NOT_RUN` and `FAIL`.
- **Rich nested objects**: `workload_identity`, `startup_overhead` (explicitly distinguishing `compilation_ms` from `first_call_init_ms` and `warmup_total_ms`), `extended_metrics` (`p99_ms`, `mean_ms`, `gflops`, `tflops`, `tokens_per_second`, `matrices_per_second`), `memory`, `accelerator`, `trials_summary`, `trials`, and `numa` live inside `experiment`.
- **Correctness alignment**: `correctness` always emits `checked`, `passed` (`null` when `checked=false`), `finite_outputs`, and `reason` matching `internal/gate.Correctness`.
- **Privacy sanitization**: `provenance.command` converts repo paths to repo-relative form and redacts home directory paths; host DMI vendor/product strings and PCI bus IDs are omitted from publishable reports.

### Safety Invariants

1. **No silent CPU fallback**: Requesting `--device cuda`, `--device xla`, or `--device tpu` on a host without that real accelerator writes a structured `NOT_RUN` JSON report with `metrics: null` and exits with code `2` (unless `--allow-not-run` is explicitly passed for inventory/collection).
2. **`NOT_RUN` / `FAIL` cannot pass the gate**: Because `metrics` is `null` on `NOT_RUN` and `FAIL` reports, passing one to `inferqual` deterministically exits with code `2` (invalid benchmark metrics).
3. **Correctness gates qualification**: Non-finite outputs (`NaN`/`Inf`) or deviations exceeding dtype tolerances (`fp32`: `atol=1e-4, rtol=1e-4`; `fp16`/`bf16`: `atol=5e-2, rtol=2e-2`) against the deterministic CPU FP32 reference set `status: "FAIL"`, `metrics: null`, and exit code `1`.
4. **Unsupported telemetry**: Missing counters (e.g., DCGM, unavailable TPU HBM live stats) are reported as `{"supported": false, "value": null, "reason": "..."}` — never fabricated as `0`.
5. **Distinct hardware baselines**: `workload.device` distinguishes `cpu`, `cuda`, `tpu-jax`, `tpu-torch-xla`, and `cpu-numa`; Go `gate.Compare` rejects cross-device or cross-hardware comparisons.

## Execution Quick Reference

```sh
# 1. Linux hardware & runtime discovery
python3 -m benchmarks.discovery --output reports/discovery.json

# 2. CPU 5-trial qualification (MLP & MatMul)
python3 benchmarks/inference.py --device cpu --workload mlp --batch 32 --width 256 --threads 2 --iterations 200 --warmup 30 --trials 5 --output reports/cpu-mlp.json
python3 benchmarks/inference.py --device cpu --workload matmul --batch 256 --width 256 --threads 2 --iterations 100 --warmup 20 --trials 5 --output reports/cpu-matmul.json

# 3. CUDA GPU 5-trial qualification (no CPU fallback)
python3 benchmarks/inference.py --device cuda --workload mlp --batch 32 --width 256 --iterations 200 --warmup 30 --trials 5 --output reports/cuda-mlp.json
python3 benchmarks/inference.py --device cuda --workload matmul --batch 1024 --width 1024 --iterations 100 --warmup 20 --trials 5 --output reports/cuda-matmul.json

# 4. TPU qualification (requires real TPU via JAX or PyTorch/XLA; see docs/tpu-execution.md)
python3 benchmarks/inference.py --device xla --tpu-backend auto --jax-matmul-precision auto --workload matmul --batch 1024 --width 1024 --dtype bf16 --iterations 100 --warmup 20 --trials 5 --output reports/tpu-matmul.json

# 5. NUMA locality experiment (requires >= 2 accessible NUMA nodes; otherwise NOT_RUN)
python3 -m benchmarks.numa.locality --trials 5 --output reports/numa-locality.json

# 6. Safe CPU contention A/B experiment (emits standalone v1 baseline & candidate reports)
python3 -m benchmarks.contention --mode cpu-noise --trials 5 --output reports/contention.json \
  --baseline-out reports/contention-baseline.json --candidate-out reports/contention-candidate.json

# 7. Run Python test suite
python3 -m unittest discover -s benchmarks/tests -v
```

## Integration Requirements (Go Engine & CI)

- **Strict v1 & release compatibility**: Passing Python reports work directly with `cmd/inferqual` (both compare and `inferqual release`), which validates `status`, `correctness`, strict `provenance.git_dirty == false`, and `-trusted-baselines` alongside `cmd/qualplan`.
- **CI integration**:
  - PR CI (`.github/workflows/qualification.yml`) runs Go tests, `benchmarks/tests`, `scripts/tests`, deterministic gate smoke checks, and disposable `kind` Kubernetes CPU smoke without noisy shared-runner performance gating.
  - GPU, TPU, and multi-node physical NUMA suites require dedicated runners or authorized cloud jobs (`.github/workflows/accelerator.yml`); missing hardware remains visibly `NOT_RUN`, never `PASS`.
