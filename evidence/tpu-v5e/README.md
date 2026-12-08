# Google Cloud TPU v5e (`TPU v5 lite`) Qualification Evidence

> [!IMPORTANT]
> **Provenance & Scope Notice**
> - Executed manually on a real single-chip **Google Cloud TPU v5e (`TPU v5 lite`)** VM (`Linux 6.5.0-1013-gcp x86_64`, host CPU `AMD EPYC 7B13`, 24 logical CPUs / 12 physical cores, `16,909,336,064` bytes TPU HBM limit, Python `3.10.12`, `jax==0.6.2`, `jaxlib==0.6.2`, `libtpu==0.0.17`, `numpy==2.2.6`).
> - Executed from the pinned source archive `inferqual-6b5ce796.tar.gz` (SHA-256 `bda6f28f31f76303a17ebda29ae1be0fe7a1b73eb86a45d6e8aaa69b9df2167c`) exported from commit `6b5ce79627a15755302acc1535f2f92af7031307`.
> - Because the archive was created with `git archive` (no `.git` directory), the raw JSON reports record `provenance.git_commit: null`, `provenance.git_branch: null`, and `provenance.git_dirty: null`. Those fields are **preserved verbatim** and have **not** been fabricated into clean Git checkout metadata.
> - These reports are **manual hardware qualification evidence** only — **not** automated CI artifacts and **not** approved release baselines (`QUAL_TRUSTED_BASELINES_JSON`).
> - The Cloud TPU VM has since been deleted.

## Contents

| Path | Description | Status | SHA-256 (prefix) |
| --- | --- | --- | --- |
| [`tpu-run-environment.txt`](tpu-run-environment.txt) | Recorded archive SHA-256, source commit, env vars, and `pip freeze` | Metadata | — |
| [`default-precision-failure/tpu-discovery.json`](default-precision-failure/tpu-discovery.json) | Hardware/runtime discovery before precision override | Discovery | `0d5e37c154b7` |
| [`default-precision-failure/tpu-mlp-fp32.json`](default-precision-failure/tpu-mlp-fp32.json) | Initial FP32 MLP run under JAX default TPU MXU precision | **`FAIL`** (numerical) | `11544ad2d34d` |
| [`highest-precision/tpu-discovery.json`](highest-precision/tpu-discovery.json) | Hardware/runtime discovery under `JAX_DEFAULT_MATMUL_PRECISION=highest` | Discovery | `ef60c05c38b3` |
| [`highest-precision/tpu-mlp-fp32.json`](highest-precision/tpu-mlp-fp32.json) | 5-trial FP32 MLP (`32 x 256`) with `JAX_DEFAULT_MATMUL_PRECISION=highest` | **`PASS`** | `242fdd66201f` |
| [`highest-precision/tpu-matmul-bf16.json`](highest-precision/tpu-matmul-bf16.json) | 5-trial BF16 GEMM (`1024 x 1024 x 1024`) with XProf trace capture | **`PASS`** | `1264f5c7222d` |
| [`highest-precision/tpu-transformer-bf16.json`](highest-precision/tpu-transformer-bf16.json) | 5-trial BF16 1-layer Transformer (`batch=16, seq=16, width=256, heads=8`) | **`PASS`** | `861c3af51806` |

## Numerical Precision Investigation (Why the Initial FP32 Run Failed)

On the first Cloud TPU v5e run (default JAX environment, `JAX_DEFAULT_MATMUL_PRECISION` unset), InferQual's numerical correctness gate immediately caught and rejected a silent precision downgrade on `mlp-2layer-fp32-seed42-v1`:

| Metric | Default JAX Precision (`default-precision-failure/tpu-mlp-fp32.json`) | `JAX_DEFAULT_MATMUL_PRECISION=highest` (`highest-precision/tpu-mlp-fp32.json`) | Change |
| --- | --- | --- | --- |
| Status | **`FAIL`** (`metrics: null`) | **`PASS`** | Fixed |
| `finite_outputs` | `true` | `true` | — |
| `max_abs_error` vs CPU FP32 | **`3.1805e-3`** (31.8x over `atol=1e-4`) | **`3.5763e-7`** | **~8,893x lower** |
| `mean_abs_error` | `6.0570e-4` | `5.0937e-8` | ~11,891x lower |
| `rmse` | `7.5917e-4` | `6.6096e-8` | ~11,486x lower |
| Tolerance (`atol` / `rtol`) | `1e-4` / `1e-4` | `1e-4` / `1e-4` | Unchanged |
| Cold AOT compile (Trial 0) | `73.86 ms` | `103.08 ms` | +29.2 ms (multi-pass FP32 MXU) |
| Steady-state `p50_ms` (extended) | `0.1225 ms` (rejected, trial 0 only) | `0.1331 ms` (5-trial median) | +8.7% |

**Root cause:** On Cloud TPU, the MXU (Matrix Multiply Unit) natively executes BF16 matrix multiplies, and JAX's default `matmul` precision lowers `float32` `jnp.matmul` operations to BF16-precision MXU passes unless higher precision is requested. Setting `JAX_DEFAULT_MATMUL_PRECISION=highest` instructs XLA to use full-precision FP32 emulation on the MXU, reducing `max_abs_error` from `3.18e-3` to `3.58e-7` (well within FP32 `atol=1e-4, rtol=1e-4`) and turning the correctness gate from `FAIL` to `PASS`.

**Permanent code fix implemented in this PR:**
- `benchmarks/tpu/xla_runner.py` now resolves and passes explicit `jax.lax.Precision` (`DEFAULT` / `HIGH` / `HIGHEST`) to every `jnp.matmul(..., precision=...)` call via `--jax-matmul-precision {auto,default,high,highest}`.
- In `auto` mode (when `JAX_DEFAULT_MATMUL_PRECISION` is unset), FP32 workloads default to `highest` while reduced-precision dtypes (`bf16`, `fp16`) default to `default`.
- Computation precision is encoded into `workload.model` (`-mp_highest-` vs `-mp_default-`), `experiment.workload_identity.computation_precision`, `experiment.accelerator.computation_precision`, and `provenance.jax_matmul_precision`, preventing `inferqual` from ever comparing runs executed under different JAX matmul precisions.

> Note: Because the preserved evidence files in this directory were produced on physical TPU v5e hardware from commit `6b5ce796` *before* `--jax-matmul-precision` and the `-mp_<precision>-` suffix were added, their `workload.model` strings remain verbatim (`mlp-2layer-fp32-seed42-v1`, etc.). The new `--jax-matmul-precision` implementation has been verified via unit and mocked-JAX regression tests and has **not** yet been rerun on physical TPU hardware since the Cloud TPU VM was deleted.

## Reproduction Commands (Matching Published `highest`-Precision Evidence)

To reproduce all three published runs under the same `highest` computation precision setting on an authorized TPU host (using the updated CLI):

```sh
JAX_MATMUL_PRECISION=highest EXECUTION_CONTEXT=cloud-tpu TPU_BACKEND=jax \
  bash scripts/run_tpu_colab_kaggle.sh reports/tpu-highest
```

Or run each workload explicitly with `--jax-matmul-precision highest`:

```sh
python3 benchmarks/inference.py --device xla --tpu-backend jax --jax-matmul-precision highest \
  --workload mlp --batch 32 --width 256 --dtype fp32 --iterations 200 --warmup 30 --trials 5 \
  --execution-context cloud-tpu --output reports/tpu-mlp-fp32.json

python3 benchmarks/inference.py --device xla --tpu-backend jax --jax-matmul-precision highest \
  --workload matmul --batch 1024 --width 1024 --dtype bf16 --iterations 100 --warmup 20 --trials 5 \
  --execution-context cloud-tpu --output reports/tpu-matmul-bf16.json

python3 benchmarks/inference.py --device xla --tpu-backend jax --jax-matmul-precision highest \
  --workload transformer --batch 16 --width 256 --seq-len 16 --dtype bf16 --iterations 100 --warmup 20 --trials 5 \
  --execution-context cloud-tpu --output reports/tpu-transformer-bf16.json
```

## Verified 5-Trial TPU v5e Results (`JAX_DEFAULT_MATMUL_PRECISION=highest`)

| Workload | Precision | Status | `p50_ms` (5-trial median, CV) | `p95_ms` | Throughput | Compute | `max_abs_error` / `rmse` | Cold Compile / Cached Compile | First-Call Init / Warmup | Peak HBM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mlp` (`32 x 256`, 200 iters) | `fp32` (`highest`) | `PASS` | `0.1331 ms` (`3.55%`) | `0.1442 ms` | `237,070` samples/s | `62.15 GFLOPS` | `3.58e-7` / `6.61e-8` | `103.08 ms` / `0.31–0.43 ms` | `5.27 ms` / `3.64 ms` | `1.22 MiB` (`1,277,952 B`) |
| `matmul` (`1024 x 1024 x 1024`, 100 iters) | `bf16` | `PASS` | `0.1467 ms` (`0.65%`) | `0.1545 ms` | `6,934,178` rows/s (`6,772` mat/s) | **`14.542 TFLOPS`** (`14,542 GFLOPS`) | `5.78e-4` / `8.99e-5` | `306.03 ms` / `0.35–0.38 ms` | `5.46 ms` / `2.92 ms` | `14.42 MiB` (`15,120,384 B`) |
| `transformer` (`16 x 16 x 256`, 8h, 100 iters) | `bf16` | `PASS` | `0.1454 ms` (`0.70%`) | `0.1559 ms` | **`108,951` seq/s (`1,743,210` tok/s)** | **`1.856 TFLOPS`** (`1,856 GFLOPS`) | `4.08e-2` / `5.12e-3` | `484.64 ms` / `0.39–0.50 ms` | `7.40 ms` / `2.80 ms` | `3.51 MiB` (`3,681,792 B`) |

Key observations:
- **Compilation separation:** Trial 0 captures cold XLA AOT compilation via `jax.jit(...).lower(...).compile()` (`103.08 ms` MLP, `306.03 ms` GEMM, `484.64 ms` Transformer), cleanly separated from first-call device init (`5.27–7.40 ms`), warmup (`2.80–3.64 ms`), and steady-state latency (`~0.13–0.15 ms`). Trials 1–4 hit JAX's in-process compilation cache (`0.31–0.50 ms`).
- **Low variance:** Steady-state `p50_ms` coefficient of variation across 5 independent trials is `0.65%` for BF16 GEMM and `0.70%` for BF16 Transformer.
- **Peak compute:** The `1024 x 1024` BF16 GEMM achieved **`14.542 TFLOPS`** (`14,542.0 GFLOPS`) on a single TPU v5 lite chip (host-synchronized per step via `jax.block_until_ready`, so small-matrix dispatch overhead is included in the `0.147 ms` step time; larger matrix sizes achieve higher utilization).
- **HBM telemetry:** Live TPU HBM telemetry was collected via `tpu_device.memory_stats()` (`bytes_limit = 16,909,336,064`, `~15.75 GiB` usable HBM per chip).

## XProf Profiling Trace Privacy Audit

XProf trace capture (`--xprof-trace-dir`) succeeded during `highest-precision/tpu-matmul-bf16.json` (`experiment.xprof_trace_enabled: true`), producing both `.trace.json.gz` and `.xplane.pb` artifacts.

Before publication, an automated privacy audit inspected the raw XProf files and found that they embed:
1. The ephemeral Cloud TPU worker VM hostname in both the trace filenames and internal protobuf/JSON metadata, and
2. Absolute source file paths containing a personal home directory username inside JAX/XProf `source` and `source_stack` frame records.

Accordingly, the raw `xprof-matmul-bf16/` trace binaries are **intentionally excluded** from this public repository. All committed JSON reports and `tpu-run-environment.txt` were audited and verified free of personal home paths (`<redacted-home>/...` applied by InferQual's provenance sanitizer), hostnames, IP addresses, emails, and credentials.
