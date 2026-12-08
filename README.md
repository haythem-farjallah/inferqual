# InferQual

[![Qualification](https://github.com/haythem-farjallah/inferqual/actions/workflows/qualification.yml/badge.svg?branch=main)](https://github.com/haythem-farjallah/inferqual/actions/workflows/qualification.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Project owner: [Haythem Farjallah](https://github.com/haythem-farjallah).

Multi-accelerator infrastructure qualification framework for CPU, CUDA GPU, and XLA/JAX TPU workloads, with performance regression detection, numerical correctness validation, Linux hardware/NUMA diagnostics, Kubernetes Job orchestration, and fail-closed release gates.

> **Scope:** Independent open-source engineering project for software-level AI infrastructure qualification. Not Google internal tooling, physical server firmware/BMC validation, or a research publication.

## Why InferQual

AI runtime, compiler, kernel, and infrastructure changes can silently degrade tail latency, introduce noisy-neighbor contention, or downgrade numerical precision (for example, Cloud TPU MXU lowering FP32 matrix multiplies to BF16 by default). InferQual addresses this by separating **deterministic workload measurement** (Python) from **fail-closed release policy** (Go), binding change-based test plans (`qualplan`) to SHA-256-verified raw evidence (`inferqual release`) so unexecuted, dirty, or numerically broken runs can never pass a release gate.

### Key Verified Findings

- **Real multi-accelerator execution:** Validated on physical Linux x86\_64 CPU (`Intel Core i5-10300H`), `NVIDIA GeForce GTX 1650` (CUDA 12.8), disposable `kind` Kubernetes, and single-chip Google Cloud TPU v5e (`TPU v5 lite`, JAX 0.6.2).
- **Resource contention detection:** Bounded CPU contention (`cpu-noise`) caused an **81.33%** throughput drop and **+1727.88%** `p95` latency regression, deterministically triggering Go gate exit code `1`.
- **GPU vs. CPU transformer speedup:** `NVIDIA GeForce GTX 1650` achieved **4.54×** higher transformer inference throughput than CPU (`31,438` vs. `6,921` sequences/s, FP32).
- **Cloud TPU v5e throughput:** Achieved **14.542 BF16 TFLOPS** on `1024×1024` GEMM and **108,951 sequences/s** (`1.74M` tokens/s, `1.856 TFLOPS`) on 1-layer BF16 transformer inference with `< 0.7%` median latency CV across 5 independent trials.
- **Numerical precision catch & fix:** InferQual caught and rejected a silent TPU FP32→BF16 precision downgrade (`max_abs_error = 3.18e-3`, `FAIL`); controlling JAX computation precision (`highest`) reduced error by **~8,900×** to `3.58e-7` without relaxing tolerances, passing all **15/15** precision-controlled TPU correctness trials (5 trials × 3 workloads).

## Architecture

- **Go decision engine & planner (`cmd/`, `internal/`)**
  - `cmd/inferqual` + `internal/gate`: Strict v1 JSON report validation (rejects unknown fields, duplicate keys, non-finite numbers, and `NOT_RUN`/`FAIL` masquerading as passing metrics), regression comparison (`--max-p95-regression`, `--max-throughput-regression`, `--max-p50-regression`, `--allow-change runtime`, `--require-correctness`), and `inferqual release` multi-suite release qualification bound to `base_sha`, `candidate_sha`, `plan_sha256`, owner-approved baselines (`-trusted-baselines`), strict `provenance.git_dirty == false`, and SHA-256-verified artifacts (`go_test_json`, `baseline_report`, `benchmark_report`, `gate_diagnostic`, `k8s_job`, `log`). Exit codes: `0` pass/qualified, `1` regression/not qualified, `2` invalid/incomparable/incomplete.
  - `cmd/qualplan` + `internal/selection`: Change-based test selector reading NUL-delimited `git diff --name-only --no-renames -z` paths and emitting SHA-256-digested plans across `unit`, `cpu`, `numa`, `gpu`, `tpu`, and `kubernetes`. Plans never qualify releases by themselves.
- **Python benchmarking & hardware qualification (`benchmarks/`)**
  - `benchmarks/discovery.py`: Linux sysfs/proc CPU topology, memory, virtualization (`physical` vs `virtual`), NUMA nodes/distances/`Mems_allowed_list`, CUDA device/driver, JAX & PyTorch/XLA TPU probing, and runtime versions.
  - `benchmarks/inference.py`, `benchmarks/workloads.py`, `benchmarks/metrics.py`, `benchmarks/schema.py`: Deterministic CPU-seeded `mlp`, `matmul`, and `transformer` workloads, CPU FP32 numerical correctness checks (`finite_outputs`, dtype tolerances), explicit separation of compilation vs first-call initialization vs warmup vs steady-state trials, and strict v1 JSON output (`allow_nan=False`).
  - `benchmarks/gpu/cuda_runner.py`: CUDA GPU qualification with synchronized wall-clock + `cuda.Event` timing, peak allocated/reserved VRAM, and pinned PCIe H2D/D2H bandwidth (no silent CPU fallback).
  - `benchmarks/tpu/xla_runner.py`: Real TPU qualification supporting official JAX (`jax.devices("tpu")` platform verification, explicit `--jax-matmul-precision` control recorded in `workload.model` and `provenance`, AOT `lower().compile()` separation, `jax.block_until_ready()`, live HBM telemetry, optional XProf trace) and PyTorch/XLA (`TPU` device verification, `xm.mark_step()` + `xm.wait_device_ops()`), with no silent CPU fallback.
  - `benchmarks/numa/locality.py`: Local-vs-remote NUMA memory bandwidth (STREAM-like FP32 Triad) and workload latency protocol with `/proc/<pid>/numa_maps` placement verification, separate `node_vmstat` allocation-fallback counter deltas, physical vs virtual NUMA distinction, and mandatory `NOT_RUN` when `< 2` accessible nodes exist.
  - `benchmarks/contention.py`: Safe bounded CPU contention (`cpu-noise`) and affinity-capping (`affinity-cap`) A/B runner emitting standalone v1 baseline and candidate reports.
- **Kubernetes & CI integration (`deploy/kubernetes/`, `.github/workflows/`, `scripts/`)**
  - Restricted-PSS, non-root (`65532:65532`), read-only root filesystem Kubernetes Jobs with limited namespace RBAC (`deploy/kubernetes/role.yaml`), final `k8s_job` status capture, and container commit binding (`INFERQUAL_GIT_COMMIT`).
  - `.github/workflows/qualification.yml`: PR/push checks (read-only `contents: read`, no `pull_request_target`, `GOTOOLCHAIN: local`, `go-version: '1.22.12'`).
  - `.github/workflows/accelerator.yml`: Trusted `workflow_dispatch` release pipeline on the protected default branch with per-suite environments, `QUAL_TRUSTED_BASELINES_JSON`, and tamper-evident same-attempt artifact collection (`scripts/release_evidence.py`).

Detailed guides: [SPEC.md](SPEC.md), [docs/accelerators.md](docs/accelerators.md), [docs/tpu-execution.md](docs/tpu-execution.md), [docs/numa-protocol.md](docs/numa-protocol.md), [deploy/kubernetes/README.md](deploy/kubernetes/README.md).

## Test Matrix & Verification Status

| Suite / Check | Status | Environment & Evidence |
| --- | --- | --- |
| Go unit, `-race`, `vet`, contract examples | **PASS** | Local Go & GitHub Actions Go 1.22.12 (`evidence/v1-integration/check.log`, `evidence/feat-core/`) |
| Python benchmark & schema tests | **PASS** | Local Linux + CUDA GTX 1650 & GitHub Actions PR CI |
| CI release evidence & K8s script tests | **PASS** | Local Linux & GitHub Actions against integrated Go CLI |
| CPU 5-trial benchmarks (`mlp`, `matmul`, `transformer`, contention A/B) | **PASS** | Physical workstation, clean commit `6b5ce796` (`evidence/v1-integration/`) |
| CUDA GPU 5-trial benchmarks (`mlp`, `matmul`, `transformer`) | **PASS** | Real `NVIDIA GeForce GTX 1650`, clean commit `6b5ce796` (`evidence/v1-integration/`) |
| Real Google Cloud TPU v5e (`TPU v5 lite`, JAX `0.6.2`) | **PASS (manual)** | Single-chip Cloud TPU v5e from pinned archive `inferqual-6b5ce796.tar.gz` (`evidence/tpu-v5e/`, TPU deleted) |
| Kubernetes CPU Job (`kind`, restricted PSS, RBAC) | **PASS** | Disposable `kind` locally (`evidence/v1-integration/kind/`) & on GitHub Actions PR #1 |
| Physical multi-NUMA locality (`>= 2` nodes) | **NOT_RUN** | Local host & CI runners have 1 NUMA node (`node0`); multi-node parsers & classification unit-tested |
| Remote GPU / TPU Kubernetes scheduling | **NOT_RUN** | Manifests validated via server-side dry-run on `kind`; live cluster scheduling requires dedicated remote hardware |
| GitHub Actions PR CI (`qualification.yml`) | **PASS** | Verified on PR #1 against `main` (all steps including live `kind` smoke) |
| GitHub Actions Release (`accelerator.yml`) | **NOT_RUN** | Requires manual `workflow_dispatch` on protected `main` with configured environments & `QUAL_TRUSTED_BASELINES_JSON` |

## Verified Benchmark Results

### 1. Local Workstation CPU, CUDA GPU & `kind` Kubernetes (`6b5ce796`)

Measured on a physical Linux workstation (`Linux 6.8.0-151-generic`, `Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz`, `31,872 MiB` RAM, `NVIDIA GeForce GTX 1650` 4 GiB, CUDA `12.8`, PyTorch `2.9.1+cu128`, Python `3.12.3`) from clean commit `6b5ce79627a15755302acc1535f2f92af7031307` (`git_dirty: false`). Raw JSON reports live in [evidence/v1-integration/](evidence/v1-integration/README.md). Earlier Phase 1 notes and gate fixtures live in [evidence/phase1/](evidence/phase1/README.md) and [examples/](examples/README.md).

| Workload (5 independent trials, FP32) | Device | p50 (ms) | p95 (ms) | p50 CV | Throughput (`samples/s`) | Compute | First-Call Init (ms) | Correctness `max_abs` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP (`32x256`, 2T) | CPU (`i5-10300H`) | 0.0805 | 0.1170 | 2.90% | 368,610.9 | 96.63 GFLOPS | 0.1490 | `0.0` |
| MatMul (`256x256`, 2T) | CPU (`i5-10300H`) | 0.1827 | 0.2215 | 2.12% | 1,345,529.2 | 176.36 GFLOPS | 0.2948 | `0.0` |
| Transformer (`16x16x256`, 2T) | CPU (`i5-10300H`) | 2.1695 | 2.8404 | 3.31% | 6,921.1 | 117.93 GFLOPS | 2.3130 | `0.0` |
| MLP (`32x256`) | CUDA (`GTX 1650`) | 0.1356 | 0.1929 | 8.65% | 226,887.5 | 59.48 GFLOPS | 49.7412 | `4.77e-07` |
| MatMul (`1024x1024`) | CUDA (`GTX 1650`) | 0.8577 | 0.9419 | 9.32% | 1,182,135.5 | 2.479 TFLOPS | 25.9604 | `2.01e-07` |
| Transformer (`16x16x256`) | CUDA (`GTX 1650`) | 0.5036 | 0.5765 | 3.54% | 31,438.0 | 535.68 GFLOPS | 80.9544 | `1.79e-06` |
| MLP (`32x256`, 1T) | `kind` K8s CPU Job | 0.1291 | 0.1708 | — | 234,945.6 | — | — | `0.0` |

- **Real CPU contention A/B (`cpu-noise`, 5 trials, `synthetic: false`)**: 2 pinned background compute workers degraded `p50` by `+5.77%`, `p95` by `+1727.88%`, and throughput by `-81.33%`, triggering Go gate exit code `1`.

### 2. Real Google Cloud TPU v5e (`TPU v5 lite`, Manual Qualification)

Measured on a single-chip **Google Cloud TPU v5e (`TPU v5 lite`)** VM (`Linux 6.5.0-1013-gcp x86_64`, `AMD EPYC 7B13` host, `16,909,336,064` bytes HBM limit, Python `3.10.12`, `jax==0.6.2`, `jaxlib==0.6.2`, `libtpu==0.0.17`, `numpy==2.2.6`) from the pinned source archive `inferqual-6b5ce796.tar.gz` (SHA-256 `bda6f28f31f76303a17ebda29ae1be0fe7a1b73eb86a45d6e8aaa69b9df2167c`, source commit `6b5ce79627a15755302acc1535f2f92af7031307`). Raw reports preserve original archive-based provenance (`git_commit: null`, `git_dirty: null`) verbatim in [evidence/tpu-v5e/](evidence/tpu-v5e/README.md). These are manual hardware qualification runs, not automated CI artifacts or approved release baselines.

| Workload | Precision | Status | p50 (ms) (CV) | p95 (ms) | Throughput | Compute | Cold AOT Compile / Cached | Correctness `max_abs` (`rmse`) | Peak HBM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP (`32x256`, trial 0) | FP32 (JAX default MXU) | **`FAIL`** | `null` *(0.1225 ext)* | `null` | `null` | *(68.07 GFLOPS ext)* | `73.86 ms` / — | **`3.18e-3`** (`7.59e-4`) | `0.66 MiB` |
| MLP (`32x256`, 5 trials) | FP32 (`highest`) | **`PASS`** | `0.1331` (`3.55%`) | `0.1442` | `237,070` samples/s | `62.15 GFLOPS` | `103.08 ms` / `0.31–0.43 ms` | **`3.58e-7`** (`6.61e-8`) | `1.22 MiB` |
| MatMul (`1024x1024`, 5 trials) | BF16 (`highest` env) | **`PASS`** | `0.1467` (`0.65%`) | `0.1545` | `6,934,178` rows/s (`6,772` mat/s) | **`14.542 TFLOPS`** | `306.03 ms` / `0.35–0.38 ms` | `5.78e-4` (`8.99e-5`) | `14.42 MiB` |
| Transformer (`16x16x256`, 8h, 5 trials) | BF16 (`highest` env) | **`PASS`** | `0.1454` (`0.70%`) | `0.1559` | **`108,951` seq/s (`1.74M` tok/s)** | **`1.856 TFLOPS`** | `484.64 ms` / `0.39–0.50 ms` | `4.08e-2` (`5.12e-3`) | `3.51 MiB` |

- **Numerical precision finding & permanent fix**: Under default JAX settings on TPU, the MXU lowers FP32 `jnp.matmul` to BF16 precision, producing `max_abs_error = 3.18e-3` (31.8x above FP32 `atol=1e-4`), which InferQual's correctness check caught and rejected (`status: "FAIL"`, `metrics: null`). Setting `JAX_DEFAULT_MATMUL_PRECISION=highest` reduced `max_abs_error` ~8,900x to `3.58e-7` (`PASS`). `benchmarks/tpu/xla_runner.py` now enforces explicit matmul precision via `--jax-matmul-precision {auto,default,high,highest}` (`auto` defaults FP32 to `highest` and BF16/FP16 to `default`) and encodes computation precision into `workload.model` (`-mp_<precision>-`) and `provenance` so runs with different precisions cannot be silently compared. **Verification boundary:** the published TPU v5e runs above were executed on physical Cloud TPU hardware from commit `6b5ce796` using `JAX_DEFAULT_MATMUL_PRECISION=highest`; the newer `--jax-matmul-precision` CLI/code path has been verified via unit and mocked-JAX regression tests and has not yet been rerun on physical TPU hardware because the TPU VM was deleted.
- **XProf trace privacy audit**: XProf trace capture succeeded during the BF16 GEMM run (`xprof_trace_enabled: true`), but raw `.trace.json.gz` / `.xplane.pb` binaries were withheld from publication because they embed ephemeral Cloud TPU VM hostnames and personal home directory source paths. See [evidence/tpu-v5e/README.md](evidence/tpu-v5e/README.md).

## Reproducibility

### Local checks, benchmarks, and Kubernetes smoke (Linux, Go 1.22+, Python 3.12+)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.2.6

# Full Go + Python unit/integration/contract suite
scripts/check.sh

# Hardware discovery & 5-trial CPU/CUDA/TPU/NUMA/contention suite
PYTHON_BIN=python3 TRIALS=5 bash scripts/run_qualification_suite.sh reports/local-suite

# Live Kubernetes CPU Job smoke on a disposable kind cluster (requires docker, kind, kubectl)
scripts/kind-smoke.sh reports/kind

# Change-based qualification planning
scripts/plan.sh origin/main HEAD reports/plan
```

### Real TPU execution (Cloud TPU VM, Google Colab, or Kaggle)

See [docs/tpu-execution.md](docs/tpu-execution.md) and [notebooks/inferqual_tpu_colab.ipynb](notebooks/inferqual_tpu_colab.ipynb). To reproduce the published `evidence/tpu-v5e/highest-precision/` workloads (which ran under `JAX_DEFAULT_MATMUL_PRECISION=highest`), explicitly pass `--jax-matmul-precision highest`:

```sh
# FP32 MLP (32x256, 5 trials)
python3 benchmarks/inference.py \
  --device xla --tpu-backend jax --jax-matmul-precision highest \
  --workload mlp --batch 32 --width 256 --dtype fp32 \
  --iterations 200 --warmup 30 --trials 5 \
  --execution-context cloud-tpu --output reports/tpu-mlp-fp32.json

# BF16 GEMM MatMul (1024x1024x1024, 5 trials)
python3 benchmarks/inference.py \
  --device xla --tpu-backend jax --jax-matmul-precision highest \
  --workload matmul --batch 1024 --width 1024 --dtype bf16 \
  --iterations 100 --warmup 20 --trials 5 \
  --execution-context cloud-tpu --output reports/tpu-matmul-bf16.json

# BF16 1-Layer Transformer (batch=16, seq=16, width=256, 5 trials)
python3 benchmarks/inference.py \
  --device xla --tpu-backend jax --jax-matmul-precision highest \
  --workload transformer --batch 16 --width 256 --seq-len 16 --dtype bf16 \
  --iterations 100 --warmup 20 --trials 5 \
  --execution-context cloud-tpu --output reports/tpu-transformer-bf16.json
```

> **Note:** The `--jax-matmul-precision` flag and `-mp_<precision>-` workload identity encoding were added after the `6b5ce796` Cloud TPU v5e runs and have been verified with mocked-JAX unit tests, not yet rerun on physical TPU hardware.

To reproduce via pinned source archive (no repository credentials required on Colab):

```sh
git archive --format=tar.gz --prefix=inferqual/ HEAD -o inferqual-source.tar.gz
sha256sum inferqual-source.tar.gz
```

## Known Limitations

- **Real TPU availability & CI**: Single-chip Cloud TPU v5e qualification succeeded manually from commit `6b5ce796` (`evidence/tpu-v5e/`); the TPU VM has been deleted. The newer `--jax-matmul-precision` implementation is covered by mocked-JAX unit/regression tests and has not yet been rerun on physical TPU hardware. Manual Cloud TPU / Colab / Kaggle runs are hardware evidence, not automated CI, and require an authorized TPU host for re-execution.
- **Physical multi-NUMA validation**: Local workstations and hosted GitHub Actions runners expose only 1 NUMA node (`node0`). `numa` remains explicitly `NOT_RUN` until executed on a bare-metal Linux host with `>= 2` accessible NUMA nodes. Virtual NUMA (QEMU/KVM) validates placement tooling only and does not prove physical interconnect latency penalties.
- **CUDA BF16**: `NVIDIA GeForce GTX 1650` (compute capability `7.5`) lacks native BF16 tensor cores; CUDA BF16 qualification requires an Ampere (`cc >= 8.0`) or newer GPU.
- **Remote release workflow (`accelerator.yml`)**: Contract-tested locally against the Go CLI, but requires manual `workflow_dispatch` on a protected `main` branch with configured environments, `QUAL_RELEASE_BASE`, and `QUAL_TRUSTED_BASELINES_JSON` after merge.
- **Unsupported telemetry**: Unavailable metrics (such as NVIDIA DCGM or unavailable TPU HBM counters) are explicitly recorded as `null` with a reason, never `0`.
- **Release qualification baselines**: Passing local self-comparisons and manual archive runs validate measurement and gate contracts; release qualification (`QUALIFIED`) requires owner-approved baselines from a distinct clean commit (`provenance.git_dirty == false`, `baseline.git_commit != candidate_sha`) listed in `-trusted-baselines`.

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Haythem Farjallah.
