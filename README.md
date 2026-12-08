# InferQual

Project owner: [Haythem Farjallah](https://github.com/haythem-farjallah).

An independent AI infrastructure software qualification framework for CPU, CUDA GPU, and XLA/JAX TPU workloads. InferQual separates deterministic workload measurement (Python) from fail-closed release policy (Go), pairs change-based test planning (`qualplan`) with SHA-256-bound evidence verification (`inferqual release`), and provides Kubernetes Job execution and CI/CD pipelines.

> **Scope:** Independent portfolio software for software-level workload qualification. Not Google internal tooling, physical server firmware/BMC validation, or a research publication.

## Architecture

- **Go decision engine & planner (`cmd/`, `internal/`)**
  - `cmd/inferqual` + `internal/gate`: Strict v1 JSON report validation (rejects unknown fields, duplicate keys, non-finite numbers, and `NOT_RUN`/`FAIL` masquerading as passing metrics), regression comparison (`--max-p95-regression`, `--max-throughput-regression`, `--max-p50-regression`, `--allow-change runtime`, `--require-correctness`), and `inferqual release` multi-suite release qualification bound to `base_sha`, `candidate_sha`, `plan_sha256`, and SHA-256-verified artifacts (`go_test_json`, `baseline_report`, `benchmark_report`, `gate_diagnostic`, `k8s_job`, `log`). Exit codes: `0` pass/qualified, `1` regression/not qualified, `2` invalid/incomparable/incomplete.
  - `cmd/qualplan` + `internal/selection`: Change-based test selector reading NUL-delimited `git diff --name-only --no-renames -z` paths and emitting SHA-256-digested plans across `unit`, `cpu`, `numa`, `gpu`, `tpu`, and `kubernetes`. Plans never qualify releases by themselves.
- **Python benchmarking & hardware qualification (`benchmarks/`)**
  - `benchmarks/discovery.py`: Linux sysfs/proc CPU topology, memory, virtualization (`physical` vs `virtual`), NUMA nodes/distances/`Mems_allowed_list`, CUDA device/driver, JAX & PyTorch/XLA TPU probing, and runtime versions.
  - `benchmarks/inference.py`, `benchmarks/workloads.py`, `benchmarks/metrics.py`, `benchmarks/schema.py`: Deterministic CPU-seeded `mlp`, `matmul`, and `transformer` workloads, CPU FP32 numerical correctness checks (`finite_outputs`, dtype tolerances), explicit separation of compilation vs first-call initialization vs warmup vs steady-state trials, and strict v1 JSON output (`allow_nan=False`).
  - `benchmarks/gpu/cuda_runner.py`: CUDA GPU qualification with synchronized wall-clock + `cuda.Event` timing, peak allocated/reserved VRAM, and pinned PCIe H2D/D2H bandwidth (no silent CPU fallback).
  - `benchmarks/tpu/xla_runner.py`: Real TPU qualification supporting official JAX (`jax.devices("tpu")` platform verification, AOT `lower().compile()` separation, `jax.block_until_ready()`, optional XProf trace) and PyTorch/XLA (`TPU` device verification, `xm.mark_step()` + `xm.wait_device_ops()`), with no silent CPU fallback.
  - `benchmarks/numa/locality.py`: Local-vs-remote NUMA memory bandwidth (STREAM-like FP32 Triad) and workload latency protocol with `/proc/<pid>/numa_maps` placement verification, separate `node_vmstat` allocation-fallback counter deltas, physical vs virtual NUMA distinction, and mandatory `NOT_RUN` when `< 2` accessible nodes exist.
  - `benchmarks/contention.py`: Safe bounded CPU contention (`cpu-noise`) and affinity-capping (`affinity-cap`) A/B runner emitting standalone v1 baseline and candidate reports.
- **Kubernetes & CI integration (`deploy/kubernetes/`, `.github/workflows/`, `scripts/`)**
  - Restricted-PSS, non-root (`65532:65532`), read-only root filesystem Kubernetes Jobs with limited namespace RBAC (`deploy/kubernetes/role.yaml`), final `k8s_job` status capture, and container commit binding (`INFERQUAL_GIT_COMMIT`).
  - `.github/workflows/qualification.yml`: PR/push checks (read-only `contents: read`, no `pull_request_target`, `GOTOOLCHAIN: local`, `go-version: '1.22.12'`).
  - `.github/workflows/accelerator.yml`: Trusted `workflow_dispatch` release pipeline on the protected default branch with per-suite environments and tamper-evident same-attempt artifact collection (`scripts/release_evidence.py`).

Detailed guides: [SPEC.md](SPEC.md), [docs/accelerators.md](docs/accelerators.md), [docs/tpu-execution.md](docs/tpu-execution.md), [docs/numa-protocol.md](docs/numa-protocol.md), [deploy/kubernetes/README.md](deploy/kubernetes/README.md).

## Test Matrix & Verification Status

| Suite / Check | Status | Environment & Evidence |
| --- | --- | --- |
| Go unit, `-race`, `vet`, contract examples | **PASS** | Local Go 1.27.4 & Go 1.22.12 (`evidence/v1-integration/check.log`, `evidence/feat-core/`) |
| Python benchmark & schema tests (37 tests) | **PASS** | Local Linux + CUDA GTX 1650 (`evidence/v1-integration/check.log`) |
| CI release evidence & K8s script tests (26 tests) | **PASS** | Local Linux against integrated Go CLI (`evidence/v1-integration/check.log`) |
| CPU 5-trial benchmarks (`mlp`, `matmul`, `transformer`, contention A/B) | **PASS** | Clean commit `6b5ce796` (`evidence/v1-integration/`) |
| CUDA GPU 5-trial benchmarks (`mlp`, `matmul`, `transformer`) | **PASS** | Real `NVIDIA GeForce GTX 1650`, clean commit `6b5ce796` (`evidence/v1-integration/`) |
| Kubernetes CPU Job (`kind`, restricted PSS, RBAC) | **PASS** | Disposable `kind v0.33.0`, clean commit `6b5ce796` (`evidence/v1-integration/kind/`) |
| Real TPU (`--device xla`, JAX / PyTorch/XLA) | **NOT_RUN** | No TPU attached locally; mocked unit tests pass. Ready-to-run Colab notebook: `notebooks/inferqual_tpu_colab.ipynb` |
| Physical multi-NUMA locality (`>= 2` nodes) | **NOT_RUN** | Local host has 1 NUMA node (`node0`); multi-node parsers & virtual/physical classification unit-tested |
| Remote GPU / TPU Kubernetes scheduling | **NOT_RUN** | Manifests validated via server-side dry-run on `kind`; live cluster scheduling requires dedicated remote hardware |
| GitHub Actions PR CI | **Verified on PR** | Executed on the integration pull request against `main` (see PR checks) |
| GitHub Actions Release (`accelerator.yml`) | **NOT_RUN** | Manual `workflow_dispatch` on protected `main` with configured environments/baselines |

## Verified Clean-Commit Benchmark Results (`6b5ce796`)

Measured on a physical Linux workstation (`Linux 6.8.0-151-generic`, `Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz`, `31,872 MiB` RAM, `NVIDIA GeForce GTX 1650` 4 GiB, CUDA `12.8`, PyTorch `2.9.1+cu128`, Python `3.12.3`) from clean commit `6b5ce79627a15755302acc1535f2f92af7031307` (`git_dirty: false`). Raw JSON reports live in [evidence/v1-integration/](evidence/v1-integration/README.md). Earlier dirty-tree exploratory runs are preserved separately in [evidence/accelerators/](evidence/accelerators/README.md), [evidence/phase1/](evidence/phase1/README.md), and [examples/](examples/README.md).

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

### Real TPU execution from Google Colab (including mobile)

See [docs/tpu-execution.md](docs/tpu-execution.md) and [notebooks/inferqual_tpu_colab.ipynb](notebooks/inferqual_tpu_colab.ipynb). Build the pinned source archive locally (no credentials needed for Colab):

```sh
git archive --format=tar.gz --prefix=inferqual/ 6b5ce79627a15755302acc1535f2f92af7031307 -o inferqual-6b5ce796.tar.gz
sha256sum inferqual-6b5ce796.tar.gz
# Expected: bda6f28f31f76303a17ebda29ae1be0fe7a1b73eb86a45d6e8aaa69b9df2167c
```

Upload `inferqual-6b5ce796.tar.gz` and `notebooks/inferqual_tpu_colab.ipynb` to Google Colab (or Google Drive), select **Runtime → Change runtime type → TPU**, and run all cells.

## Limitations

- **Real TPU hardware**: Not available locally; TPU execution requires Google Colab TPU, Kaggle TPU VM, or an authorized Cloud TPU VM. Manual Colab/Kaggle runs are hardware evidence, not automated CI.
- **Physical multi-NUMA validation**: Requires a bare-metal Linux host with `>= 2` accessible NUMA nodes. Virtual NUMA (QEMU/KVM) validates placement tooling only and does not prove physical interconnect locality penalties.
- **CUDA BF16**: `NVIDIA GeForce GTX 1650` (compute capability `7.5`) lacks native BF16 tensor cores; BF16 qualification requires an Ampere (`cc >= 8.0`) or newer GPU.
- **Unsupported telemetry**: Unavailable metrics (such as NVIDIA DCGM or unavailable TPU HBM live counters) are explicitly recorded as `null` with a reason, never `0`.
- **Release qualification baselines**: Passing local self-comparisons validate the measurement and gate contract; release qualification requires independently reviewed baselines from a distinct commit revision (`baseline.git_commit != candidate_sha`).
