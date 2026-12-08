# Clean-Commit Integrated Verification Evidence (`integration/v1-qualification`)

Captured on 2026-12-08 from a **clean committed checkout** (`git_commit: 6b5ce79627a15755302acc1535f2f92af7031307`, `git_dirty: false`) combining `feat/core` (`e8ae8567`), `feat/accelerators` (`4ef9f2b0`), and `feat/ci` (`c4d25585`).

> **Scope note:** These artifacts are verified clean-commit local workstation measurements and a local `kind` Kubernetes CPU Job smoke run. They are distinct from:
> - Real single-chip Cloud TPU v5e manual runs archived in `evidence/tpu-v5e/` (executed from pinned source archive `inferqual-6b5ce796.tar.gz`).
> - Early exploratory Phase 1 runs preserved in `evidence/phase1/` and gate fixtures in `examples/`.
> - Automated remote CI / approved multi-revision release qualification runs (`QUALIFIED` requires an approved independent baseline from a distinct commit revision and passing evidence for every required suite in the plan).

## Hardware & Runtime Environment

- **OS / Kernel / Arch**: `Linux 6.8.0-151-generic`, `x86_64` (physical workstation)
- **CPU**: `Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz` (1 socket, 4 physical cores, 8 logical threads)
- **Memory / NUMA**: `31,872 MiB` RAM, 1 NUMA node (`node0`, `Mems_allowed_list: 0`)
- **GPU**: `NVIDIA GeForce GTX 1650` (compute capability `7.5`, `4096 MiB` VRAM, Driver `580.196.07`, CUDA `12.8`, cuDNN `91002`)
- **TPU**: Unavailable (`jax` and `torch_xla` not installed)
- **Toolchains**: Go `1.27.4` (module `go 1.22`), Python `3.12.3`, PyTorch `2.9.1+cu128`, NumPy `2.5.5`, `kind v0.33.0`, `kubectl v1.37.2`
- **Source Commit**: `6b5ce79627a15755302acc1535f2f92af7031307` (`git_dirty: false`)

## Reproduction Commands

```sh
git checkout 6b5ce79627a15755302acc1535f2f92af7031307
bash scripts/check.sh reports/check
PYTHON_BIN=python3 TRIALS=5 bash scripts/run_qualification_suite.sh reports/clean-evidence
bash scripts/kind-smoke.sh reports/kind
```

## Verified Clean-Commit Measurements (5 Independent Trials)

| Artifact | Status | Hardware | p50 (ms) | p95 (ms) | p50 CV | Throughput (`samples/s`) | Compute | First-Call Init (ms) | Correctness `max_abs` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu-mlp-fp32.json` | `PASS` | Intel i5-10300H (2T) | 0.0805 | 0.1170 | 2.90% | 368,610.9 | 96.63 GFLOPS | 0.1490 | `0.0` |
| `cpu-matmul-fp32.json` | `PASS` | Intel i5-10300H (2T) | 0.1827 | 0.2215 | 2.12% | 1,345,529.2 | 176.36 GFLOPS | 0.2948 | `0.0` |
| `cpu-transformer-fp32.json` | `PASS` | Intel i5-10300H (2T) | 2.1695 | 2.8404 | 3.31% | 6,921.1 | 117.93 GFLOPS | 2.3130 | `0.0` |
| `cuda-mlp-fp32.json` | `PASS` | NVIDIA GTX 1650 | 0.1356 | 0.1929 | 8.65% | 226,887.5 | 59.48 GFLOPS | 49.7412 | `4.77e-07` |
| `cuda-matmul-fp32.json` | `PASS` | NVIDIA GTX 1650 | 0.8577 | 0.9419 | 9.32% | 1,182,135.5 | 2.479 TFLOPS | 25.9604 | `2.01e-07` |
| `cuda-transformer-fp32.json` | `PASS` | NVIDIA GTX 1650 | 0.5036 | 0.5765 | 3.54% | 31,438.0 | 535.68 GFLOPS | 80.9544 | `1.79e-06` |
| `kind/job/candidate.json` | `PASS` | `kind` K8s CPU Job (1T) | 0.1291 | 0.1708 | — | 234,945.6 | — | — | `0.0` |
| `tpu-xla-matmul.json` | `NOT_RUN` | unavailable | `null` | `null` | — | `null` | — | — | not run |
| `numa-locality.json` | `NOT_RUN` | single-node host | `null` | `null` | — | `null` | — | — | not run |

- **Real CPU contention A/B** (`cpu-contention-ab.json`, `cpu-noise`, 5 trials, `synthetic: false`): `p50` `+5.77%`, `p95` `+1727.88%`, throughput `-81.33%` (Go gate exit `1`).
- **Live `kind` Kubernetes Job** (`kind/job/job.json`, `kind/job/pods.json`, `kind/validation.json`): `Complete=True`, `succeeded=1`, `restricted` PSS, non-root `65532:65532`, read-only root filesystem, `provenance.git_commit == 6b5ce79627a15755302acc1535f2f92af7031307`, `git_dirty == false`, `inferqual --require-correctness` `passed: true`.
- **Integrated `scripts/check.sh` (`check.log`)**: All Go packages (unit + `-race` + `vet`), 26/26 `scripts/tests`, 37/37 `benchmarks/tests`, and deterministic gate smoke checks passed.
