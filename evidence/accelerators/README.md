# Exploratory Accelerator & Hardware Evidence (`feat/accelerators`)

> **Classification: Exploratory local development evidence (NOT release-qualified).**
> These artifacts were captured on an uncommitted working tree (`git_dirty: true`, base commit `8d305af215b4b13ef289d01a3214596f0e07510a`) on a local workstation for development verification. Per `SPEC.md`, dirty-tree workstation runs are ineligible for release qualification and are preserved separately from clean-commit evidence.

Captured locally on 2026-12-08 after competing container/development processes were idle, on a physical Linux workstation (`Linux 6.8.0-151-generic`, `x86_64`). Machine-identifying DMI strings, PCI bus IDs, and personal paths are omitted/redacted from all publishable artifacts.

## Hardware & Runtime Environment

- **CPU**: `Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz` (1 socket, 4 physical cores, 8 logical threads)
- **Host Memory / NUMA**: `31,872 MiB` RAM, 1 NUMA node (`node0`, `Mems_allowed_list: 0`)
- **GPU**: `NVIDIA GeForce GTX 1650` (compute capability `7.5`, `4096 MiB` VRAM, NVIDIA Driver `580.196.07`, CUDA runtime `12.8`, cuDNN `91002`)
- **TPU**: None attached (`jax` and `torch_xla` not installed)
- **Python / PyTorch / NumPy**: Python `3.12.3`, PyTorch `2.9.1+cu128`, NumPy `2.5.5`
- **Go**: `go1.27.4`
- **Source revision**: base commit `8d305af215b4b13ef289d01a3214596f0e07510a` on branch `feat/accelerators` (`dirty: true`, uncommitted working tree awaiting review)

## Reproduction Commands

```sh
PYTHON_BIN=python3 TRIALS=5 bash scripts/run_qualification_suite.sh evidence/accelerators
python3 -m unittest discover -s benchmarks/tests -v > evidence/accelerators/python-tests.txt 2>&1
```

## Summary of Idle-Host Measurements (5 Independent Trials)

| Artifact | Status | Workload Identity (`workload.model`) | p50 (ms) | p95 (ms) | p50 CV | Throughput (`samples/s`) | Extended Throughput / Compute | First-Call Init (ms) | Compilation (ms) | Correctness `max_abs` |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| `cpu-mlp-fp32.json` | `PASS` | `mlp-2layer-fp32-seed42-v1` | 0.0825 | 0.1313 | 2.31% | 351,765.1 | 92.21 GFLOPS | 0.1317 | `null` (eager) | `0.000e+00` |
| `cpu-matmul-fp32.json` | `PASS` | `matmul-gemm-m256xk256xn256-fp32-seed42-v1` | 0.1958 | 0.2801 | 1.60% | 1,205,403.2 | 4,708.6 mat/s, 157.99 GFLOPS | 0.3424 | `null` (eager) | `0.000e+00` |
| `cpu-transformer-fp32.json` | `PASS` | `transformer-1layer-h8-s16-d256-ff512-fp32-seed42-v1` | 3.1095 | 4.3233 | 21.48% | 5,089.4 | 81,430.8 tok/s, 86.72 GFLOPS | 2.7794 | `null` (eager) | `0.000e+00` |
| `cuda-mlp-fp32.json` | `PASS` | `mlp-2layer-fp32-seed42-v1` | 0.1419 | 0.2214 | 11.89% | 200,851.9 | 52.65 GFLOPS | 60.4756 | `null` (eager) | `4.768e-07` |
| `cuda-matmul-fp32.json` | `PASS` | `matmul-gemm-m1024xk1024xn1024-fp32-seed42-v1` | 0.9517 | 1.1108 | 7.49% | 1,060,516.9 | 1,035.7 mat/s, 2.224 TFLOPS | 28.9032 | `null` (eager) | `2.012e-07` |
| `cuda-transformer-fp32.json` | `PASS` | `transformer-1layer-h8-s16-d256-ff512-fp32-seed42-v1` | 0.5296 | 0.6906 | 4.15% | 28,955.4 | 463,287.0 tok/s, 493.38 GFLOPS | 88.7724 | `null` (eager) | `1.788e-06` |
| `tpu-xla-matmul.json` | `NOT_RUN` | `matmul-gemm-m1024xk1024xn1024-fp32-seed42-v1` | `null` | `null` | — | `null` | — | — | — | not run |
| `numa-locality.json` | `NOT_RUN` | `mlp-2layer-fp32-seed42-v1` | `null` | `null` | — | `null` | — | — | — | not run |

### Real CPU Contention A/B (`cpu-contention-ab.json`, `cpu-noise`, 5 trials)

- Quiet 2-CPU pinned baseline vs 2 bounded background compute workers pinned to the same 2 CPUs (`synthetic: false`):
  - `p50` latency change: `+12.46%`
  - `p95` latency change: `+1495.19%`
  - Throughput change: `-81.96%`

### Strict Go Gate Compatibility (`go-core-compatibility.txt`)

Verified against both `feat/accelerators` and `feat/core` (`DisallowUnknownFields`, `--require-correctness`, `--max-p50-regression 25`):

- All 6 `PASS` reports (CPU & CUDA MLP, MatMul, Transformer): self-comparison exit `0`
- Synthetic delay (`cpu-mlp-injected-delay.json`): exit `1`
- Real CPU contention A/B (`cpu-contention-baseline.json` vs `cpu-contention-candidate.json`): exit `1`
- `tpu-xla-matmul.json` (`NOT_RUN`) and `numa-locality.json` (`NOT_RUN`): exit `2` (rejected)
- Cross-device (`cpu-mlp-fp32.json` vs `cuda-mlp-fp32.json`): exit `2` (rejected)

## Remaining Hardware Blockers

- **Real TPU execution**: Requires running [`notebooks/inferqual_tpu_colab.ipynb`](../../notebooks/inferqual_tpu_colab.ipynb) on Google Colab TPU, or `scripts/run_tpu_colab_kaggle.sh` on Kaggle TPU / authorized Cloud TPU VM (see [`docs/tpu-execution.md`](../../docs/tpu-execution.md)).
- **Physical multi-NUMA locality**: Requires a bare-metal Linux host with `>= 2` accessible NUMA nodes.
- **CUDA BF16**: Not natively supported on Turing cc `7.5` (`NVIDIA GeForce GTX 1650`); requires Ampere (`cc >= 8.0`) or newer GPU.
