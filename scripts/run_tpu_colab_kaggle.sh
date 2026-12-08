#!/usr/bin/env bash
set -euo pipefail

# Reproducible TPU qualification script for Google Colab, Kaggle TPU VMs, or Cloud TPU VMs.
# Verifies real TPU hardware explicitly (no silent CPU fallback) and exports raw JSON reports.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/reports/tpu}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TPU_BACKEND="${TPU_BACKEND:-auto}"
JAX_MATMUL_PRECISION="${JAX_MATMUL_PRECISION:-highest}"
EXECUTION_CONTEXT="${EXECUTION_CONTEXT:-colab}"
TRIALS="${TRIALS:-5}"

mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

echo "==> [1/4] Discovering TPU hardware and runtime versions"
"${PYTHON_BIN}" -m benchmarks.discovery --output "${OUT_DIR}/tpu-discovery.json" >/dev/null

echo "==> [2/4] Running TPU MLP inference qualification (fp32, ${TRIALS} trials)"
"${PYTHON_BIN}" benchmarks/inference.py \
  --device xla \
  --tpu-backend "${TPU_BACKEND}" \
  --jax-matmul-precision "${JAX_MATMUL_PRECISION}" \
  --workload mlp \
  --batch 32 \
  --width 256 \
  --dtype fp32 \
  --iterations 200 \
  --warmup 30 \
  --trials "${TRIALS}" \
  --execution-context "${EXECUTION_CONTEXT}" \
  --output "${OUT_DIR}/tpu-mlp-fp32.json"

echo "==> [3/4] Running TPU GEMM matmul qualification (bf16, ${TRIALS} trials)"
"${PYTHON_BIN}" benchmarks/inference.py \
  --device xla \
  --tpu-backend "${TPU_BACKEND}" \
  --jax-matmul-precision "${JAX_MATMUL_PRECISION}" \
  --workload matmul \
  --batch 1024 \
  --width 1024 \
  --dtype bf16 \
  --iterations 100 \
  --warmup 20 \
  --trials "${TRIALS}" \
  --execution-context "${EXECUTION_CONTEXT}" \
  --xprof-trace-dir "${OUT_DIR}/xprof-matmul-bf16" \
  --output "${OUT_DIR}/tpu-matmul-bf16.json"

echo "==> [4/4] Running TPU Transformer 1-layer inference qualification (bf16, ${TRIALS} trials)"
"${PYTHON_BIN}" benchmarks/inference.py \
  --device xla \
  --tpu-backend "${TPU_BACKEND}" \
  --jax-matmul-precision "${JAX_MATMUL_PRECISION}" \
  --workload transformer \
  --batch 16 \
  --width 256 \
  --seq-len 16 \
  --dtype bf16 \
  --iterations 100 \
  --warmup 20 \
  --trials "${TRIALS}" \
  --execution-context "${EXECUTION_CONTEXT}" \
  --output "${OUT_DIR}/tpu-transformer-bf16.json"

echo "TPU qualification artifacts saved under ${OUT_DIR}"
