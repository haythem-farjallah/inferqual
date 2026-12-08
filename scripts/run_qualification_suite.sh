#!/usr/bin/env bash
set -euo pipefail

# Reproducible local InferQual qualification suite runner.
# Runs discovery, CPU benchmarks, CUDA GPU benchmarks (if present), TPU check (NOT_RUN if absent),
# NUMA locality check (NOT_RUN if <2 nodes), CPU contention A/B, and Go gate validation.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/evidence/accelerators}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRIALS="${TRIALS:-5}"

mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

echo "==> [1/7] Hardware & runtime discovery"
"${PYTHON_BIN}" -m benchmarks.discovery --output "${OUT_DIR}/discovery.json" >/dev/null

echo "==> [2/7] CPU qualification (MLP + MatMul + Transformer, ${TRIALS} trials)"
"${PYTHON_BIN}" benchmarks/inference.py \
  --device cpu --workload mlp --batch 32 --width 256 --threads 2 \
  --iterations 200 --warmup 30 --trials "${TRIALS}" \
  --output "${OUT_DIR}/cpu-mlp-fp32.json"

"${PYTHON_BIN}" benchmarks/inference.py \
  --device cpu --workload matmul --batch 256 --width 256 --threads 2 \
  --iterations 100 --warmup 20 --trials "${TRIALS}" \
  --output "${OUT_DIR}/cpu-matmul-fp32.json"

"${PYTHON_BIN}" benchmarks/inference.py \
  --device cpu --workload transformer --batch 16 --width 256 --seq-len 16 --threads 2 \
  --iterations 100 --warmup 20 --trials "${TRIALS}" \
  --output "${OUT_DIR}/cpu-transformer-fp32.json"

"${PYTHON_BIN}" benchmarks/inference.py \
  --device cpu --workload mlp --batch 32 --width 256 --threads 2 \
  --iterations 200 --warmup 30 --trials 1 --inject-delay-ms 5 \
  --output "${OUT_DIR}/cpu-mlp-injected-delay.json"

echo "==> [3/7] CUDA GPU qualification (no silent CPU fallback)"
"${PYTHON_BIN}" benchmarks/inference.py \
  --device cuda --workload mlp --batch 32 --width 256 \
  --iterations 200 --warmup 30 --trials "${TRIALS}" \
  --allow-not-run \
  --output "${OUT_DIR}/cuda-mlp-fp32.json"

"${PYTHON_BIN}" benchmarks/inference.py \
  --device cuda --workload matmul --batch 1024 --width 1024 \
  --iterations 100 --warmup 20 --trials "${TRIALS}" \
  --allow-not-run \
  --output "${OUT_DIR}/cuda-matmul-fp32.json"

"${PYTHON_BIN}" benchmarks/inference.py \
  --device cuda --workload transformer --batch 16 --width 256 --seq-len 16 \
  --iterations 100 --warmup 20 --trials "${TRIALS}" \
  --allow-not-run \
  --output "${OUT_DIR}/cuda-transformer-fp32.json"

echo "==> [4/7] TPU/XLA qualification check (no silent CPU fallback)"
"${PYTHON_BIN}" benchmarks/inference.py \
  --device xla --tpu-backend auto --workload matmul --batch 1024 --width 1024 \
  --iterations 100 --warmup 20 --trials "${TRIALS}" \
  --allow-not-run \
  --output "${OUT_DIR}/tpu-xla-matmul.json"

echo "==> [5/7] NUMA locality protocol"
"${PYTHON_BIN}" -m benchmarks.numa.locality \
  --workload mlp --batch 32 --width 512 --threads 2 \
  --iterations 100 --warmup 20 --trials "${TRIALS}" \
  --allow-not-run \
  --output "${OUT_DIR}/numa-locality.json"

echo "==> [6/7] Safe CPU contention A/B experiment (cpu-noise)"
"${PYTHON_BIN}" -m benchmarks.contention \
  --mode cpu-noise --workload mlp --batch 32 --width 512 --threads 2 \
  --iterations 120 --warmup 20 --trials "${TRIALS}" --noise-workers 2 \
  --output "${OUT_DIR}/cpu-contention-ab.json" \
  --baseline-out "${OUT_DIR}/cpu-contention-baseline.json" \
  --candidate-out "${OUT_DIR}/cpu-contention-candidate.json"

echo "==> [7/7] Go gate compatibility checks"
if command -v go >/dev/null 2>&1; then
  TMP_GATE_BIN="$(mktemp)"
  trap 'rm -f "${TMP_GATE_BIN}"' EXIT
  go build -o "${TMP_GATE_BIN}" ./cmd/inferqual
  set +e
  "${TMP_GATE_BIN}" --baseline "${OUT_DIR}/cpu-mlp-fp32.json" --candidate "${OUT_DIR}/cpu-mlp-fp32.json" > "${OUT_DIR}/gate-cpu-self-pass.json"
  RC_PASS=$?
  "${TMP_GATE_BIN}" --baseline "${OUT_DIR}/cpu-mlp-fp32.json" --candidate "${OUT_DIR}/cpu-mlp-injected-delay.json" > "${OUT_DIR}/gate-cpu-injected-fail.json"
  RC_INJ=$?
  "${TMP_GATE_BIN}" --baseline "${OUT_DIR}/cpu-contention-baseline.json" --candidate "${OUT_DIR}/cpu-contention-candidate.json" > "${OUT_DIR}/gate-cpu-contention.json"
  RC_CONT=$?
  "${TMP_GATE_BIN}" --baseline "${OUT_DIR}/cpu-mlp-fp32.json" --candidate "${OUT_DIR}/tpu-xla-matmul.json" > "${OUT_DIR}/gate-tpu-not-run-reject.txt" 2>&1
  RC_NOTRUN=$?
  "${TMP_GATE_BIN}" --baseline "${OUT_DIR}/cpu-mlp-fp32.json" --candidate "${OUT_DIR}/cuda-mlp-fp32.json" > "${OUT_DIR}/gate-cross-device-reject.txt" 2>&1
  RC_CROSS=$?
  set -e
  echo "Gate exit codes -> self_pass=${RC_PASS} (expect 0), injected_delay=${RC_INJ} (expect 1), contention=${RC_CONT}, tpu_not_run=${RC_NOTRUN} (expect 2), cross_device=${RC_CROSS} (expect 2)"
else
  echo "Go toolchain not found; skipping gate verification."
fi

echo "Done. Artifacts written to ${OUT_DIR}"
