# Executing Real TPU Benchmarks (Colab, Kaggle, Cloud TPU VM)

InferQual verifies real TPU hardware explicitly before executing `--device xla` or `--device tpu`. It supports both officially supported TPU Python runtimes:

1. **JAX (`--tpu-backend jax`)** — Recommended for Google Colab TPU, Kaggle TPU (`v3-8` / `v5e`), and Cloud TPU VMs. Verifies `jax.devices("tpu")` returns devices with `platform == "tpu"`, times AOT compilation (`lower().compile()`) separately from warmup and steady state, and synchronizes every timed step with `jax.block_until_ready()`.
2. **PyTorch/XLA (`--tpu-backend torch_xla`)** — Supported for PyTorch/XLA / TorchTPU environments. Verifies `torch_xla.runtime.device_type() == "TPU"` (refusing CPU/GPU XLA fallback), separates cold graph compilation from steady state, and synchronizes every step with `xm.mark_step()` and `xm.wait_device_ops()`.

> **Important scope note:** Manual executions on Google Colab or Kaggle provide valid single-device software qualification evidence when raw JSON reports, commands, and runtime versions are exported. Do **not** label manual Colab/Kaggle runs as automated CI, and do not claim physical server firmware/BMC/tray validation.

---

## Option 1: Google Colab (Ready-to-Run Notebook — Recommended)

Upload or open [`notebooks/inferqual_tpu_colab.ipynb`](../notebooks/inferqual_tpu_colab.ipynb) directly in [Google Colab](https://colab.research.google.com/):

1. Select **Runtime → Change runtime type → TPU** (e.g., v2-8, v5e-1, or v6e-1).
2. Run all cells in order:
   - Cell 2 performs a fail-fast TPU verification (refuses silent CPU fallback).
   - Cell 3–4 clones `feat/accelerators` and runs `benchmarks.discovery`.
   - Cell 5 executes 5-trial TPU qualification for `mlp` (FP32), `matmul` (`1024x1024` FP32 & BF16 + optional XProf trace), and `transformer` (`16x16x256` BF16) with `--execution-context colab`.
   - Cell 6 validates every report against strict v1 schema rules and prints a summary table separating `compilation_ms` from `first_call_init_ms` and steady-state latency/TFLOPS.
   - Cell 7 runs `benchmarks/tests` and downloads `inferqual-colab-tpu-evidence.zip`.

### Manual Colab Cell Commands (Alternative)

1. Open [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → TPU** (e.g., v2-8, v5e-1, or v6e-1 depending on availability).
2. Run the following cell to clone the branch, verify real TPU detection, execute MLP + MatMul qualification, and export JSON artifacts:

```bash
!git clone --branch feat/accelerators https://github.com/haythem-farjallah/inferqual.git
%cd inferqual

# Verify JAX sees a real TPU (Colab TPU runtimes pre-install JAX for TPU)
!python3 -m benchmarks.discovery --output reports/tpu-discovery.json

# Run 5-trial MLP inference qualification (FP32)
!python3 benchmarks/inference.py \
  --device xla \
  --tpu-backend jax \
  --workload mlp \
  --batch 32 \
  --width 256 \
  --dtype fp32 \
  --iterations 200 \
  --warmup 30 \
  --trials 5 \
  --execution-context colab \
  --output reports/tpu-jax-mlp-fp32.json

# Run 5-trial GEMM MatMul qualification (BF16 on TPU MXU + optional XProf trace)
!python3 benchmarks/inference.py \
  --device xla \
  --tpu-backend jax \
  --workload matmul \
  --batch 1024 \
  --width 1024 \
  --dtype bf16 \
  --iterations 100 \
  --warmup 20 \
  --trials 5 \
  --execution-context colab \
  --xprof-trace-dir reports/xprof-tpu-matmul \
  --output reports/tpu-jax-matmul-bf16.json
```

3. Download `reports/tpu-discovery.json`, `reports/tpu-jax-mlp-fp32.json`, and `reports/tpu-jax-matmul-bf16.json` (plus stdout/stderr logs) and archive them under `evidence/tpu/` with exact commands and date.

---

## Option 2: Kaggle Notebook (TPU VM v3-8 / v5e)

1. Create a Kaggle Notebook with **Accelerator → TPU VM v3-8** (or available TPU VM) and **Internet → On**.
2. Run the bundled helper script:

```bash
!git clone --branch feat/accelerators https://github.com/haythem-farjallah/inferqual.git
%cd inferqual
!EXECUTION_CONTEXT=kaggle TPU_BACKEND=auto bash scripts/run_tpu_colab_kaggle.sh reports/kaggle-tpu
```

3. Inspect `reports/kaggle-tpu/` and save the Notebook output artifacts as raw JSON evidence.

---

## Option 3: Google Cloud TPU VM (Authorized Provisioning Only)

> Do **not** provision paid Cloud TPU VMs without explicit owner cost authorization.

On an authorized Cloud TPU VM (e.g. `v5litepod-1` / `v5e-1` or `v6e-1`):

### JAX path
```sh
pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
EXECUTION_CONTEXT=cloud-tpu TPU_BACKEND=jax bash scripts/run_tpu_colab_kaggle.sh reports/cloud-tpu-jax
```

### PyTorch/XLA path
```sh
# Install the officially matched torch + torch_xla + libtpu wheels for your TPU VM image
export PJRT_DEVICE=TPU
EXECUTION_CONTEXT=cloud-tpu TPU_BACKEND=torch_xla bash scripts/run_tpu_colab_kaggle.sh reports/cloud-tpu-torch-xla
```

---

## Verifying a Genuine TPU Run

Before archiving a TPU report as verified evidence, confirm all of the following fields in the output JSON:

1. `status == "PASS"`
2. `workload.device` is `"tpu-jax"` or `"tpu-torch-xla"` (never `"cpu"` or `"cuda"`)
3. `workload.hardware` identifies the actual TPU chip family (e.g., `"TPU v2"`, `"TPU v3"`, `"TPU v5 lite"`, `"TPU v6e"`)
4. `correctness.passed == true` and `correctness.finite_outputs == true` (verified against deterministic CPU FP32 reference)
5. `experiment.startup_overhead.compilation_ms` (JAX AOT) and `experiment.startup_overhead.first_call_init_ms` are recorded separately from steady-state `metrics.p50_ms` / `metrics.p95_ms`
6. `provenance.execution_context` accurately reflects `"colab"`, `"kaggle"`, or `"cloud-tpu"`

## Viewing Optional XProf Traces

When `--xprof-trace-dir` is supplied on a TPU host, open the generated trace with OpenXLA XProf or TensorBoard profiler plugin:

```sh
xprof --port=8791 reports/xprof-tpu-matmul
```
