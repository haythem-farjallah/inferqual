# InferQual

Project owner: [Haythem Farjallah](https://github.com/haythem-farjallah).

An experimental AI infrastructure qualification tool: measure a repeatable PyTorch inference workload and reject candidates that exceed configurable latency or throughput regression limits. This is a CPU-tested prototype, not a production qualification system.

## Why

Infrastructure changes can degrade inference performance without breaking functional tests. InferQual separates workload measurement (Python/PyTorch) from release policy (Go), emits machine-readable evidence, and fails closed when reports cannot be compared.

## Quick start (Linux, Go 1.22+, Python with PyTorch)

```sh
python -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
go test ./...
go build -o inferqual ./cmd/inferqual
python benchmarks/inference.py --output reports/baseline.json
python benchmarks/inference.py --output reports/candidate.json --inject-delay-ms 5
./inferqual --baseline reports/baseline.json --candidate reports/candidate.json
```

The last command is expected to return 1 because the candidate contains a deliberately injected delay. To test an actual configuration or code change, capture the candidate without the delay after applying the change, using the same benchmark configuration and test host. For a deterministic gate sanity check, compare the baseline report with itself. That checks the gate, not run-to-run repeatability.

### Gate policy

- p95 batch latency may increase by at most 25% (configurable).
- Throughput may decrease by at most 20% (configurable).
- Comparability: matching model, batch size, width, threads, device, runtime version, hardware model, iterations and warmup. This is intentionally strict; it does not yet support testing runtime upgrades or comparing different hardware. Host identity, power settings, contention and other environmental factors still need experimental control.
- Exit codes: 0 pass, 1 regression, 2 invalid input or incomparable reports.

Example: `./inferqual --baseline reports/baseline.json --candidate reports/candidate.json --max-p95-regression 15 --max-throughput-regression 10`.

### Benchmark methodology

A two-layer FP32 MLP with synthetic inputs, fixed seed, warmup and 200 timed batches by default. Reports p50 and nearest-rank p95 batch latency, plus samples/second calculated over the sum of measured batch durations. CUDA timing synchronizes the device; CUDA is implemented but not yet tested. This is a microbenchmark, not a production LLM workload. The injected delay simulates a slowdown and does not establish a real hardware fault. Absolute numbers depend on host and conditions; thresholds are prototype defaults rather than statistically derived production limits.

## Verification

See `examples/` for actual local CPU results and Go test output. A baseline self-comparison returned 0; an injected 5 ms delay returned 1. These are framework validation results, not a claimed performance improvement. The included GitHub Actions workflow is configured to reproduce the smoke test, but has not yet been executed on GitHub.

## Roadmap

1. Run repeated A/B trials on a dedicated Linux host; characterize noise and select statistically justified thresholds.
2. Integrate Kubernetes Jobs and record pod/node resource constraints, CPU affinity, NUMA placement and hardware inventory.
3. Run actual CPU contention and resource-limit experiments; add workload correctness checks and reproducible fault scenarios.
4. Validate CUDA on real hardware; extend to a realistic inference model and track memory utilization.
5. Add candidate build provenance, artifact promotion gates, release qualification reports and test coverage mapping.

## Layout

- `benchmarks/inference.py` — workload runner and JSON report
- `internal/gate/` — comparison policy and tests
- `cmd/inferqual/` — CLI
- `.github/workflows/qualification.yml` — CI smoke-test configuration
- `examples/` — locally generated evidence

## Current status

CPU smoke evidence is included. CUDA is unverified; TPU, Kubernetes and automated accelerator qualification are planned. See [SPEC.md](SPEC.md) for acceptance criteria.

## Change-based qualification planning (Phase 1)

```sh
# Compare two actual commits (disable rename detection to include old and new paths).
git diff --name-only --no-renames -z BASE HEAD | go run ./cmd/qualplan
# Example of a proposed TPU and NUMA code change:
printf 'benchmarks/tpu/runner.py\0benchmarks/numa/locality.py\0' | go run ./cmd/qualplan
```

The planner emits JSON with required suite names and reasons. A shared or unknown file requires all six suites; isolated backend changes select dependent suites. The backend paths in the example are planned interfaces, not implemented hardware runners. Invalid or empty path input fails with exit code 2. The planner does not run tests, verify hardware availability, or authorize releases. CI enforcement of per-suite evidence is still pending. See `evidence/phase1/` for the local Go verification and sample plan.
