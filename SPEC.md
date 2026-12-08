# InferQual — engineering specification
Project owner: Haythem Farjallah. Started December 2026.

## Scope
A software qualification framework for AI workloads on CPU, CUDA GPU and XLA TPU. Separate measurement from decision policy. Kubernetes execution and release CI are integration layers. This is independent portfolio software, not Google internal tooling, physical server firmware qualification, or a research publication. The 2024 NER project is separate.

## Existing baseline
The v0.1 Python MLP runner and Go gate are present. CPU smoke-test evidence is in examples/. CUDA code exists but real hardware execution has not been verified. TPU, Kubernetes and remote CI are not verified. Preserve the original evidence, including its limitations.

## Architecture and interfaces
- Python runner: benchmarks/inference.py; preserve existing CLI flags and add --device xla (explicit TPU detection; no silent fallback). New modules under benchmarks/.
- Go policy: internal/gate/ and cmd/inferqual/. Exit codes 0 pass, 1 regression, 2 invalid/incomparable input. Never allow missing required tests to qualify a candidate.
- Report v1 remains readable. For initial parallel work retain workload and metrics keys and types. Add optional environment, provenance, correctness and experiment objects without breaking v1 readers. Propose any required schema revision in a separate PR before changing shared contracts.
- Existing fields: workload.model, batch, width, threads, device, runtime, hardware, iterations, warmup; metrics.p50_ms, p95_ms, samples_per_second. For TPU, device must identify actual TPU backend and hardware metadata must record actual device identity/type where available. CPU, GPU and TPU reports must not be compared as equivalent hardware.
- Separate workload identity, environment identity, candidate version and explicitly allowed change dimensions. Do not loosen comparability silently. Version-change comparisons require an explicit policy and tested guardrails.
- Kubernetes manifests under deploy/kubernetes/; CI under .github/workflows/; scripts under scripts/; immutable evidence under evidence/ with documented provenance.

## Milestone A — release-ready CPU
1. Unit tests for pass/fail/boundary, invalid/missing metrics, incompatible configurations, invalid thresholds; run go test -race ./... and go vet ./.... Add Python tests for report validation, timing, correctness, and unavailable device paths.
2. Deterministic reference inputs and weights; compare outputs against CPU reference within documented tolerance. Require finite outputs; correctness failure prevents qualification. Separate warmup/compilation and synchronized steady-state time; record precise measurement method and units.
3. Collect repeated independent trials on the same host (at least 5 per condition for initial exploratory baseline). Report median and variation; distinguish exploratory thresholds from validated production policy. Record host/runtime identity, config, revision, timestamp and raw per-trial data. Capture real CPU contention or resource-limit A/B if safe; keep injected delay labeled synthetic.
4. A verified no-change pass and a deliberately degraded failure; capture commands, output, exit codes and JSON. Hosted CI tests gate behavior deterministically, not noisy shared-runner performance.

## Milestone B — accelerator qualification
- GPU: real CUDA availability and model identification, runtime versions, synchronized timing, correctness and peak allocated/reserved memory if supported. Unavailable GPU is explicitly NOT_RUN or failure if required.
- TPU: use compatible PyTorch/XLA APIs and runtime; verify device is a real TPU rather than CPU backend; synchronize/block on execution, measure cold compilation separately from steady state, report topology/device count and runtime versions as available. Start single-device; distributed collectives are a separate optional milestone. Do not claim physical firmware/BMC/tray validation. For Colab/Kaggle manual runs export raw JSON and commands; do not call those automated CI.
- Real transformer workload optional after microbenchmark stability; use publicly downloadable pinned model revision and synthetic text, no private medical data. Do not reuse or publish old research data/code without permissions.
- Report unsupported telemetry as null/unsupported with reason, not zero. A real run is required before marking GPU/TPU verified.

## Milestone C — Kubernetes and CI
- Kubernetes Job manifests with explicit resource requests/limits, timeout, no privileged mounts, non-root where image supports it; capture pod and node metadata without exposing sensitive identifiers. Use ephemeral namespace and limited RBAC. Document kind/local CPU path; accelerator scheduling only when supported.
- Pull request CI: lint, unit/race tests, build, deterministic qualification smoke test and upload evidence. Read-only token permissions; no cloud credentials for fork PRs. No pull_request_target checkout of untrusted code.
- Accelerator CI: workflow_dispatch on trusted code, optional protected environment approval; dedicated real GPU/TPU runners or cloud jobs only with explicit provisioning and cost authorization, bounded timeout and cleanup. Avoid exposing persistent self-hosted runners to public PRs. Do not imply a passing accelerator CI run until actual remote run exists.
- Release qualification only passes when all required jobs have valid evidence; NOT_RUN must never be rendered as PASS.

## Done criteria
README explains setup, limitations, architecture, test matrix, actual measured results and reproduction commands. CI job link or explicit not run. Evidence directory includes raw JSON, test logs, environment, command and source revision. No invented numbers or badges. No new dependency or paid resource without owner approval. Keep changes small and reviewable. Add a license only after owner chooses it.

## Milestone D — change-based test selection and NUMA
Phase 1 implements `cmd/qualplan` and `internal/selection/`. Input is nonempty NUL-delimited repository-relative paths from `git diff --name-only --no-renames -z BASE HEAD`. Output lists required suites and the changed paths responsible. Plans are not results. Unknown/shared changes select all suites; paths under isolated accelerator modules select their dependent suites. Documentation-only paths select unit tests. This is a conservative prototype path policy, not a verified firmware dependency graph. No release may pass solely because a plan was emitted. A later integration must require a valid passing result for each selected suite and reject missing/unavailable evidence.

NUMA experimental protocol: discover actual node and CPU topology and allowed affinity; run only on a permitted host. On a real multi-NUMA-node machine, compare CPU-pinned local vs remote memory allocation with a fixed workload and independent repeated trials, verify placement via numastat or /proc/<pid>/numa_maps where supported, and report memory bandwidth and workload latency. For allocation fallback, separately observe node_vmstat_numa_hit/miss and counter deltas. Do not treat allocation misses as remote memory-access counts. QEMU/KVM virtual NUMA is appropriate for functionality testing, not proof of physical locality penalties. If fewer than two accessible nodes, mark the NUMA experiment NOT_RUN. Avoid global sysctl changes or host memory exhaustion. Record configuration, actual hardware and raw evidence.

TPU backend decision: choose JAX or a supported TorchTPU/PyTorch backend only after confirming official compatibility with the actual environment. Do not assume an XLA device is a TPU; verify hardware/runtime platform. Preserve the existing benchmark interface or coordinate an explicit schema change. Start with correctness and synchronized matmul/inference on one real TPU, then consider collectives/profiling. For CPU, GPU and TPU keep distinct baselines. No cloud spending without approval.
