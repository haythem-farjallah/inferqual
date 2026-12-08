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

## Shared qualification contract v1 (stable)
Approved by the owner on 2026-12-08 and frozen as v1 for CI/Kubernetes integration on feat/ci. Implemented by `internal/gate`, `internal/selection`, `cmd/inferqual` and `cmd/qualplan`. Illustrative, test-checked examples live in `examples/contract/` (they are contract examples, not benchmark evidence). Changing anything in this section is a contract change and needs owner approval.

### General JSON rules
All four documents (benchmark report, plan, evidence, gate diagnostic) are single UTF-8 JSON objects. Readers reject: malformed or truncated JSON, trailing data, `NaN`/`Infinity` literals (emit with `allow_nan=False` in Python), duplicate object keys anywhere, and unknown keys except where stated below. Commit SHAs are full 40-character lowercase hex; digests are 64-character lowercase hex SHA-256.

### Benchmark report v1
Required: `schema_version` (1), `workload` {`model`, `batch`, `width`, `threads`, `device`, `runtime`, `hardware`, `iterations`, `warmup`} and `metrics` {`p50_ms`, `p95_ms`, `samples_per_second`}. No other keys are allowed in `workload` or `metrics`. Strings must be non-empty; `batch`, `width`, `threads`, `warmup` >= 1; `iterations` >= 2; metrics finite and > 0; `p95_ms` >= `p50_ms`.
Optional top-level keys (no others are allowed):
- `status`: `PASS` | `FAIL` | `NOT_RUN` (documented extension; absent means `PASS`). `status_reason`: required, non-empty, when status is not `PASS`. A non-PASS report must still contain a `workload` object, but its values and `metrics` (may be `null`) are not validated, and it is never compared: a NOT_RUN candidate is invalid input (exit 2), a FAIL candidate fails (exit 1), a non-PASS baseline is invalid (exit 2).
- `environment`, `provenance`, `experiment`: free-form objects for the compare gate. Release evidence additionally requires `provenance.git_commit` (full 40-hex SHA) and `provenance.git_dirty` explicitly `false` (see Evidence).
- `correctness`: object; interpreted keys `checked` (bool), `passed` (bool or null), `finite_outputs` (bool), `reason` (string); other keys belong to the benchmark side and are ignored. `checked: false` means not evaluated. When `checked` is true or absent, `passed` must be a bool. `passed: false` or `finite_outputs: false` is a correctness failure: the candidate fails (exit 1) and a baseline is invalid (exit 2).

Workload identity (pending confirmation with the Python benchmarks owner): comparability is decided by exactly the nine `workload` fields above. All must match between baseline and candidate except `runtime`, which may differ only with `-allow-change runtime`. `device` and `hardware` can never be allowed to change; device classes (`cpu`; `cuda*`/`gpu*`/`rocm*`/`hip*` = gpu; `tpu*` = tpu; `xla*` = xla, not assumed TPU) are never comparable with each other. Environment details (OS, kernel, driver, Python, topology) stay in `environment` and are not part of identity until agreed.

### Compare gate (`inferqual -baseline B -candidate C`)
Limits are percentages: `-max-p95-regression` (default 25, range 0–1000), `-max-throughput-regression` (default 20, range 0–100), `-max-p50-regression` (only gated when given, range 0–1000). A regression equal to its limit passes (1e-9 percentage-point tolerance for float rounding); strictly greater fails. Default stdout is unchanged from v0.1. `-require-correctness` makes a candidate without `checked: true`/`passed: true` correctness invalid (exit 2). `-report FILE` writes a gate diagnostic: `command`, `verdict` (PASS|FAIL|INVALID), `exit_code`, `qualifying`, `inputs`, `input_sha256` {baseline, candidate}, `workload` (candidate), `policy`, `errors`, `mismatches`, `allowed_changes`, `checks`, `failures`. `qualifying` is true only for a PASS under `-require-correctness`: a legacy compare PASS is a regression-gate result, not workload qualification.

### Plan (`qualplan -base BASE_SHA -head CANDIDATE_SHA`)
```json
{"schema_version": 1, "base_sha": "<40 hex>", "candidate_sha": "<40 hex>",
 "required": ["unit", "cpu"], "reasons": {"unit": ["path"], "cpu": ["path"]},
 "plan_sha256": "<64 hex>"}
```
Suites are `unit`, `cpu`, `numa`, `gpu`, `tpu`, `kubernetes` (`selection.Suites()`). `required` is non-empty, duplicate-free and known; every required suite has reasons and no other suite does. `plan_sha256` is the SHA-256 of the canonical plan bytes: the compact Go `encoding/json` encoding of the plan without `plan_sha256`, keys in the order `schema_version, base_sha, candidate_sha, required, reasons`, `reasons` keys sorted, no HTML escaping, no whitespace, no trailing newline. Consumers should copy `plan_sha256` from the plan rather than recompute it; `inferqual release` recomputes and rejects a mismatch.

### Evidence (written by CI)
```json
{"schema_version": 1, "base_sha": "<plan base_sha>", "candidate_sha": "<plan candidate_sha>",
 "plan_sha256": "<plan plan_sha256>",
 "suites": [
   {"suite": "cpu", "status": "PASS", "artifacts": [
      {"path": "artifacts/cpu/baseline.json", "sha256": "<64 hex>", "kind": "baseline_report"},
      {"path": "artifacts/cpu/candidate.json", "sha256": "<64 hex>", "kind": "benchmark_report"},
      {"path": "artifacts/cpu/gate.json", "sha256": "<64 hex>", "kind": "gate_diagnostic"}]},
   {"suite": "gpu", "status": "UNAVAILABLE", "reason": "no CUDA device on the runner"}]}
```
- `status`: `PASS` | `FAIL` | `NOT_RUN` | `UNAVAILABLE` | `ERROR` (exact case). `reason` is required for every status except PASS. At most one record per suite; unknown suites are invalid.
- `artifacts`: required (at least one) for PASS, optional otherwise. `sha256` is the SHA-256 of the file's exact bytes. Every listed artifact is hash-checked for every status. `kind`:
  - `benchmark_report`: a v1 report measured at `candidate_sha`;
  - `baseline_report`: the v1 report the gate compared against;
  - `gate_diagnostic`: `inferqual -report` output of the compare gate;
  - `go_test_json`: `go test -json` output (one JSON event per line);
  - `k8s_job`: final `kubectl get job NAME -o json` (the object with `status`, not the submitted manifest);
  - `log`: anything else; hash-checked only, never sufficient for a PASS.
- Paths are relative, slash-separated, without `.`/`..` segments or a leading `/`, and resolve against the artifact root: the evidence file's directory, or `inferqual release -artifact-root DIR`. The root itself is resolved once; a symbolic link at any component below it, or a non-regular file, is rejected.
- Run reports (`benchmark_report`, `baseline_report`) must be valid PASS reports with `correctness` `checked`, `passed` and `finite_outputs` all true, `provenance.git_commit` a full 40-hex SHA, and `provenance.git_dirty` present and the JSON boolean `false` (absent, `null`, a string or `true` is rejected: an unknown tree state is not a clean one). A `benchmark_report` must have `git_commit` == `candidate_sha`. A `baseline_report` must have `git_commit` != `candidate_sha`; it may be `base_sha` or an older reviewed baseline revision, because approved baselines are not necessarily re-measured at the merge base.
- What a PASS needs, per suite (other artifacts may be added as `log`):
  - `cpu`, `gpu`, `tpu`: exactly one `baseline_report`, one `benchmark_report` and one `gate_diagnostic`, and no `k8s_job`. The candidate's device class must match the suite (`tpu*` for tpu; `xla*` is not accepted). The diagnostic must be a compare `PASS`, `exit_code` 0, `qualifying` true, with `input_sha256.baseline` / `.candidate` equal to the two report artifacts' sha256 and `workload` equal to the candidate's. The diagnostic's verdict is not trusted on its own:
    - Trusted baseline: the `baseline_report` sha256 must be listed for that suite in the trusted baseline configuration (below). Without one, no workload suite can be accepted.
    - Recomputed decision: release re-runs the comparison on the two hash-verified reports under the diagnostic's recorded `policy` with correctness required. The recorded `max_p95_regression_percent` and `max_throughput_regression_percent` may not exceed the defaults (25, 20); a recorded `max_p50_regression_percent` and `allow_changes` (only `runtime`) are applied. Incomparable workloads or any failed check rejects the record, even when the diagnostic says PASS.
  - `unit`: at least one `go_test_json`. Each must parse line by line, contain at least one test `pass` and one package-level `pass`, no `fail` or `build-fail` event, and end every started package with `pass` or `skip`.
  - `kubernetes`: exactly one `k8s_job` (apiVersion `batch/v1`, kind `Job`, a `Complete=True` condition, no `Failed=True` condition, `status.succeeded` >= 1, `status.failed` 0) and exactly one `benchmark_report` produced by that Job.
  - `numa`: exactly one `benchmark_report` from `benchmarks/numa/locality.py` with `experiment.numa.topology.accessible_nodes` holding at least 2 distinct nodes and `experiment.numa.comparison` having finite `local_bandwidth_gbps` > 0, `remote_bandwidth_gbps` > 0 and a finite `p50_latency_penalty_percent`. Fewer than 2 nodes must be reported as NOT_RUN, never PASS.

### Trusted baseline configuration (`inferqual release -trusted-baselines FILE`)
```json
{"schema_version": 1, "baselines": {"cpu": ["<64 hex>"], "gpu": ["<64 hex>"], "tpu": ["<64 hex>"]}}
```
Lists, per workload suite, the SHA-256 of the exact bytes of every approved baseline report. Keys are only `cpu`, `gpu`, `tpu`; lists are non-empty; the same strict JSON rules apply. The file is release-owner configuration and must come from a trusted source (for example a reviewed file on the protected default branch), never from suite producers or the evidence directory. Note that a baseline written by CI with a trailing newline has a different digest from the same JSON without it; approve the bytes that are actually sealed as the `baseline_report` artifact.

### Release decision (`inferqual release -plan P -evidence E [-artifact-root DIR] [-trusted-baselines FILE] [-report FILE]`)
Precedence, first match wins:
1. INVALID, exit 2: malformed/duplicate-key/unknown-key plan, evidence or trusted baseline configuration, plan digest mismatch, empty plan, unknown suite, duplicate record, missing reason, bad path or digest format, or stale evidence (`base_sha`, `candidate_sha` or `plan_sha256` differ from the plan).
2. NOT_QUALIFIED, exit 1: any valid FAIL record (required or not). A FAIL whose listed artifacts do not verify is not a valid FAIL.
3. INCOMPLETE, exit 2: a required suite is missing, NOT_RUN, UNAVAILABLE or ERROR, or any record's artifacts are missing, hash-mismatched, symlinked or fail the per-suite checks above (including an unapproved baseline or a recomputed comparison that does not pass).
4. QUALIFIED, exit 0: every required suite has an accepted PASS. Records for suites not in the plan never count toward qualification. A plan alone never qualifies.

### Pending items (not part of v1 yet)
- Workload identity: the nine `workload` fields are the identity, pending confirmation with the Python benchmarks and CI owner. No new identity fields until agreed.
- Commit binding of reports produced inside container images (Kubernetes/GPU/TPU Jobs) depends on the producer recording `provenance.git_commit`; reports with a null commit are rejected.
- Artifact-root symlink checks are check-then-open (Go 1.22 has no `os.Root`); the final component is opened with `O_NOFOLLOW` on Unix. A concurrent writer able to swap directories inside the artifact root between check and open is out of scope; CI must give the release step a root that only it writes.
