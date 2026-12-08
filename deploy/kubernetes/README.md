# Reproduce qualification

Run these commands from the repository root with Go 1.22.12, Python 3.12, Bash and Git. For the Kubernetes smoke, put kind, kubectl and Docker on PATH. The CPU image downloads the existing CPU-only PyTorch dependency. Allow sufficient disk space for both the kind node and the image.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.2.6
scripts/check.sh
python benchmarks/inference.py --output reports/cpu.json
reports/check/inferqual --baseline reports/cpu.json --candidate reports/cpu.json
scripts/plan.sh origin/main HEAD
scripts/kind-smoke.sh "reports/kind-$(date +%s)"
```

The planner requires two commits with a nonempty path diff. Its embedded plan digest comes from qualplan, which receives the full base and candidate commit SHAs.

PR checks use GitHub's tested merge commit and the PR base. Pushes compare the event's before and after revisions. The first push of a branch examines the full tree. CI always exercises both Go commands, the live CPU workload and Python tests. The planner selects the kind integration step. The unchanged fixture and the recorded injected-delay fixture in examples exercise the Go decision and process exits 0 and 1. A live report compared with itself validates the report interface. Hardware regression decisions require an independently approved, comparable baseline.

## Local Job

The kind script creates a unique cluster, uses a private kubeconfig, loads the CPU image, creates a restricted namespace and removes the cluster on exit. It switches to a short-lived namespace submitter token for server-side dry runs of the GPU and TPU Jobs and for actual CPU execution. The Job uses one CPU, a 300-second deadline and zero retries. A successful run writes the rendered Job, portable pod status, raw candidate report and Go validation decision. A failed Job returns nonzero, collects available pod status and deletes the Job. The Job TTL handles abandoned clients. An interrupted kind process may require `kind delete cluster --name NAME` using the name printed at startup.

To inspect a manifest or run in an existing namespace:

```bash
python3 scripts/kube_job.py cpu --image inferqual-ci:local
python3 scripts/kube_job.py cpu --image inferqual-ci:local --namespace "$NAMESPACE" --output reports/job-1
python3 scripts/kube_job.py gpu --image "$GPU_IMAGE_DIGEST" --count 1
python3 scripts/kube_job.py tpu --image "$TPU_IMAGE_DIGEST" --count 4 \
  --selector cloud.google.com/gke-tpu-topology=2x2x1
```

Use a fresh output directory for each execution. Accelerator images must use a digest and contain Python, the applicable runtime, the candidate benchmark tree under /app/benchmarks and scripts/job-report.py under /app/scripts. The supplied Dockerfile builds the CPU image. Profiles configure extended resources, chip count, memory and node selectors. Match these to the installed device plugin and topology. Use the updated benchmark CLI. The xla request emits tpu-jax or tpu-torch-xla on actual TPU execution. A structured unavailable report and nonzero exit block qualification.

## Manual release and accelerator execution

A maintainer dispatches the whole release on the protected default branch. Every selected suite executes in the same workflow run attempt. A GitHub-hosted submitter uses kubectl against existing fixed-capacity GPU or TPU nodes. No persistent self-hosted GitHub runner is needed. Make the cluster API reachable from the approved submitter. Disable node auto-provisioning and scale-up for the qualification workload.

Configure repository variable `QUAL_RELEASE_BASE` with the full SHA of the approved previous release, an ancestor of the candidate, and repository variable `QUAL_TRUSTED_BASELINES_JSON` with the owner-approved baseline allowlist JSON (`{"schema_version": 1, "baselines": {"cpu": ["<sha256>"], ...}}`) passed to `inferqual release -trusted-baselines`. Without `QUAL_TRUSTED_BASELINES_JSON`, `inferqual release` fails closed and rejects workload suites (`cpu`, `gpu`, `tpu`). Protect the default branch and workflow changes. Configure environments named `qualification-<suite>` for the selected suites. Restrict deployment branches to the protected default branch and require reviewers for hardware environments. Keep cluster credentials exclusively in their respective environments. Pre-create a dedicated namespace and bind the namespace Role to its submitter. Enforce admission rules for allowed image digests and service accounts, restricted pod security, quotas and network policy. Job creation indirectly grants pod creation.

| Environment setting | Value |
| --- | --- |
| QUAL_BASELINE_JSON | Reviewed, independent baseline with matching hardware, runtime and workload in the CPU, GPU or TPU environment |
| QUAL_IMAGE | GPU or TPU image pinned by digest with the matching accelerator runtime, updated CLI and report wrapper |
| QUAL_IMAGE_REVISION | Candidate SHA verified against the image digest by the trusted publisher |
| QUAL_NAMESPACE | Dedicated namespace on the existing cluster |
| QUAL_ACCELERATOR_COUNT | Optional chip or GPU count override |
| QUAL_NODE_SELECTORS | Optional newline-separated key=value placement overrides |
| QUAL_KUBECONFIG | Environment secret with namespace-scoped credentials and trusted CA |

```bash
gh workflow run accelerator.yml --ref main
```

Use **Re-run all jobs** for a retry. Artifacts from another attempt, PR, workflow or revision are ineligible. A selected NUMA suite currently emits NOT_RUN. An unavailable baseline, cluster, device or report blocks release. Hosted CPU model variability may require a compatible baseline before CPU release qualification can succeed.

## Release evidence

The producer archives the suite output with its file hashes, candidate SHA, Go-generated plan digest, repository, workflow revision/ref, environment, run ID and attempt. The collector regenerates the plan from the approved base, reads GitHub's run/attempt and job metadata, and fetches only the named artifact from that run. It checks GitHub's archive SHA-256, the member inventory and hashes, and the producer context. The receipt records the artifact and job IDs. SHA-256 provides integrity; provenance depends on GitHub and the reviewed default-branch workflow, environment controls, image publisher and approved baseline.

The collector writes core schema v1 with `base_sha`, `candidate_sha`, `plan_sha256` and `suites`. Artifact kinds match the Go release validator: `go_test_json` (`go test -json`) for `unit`, `benchmark_report` + `baseline_report` (distinct commit revision) + `gate_diagnostic` for `cpu`/`gpu`/`tpu`, and `benchmark_report` + final `k8s_job` (`Complete=True`, `succeeded >= 1`) for `kubernetes`. Container images embed `INFERQUAL_GIT_COMMIT` and `INFERQUAL_GIT_DIRTY` at build time so containerized runs bind `provenance.git_commit` to `candidate_sha`. Transport errors become ERROR records where possible. The final release job propagates the Go exit code. A complete downloaded release artifact can be checked locally from the integrated checkout:

```bash
go build -o reports/inferqual ./cmd/inferqual
reports/inferqual release -plan reports/release/plan.json \
  -evidence reports/release/evidence.json -artifact-root reports/release \
  -trusted-baselines trusted-baselines.json \
  -report reports/release/rechecked.json
```

The release artifact contains raw reports and suite logs. Review metadata visibility and retention before enabling the workflow. The collector requires read-only contents and Actions permissions. Qualification records a decision without publishing a release.

## Verification status and hardware limitations

- **Local Kubernetes CPU smoke (`kind`)**: Verified end-to-end on a disposable `kind` cluster using the non-root, read-only root filesystem CPU image, `restricted` Pod Security Standard enforcement, namespace-scoped RBAC, server-side dry-run checks for GPU/TPU Job manifests, and strict `inferqual --require-correctness` validation.
- **GitHub Actions remote execution**: `.github/workflows/qualification.yml` has been verified on GitHub Actions PR #1 (including live `kind` Kubernetes CPU Job smoke). `.github/workflows/accelerator.yml` is contract-tested locally and requires manual `workflow_dispatch` on a protected `main` branch with configured environments and `QUAL_TRUSTED_BASELINES_JSON`; it has not yet been executed remotely.
- **GPU and TPU Kubernetes scheduling**: Server-side dry-run validation confirms Job manifest schema compliance, but live GPU (`nvidia.com/gpu`) and TPU (`google.com/tpu`) pod scheduling requires an authorized cluster with matching device plugins, fixed accelerator node pools, digest-pinned accelerator images, and independently approved baselines. Unavailable hardware remains explicitly `NOT_RUN` / `UNAVAILABLE` and blocks `QUALIFIED` release verdicts.
- **Manual Colab/Kaggle TPU runs vs CI**: Single-device TPU qualification via `notebooks/inferqual_tpu_colab.ipynb` or `scripts/run_tpu_colab_kaggle.sh` produces manual hardware evidence only and is not automated CI.
- **Physical multi-NUMA qualification**: Hosted PR runners and single-node workstations have only one NUMA node; `numa` remains explicitly `NOT_RUN` until a dedicated bare-metal multi-NUMA producer is configured.
- **Go toolchain**: `go.mod` targets `go 1.22` and both GitHub Actions workflows pin `go-version: '1.22.12'` with `GOTOOLCHAIN: local`. All Go packages use Go 1.22-compatible standard library APIs.
