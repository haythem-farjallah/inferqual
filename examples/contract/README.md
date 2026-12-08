# Contract examples (not benchmark evidence)

These files illustrate the shared qualification contract v1 described in
SPEC.md. **They are not measurements.** All benchmark numbers, hardware names
and commit SHAs are illustrative placeholders:

- `base_sha` `1111…` and `candidate_sha` `2222…` are not real commits.
- Benchmark reports carry `"experiment": {"contract_example": …}` and
  hardware names ending in `(not measured)`.
- `artifacts/unit/go-test.json` and `artifacts/kubernetes/job.json` are hand-written
  in the shape of `go test -json` and `kubectl get job -o json`; they are not real runs.

The gate diagnostics (`artifacts/*/gate*.json`) and `plan.json` were produced
by running the real `inferqual` and `qualplan` binaries over these inputs, and
every `sha256` was computed from the files as stored here.
`trusted-baselines.json` approves the two illustrative baseline reports
(`artifacts/cpu/baseline.json`, `artifacts/gpu/baseline.json`) by sha256; in CI
that file is release-owner configuration, never producer output. `cmd/inferqual`
tests run `inferqual release` over every evidence file below, so the
examples cannot drift from the implementation.

| Evidence file | What it shows | Verdict | Exit |
|---|---|---|---|
| `evidence-qualified.json` | every required suite PASS with verified artifacts | QUALIFIED | 0 |
| `evidence-fail.json` | gpu is a valid FAIL (regressed candidate, gate exit 1) | NOT_QUALIFIED | 1 |
| `evidence-incomplete.json` | gpu UNAVAILABLE, kubernetes NOT_RUN | INCOMPLETE | 2 |
| `evidence-hash-mismatch.json` | unit artifact sha256 does not match the file | INCOMPLETE | 2 |
| `evidence-gate-without-correctness.json` | cpu gate ran without `-require-correctness` | INCOMPLETE | 2 |
| `evidence-stale-sha.json` | evidence `candidate_sha` differs from the plan | INVALID | 2 |

Reproduce from this directory:

```bash
printf 'benchmarks/gpu/runner.py\0' | qualplan \
  -base 1111111111111111111111111111111111111111 \
  -head 2222222222222222222222222222222222222222 > plan.json
inferqual -baseline artifacts/cpu/baseline.json -candidate artifacts/cpu/candidate.json \
  -require-correctness -report artifacts/cpu/gate.json
# the same for gpu (gate.json, and gate-regressed.json with candidate-regressed.json)
inferqual release -plan plan.json -evidence evidence-qualified.json \
  -trusted-baselines trusted-baselines.json   # exit 0
# without -trusted-baselines, cpu and gpu are not accepted: INCOMPLETE, exit 2
```

Artifact paths are relative to the evidence file's directory unless
`-artifact-root` is given. Symbolic links anywhere below the artifact root are
rejected. Release re-runs each cpu/gpu comparison from the two reports; the
gate diagnostics' own PASS is not trusted.
