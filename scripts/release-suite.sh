#!/usr/bin/env bash
set -euo pipefail
suite=$1
out=reports/suite
mkdir -p reports
mkdir "$out"
status=ERROR
reason=""
# Only seal files produced by this suite. A failed setup leaves ERROR evidence.
finish() {
  local cand=""
  if [[ -f "$out/job/candidate.json" ]]; then
    cand="$out/job/candidate.json"
  elif [[ -f "$out/candidate.json" ]]; then
    cand="$out/candidate.json"
  fi
  if [[ "$status" == ERROR && -n "$cand" ]]; then
    if jq -e '.status == "NOT_RUN"' "$cand" >/dev/null 2>&1; then
      status=NOT_RUN
      reason=$(jq -r '.status_reason // empty' "$cand" 2>/dev/null || true)
    elif jq -e '.status == "FAIL"' "$cand" >/dev/null 2>&1; then
      status=FAIL
      reason=$(jq -r '.status_reason // empty' "$cand" 2>/dev/null || true)
    fi
  fi
  if [[ -n "$reason" ]]; then
    python3 scripts/release_evidence.py pack "$out" "$suite" "$status" "$reason"
  else
    python3 scripts/release_evidence.py pack "$out" "$suite" "$status"
  fi
}
trap finish EXIT
case "$suite" in
  unit)
    go test -json -count=1 ./... > "$out/go-test.json"
    scripts/check.sh "$RUNNER_TEMP/build" > "$out/tests.log" 2>&1
    ;;
  kubernetes)
    scripts/kind-smoke.sh "$out"
    ;;
  numa)
    status=NOT_RUN
    reason="no trusted multi-node physical NUMA producer configured"
    exit 0
    ;;
  cpu|gpu|tpu)
    go build -o "$RUNNER_TEMP/inferqual" ./cmd/inferqual
    printf '%s\n' "${BASELINE:?approved baseline required}" > "$out/baseline.json"
    if [[ "$suite" == cpu ]]; then
      candidate="$out/candidate.json"
      python3 -m benchmarks.inference --device cpu --execution-context github-actions --output "$candidate"
    else
      test "${IMAGE_REVISION:?}" = "$GITHUB_SHA"
      : "${CLUSTER_CONFIG:?}" "${NAMESPACE:?}"
      umask 077
      export KUBECONFIG="$RUNNER_TEMP/qualification-kubeconfig"
      trap 'rm -f "$KUBECONFIG"; finish' EXIT
      printf '%s' "$CLUSTER_CONFIG" > "$KUBECONFIG"
      unset CLUSTER_CONFIG
      profile=()
      if [[ -n "$ACCELERATOR_COUNT" ]]; then profile+=(--count "$ACCELERATOR_COUNT"); fi
      while IFS= read -r label; do
        if [[ -n "$label" ]]; then profile+=(--selector "$label"); fi
      done <<< "$SELECTORS"
      python3 scripts/kube_job.py "$suite" "${profile[@]}" --namespace "$NAMESPACE" --image "$IMAGE" --output "$out/job"
      candidate="$out/job/candidate.json"
    fi
    rc=0
    "$RUNNER_TEMP/inferqual" --baseline "$out/baseline.json" --candidate "$candidate" \
      --require-correctness --report "$out/compare.json" || rc=$?
    if [[ "$rc" == 1 ]]; then status=FAIL; fi
    if [[ "$rc" != 0 ]]; then exit "$rc"; fi
    ;;
  *) exit 2 ;;
esac
status=PASS
