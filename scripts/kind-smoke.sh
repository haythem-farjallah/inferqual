#!/usr/bin/env bash
set -euo pipefail
out=${1:-reports/kind}
mkdir -p "$out"
name="inferqual-$(python3 -c 'import secrets; print(secrets.token_hex(5))')"
private=$(mktemp -d)
export KUBECONFIG="$private/config"
cleanup() {
  kind delete cluster --name "$name"
  rm -f "$KUBECONFIG" "$private/inferqual"
  rmdir "$private"
}
trap cleanup EXIT
kind create cluster --name "$name" --wait 120s
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  commit=$(git rev-parse HEAD 2>/dev/null || true)
  dirty=$(test -z "$(git status --porcelain)" && echo false || echo true)
else
  commit=""
  dirty=""
fi
docker build --build-arg "INFERQUAL_GIT_COMMIT=$commit" --build-arg "INFERQUAL_GIT_DIRTY=$dirty" \
  -f deploy/kubernetes/Dockerfile -t inferqual-ci:local .
kind load docker-image --name "$name" inferqual-ci:local
kubectl create namespace "$name"
kubectl label namespace "$name" pod-security.kubernetes.io/enforce=restricted
kubectl -n "$name" apply -f deploy/kubernetes/role.yaml
kubectl -n "$name" create serviceaccount submitter
kubectl -n "$name" create rolebinding submitter --role=inferqual-submit --serviceaccount="$name:submitter"
kubectl config set-credentials submitter --token="$(kubectl -n "$name" create token submitter --duration=10m)"
kubectl config set-context --current --user=submitter
for suite in gpu tpu; do
  python3 scripts/kube_job.py "$suite" --image "example.invalid/render@sha256:$(printf '%064d' 0)" |
    kubectl -n "$name" create --dry-run=server -f - -o name
done
python3 scripts/kube_job.py cpu --image inferqual-ci:local --namespace "$name" --output "$out/job"
go build -o "$private/inferqual" ./cmd/inferqual
"$private/inferqual" --require-correctness --baseline "$out/job/candidate.json" --candidate "$out/job/candidate.json" > "$out/validation.json"
rm -f "$private/inferqual"
