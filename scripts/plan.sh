#!/usr/bin/env bash
set -euo pipefail
base=$(git rev-parse --verify --end-of-options "$1^{commit}")
head=$(git rev-parse --verify --end-of-options "$2^{commit}")
out=${3:-reports/plan}
mkdir -p "$out"
git diff --no-renames --name-only -z "$base" "$head" > "$out/paths.z"
printf '%s\n' "$base" "$head" > "$out/revisions.txt"
go run ./cmd/qualplan -base "$base" -head "$head" < "$out/paths.z" > "$out/plan.json"
