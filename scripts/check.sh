#!/usr/bin/env bash
set -euo pipefail
out=${1:-reports/check}
mkdir -p "$out"
go test -count=1 ./...
go test -count=1 -race ./...
go vet ./...
go build -o "$out/" ./cmd/...
python3 -m compileall -q benchmarks scripts
python3 -m unittest discover -s scripts/tests -v
INFERQUAL_CORE_DIR="$PWD" python3 -m unittest discover -s benchmarks/tests -t . -v
"$out/inferqual" --baseline examples/baseline.json --candidate examples/baseline.json > "$out/pass.json"
rc=0
"$out/inferqual" --baseline examples/baseline.json --candidate examples/injected.json > "$out/fail.json" || rc=$?
test "$rc" = 1
python3 - "$out" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for file, expected in [('pass.json', True), ('fail.json', False)]:
    decision = json.loads((root / file).read_text())
    if decision['passed'] is not expected or not decision['checks']:
        raise SystemExit(f'unexpected gate decision in {file}')
PY
