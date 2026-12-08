# feat/core verification logs (exploratory, not release-qualified)

These logs are the actual output of the commands they list, run on the owner's
lab machine on 2026-12-08 (UTC) against the `feat/core` working tree that was
committed on top of `8d305affa4bddc5eb17d82fb72d1af5b1663a21b`. They are
**exploratory local verification, not CI runs and not release-qualified
evidence**: no `inferqual release` run has qualified a real commit. The
`QUALIFIED` verdict in `cli.log` is for the illustrative inputs in
`examples/contract/` (placeholder SHAs, unmeasured numbers).

Absolute paths that identify the machine were redacted to `<repo>`,
`<go1.22.12 GOROOT>` and `<accelerators worktree>`.

| File | Contents |
|---|---|
| `go1.22.log` | `GOTOOLCHAIN=go1.22.12` (the `go` directive in go.mod and the CI pin): go1.22.12's `gofmt -l .`, `go vet`, `go build`, `go test -count=1 -race` (with and without `-cover`), `GOOS=windows go vet` |
| `go-current.log` | the same gofmt/vet/build/race-test run on the installed newer toolchain |
| `cli.log` | v0.1 compatibility (default compare output diffed against `examples/pass.json` / `examples/fail.json`) and `inferqual release` over every `examples/contract` evidence file, with exit codes |
| `python-schema-compat.log` | reports from the feat/accelerators working tree (read-only, uncommitted, `git_dirty: true`) run through this gate with `-require-correctness`; schema compatibility only, not release evidence |

Not run: `golangci-lint` (the installed binary cannot load the current
toolchain's export data).
