// Package selection selects qualification suites from changed repository paths.
// It plans tests; it does not execute or certify them.
package selection

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"path"
	"sort"
	"strings"
)

// Full hardware suites are intentionally selected for unknown changes.
var suites = []string{"unit", "cpu", "numa", "gpu", "tpu", "kubernetes"}

// Suites returns every known suite name in plan order.
func Suites() []string { return append([]string(nil), suites...) }

// Plan is a qualification plan. The binding fields (schema_version, base_sha,
// candidate_sha, plan_sha256) are set by qualplan; Select leaves them empty.
type Plan struct {
	SchemaVersion int                 `json:"schema_version,omitempty"`
	BaseSHA       string              `json:"base_sha,omitempty"`
	CandidateSHA  string              `json:"candidate_sha,omitempty"`
	Required      []string            `json:"required"`
	Reasons       map[string][]string `json:"reasons"`
	PlanSHA256    string              `json:"plan_sha256,omitempty"`
}

// IsCommitSHA reports whether s is a full 40-character lowercase hex git SHA.
func IsCommitSHA(s string) bool { return isHex(s, 40) }

// IsSHA256 reports whether s is a 64-character lowercase hex digest.
func IsSHA256(s string) bool { return isHex(s, 64) }

func isHex(s string, n int) bool {
	if len(s) != n {
		return false
	}
	for _, c := range s {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

// Digest returns the lowercase hex SHA-256 of the plan's canonical bytes: the
// compact encoding/json serialization of the plan with plan_sha256 removed
// (key order schema_version, base_sha, candidate_sha, required, reasons;
// reasons keys sorted; no HTML escaping; no whitespace; no trailing newline).
func (p Plan) Digest() (string, error) {
	p.PlanSHA256 = ""
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(p); err != nil {
		return "", err
	}
	sum := sha256.Sum256(bytes.TrimSuffix(buf.Bytes(), []byte("\n")))
	return hex.EncodeToString(sum[:]), nil
}

// Select accepts normalized repository-relative paths. The caller must supply
// both old and new paths for renames (or use git diff --no-renames).
// An empty or invalid path set cannot silently produce an empty plan.
func Select(paths []string) (Plan, error) {
	if len(paths) == 0 {
		return Plan{}, fmt.Errorf("no changed paths supplied")
	}
	p := Plan{Reasons: map[string][]string{}}
	add := func(s, f string) {
		for _, old := range p.Reasons[s] {
			if old == f {
				return
			}
		}
		p.Reasons[s] = append(p.Reasons[s], f)
	}
	all := func(f string) {
		for _, s := range suites {
			add(s, f)
		}
	}
	for _, f := range paths {
		if f == "" || strings.ContainsAny(f, "\\\x00\r\n") || strings.HasPrefix(f, "/") || f == "." || f == ".." || strings.HasPrefix(f, "../") || path.Clean(f) != f {
			return Plan{}, fmt.Errorf("invalid repository path: %q", f)
		}
		switch {
		case f == "README.md" || strings.HasPrefix(f, "docs/") && strings.HasSuffix(f, ".md"):
			add("unit", f)
		case strings.HasPrefix(f, "internal/gate/") || strings.HasPrefix(f, "cmd/inferqual/"):
			all(f) // release decisions affect every required hardware suite
		case strings.HasPrefix(f, "benchmarks/numa/"):
			for _, s := range []string{"unit", "cpu", "numa", "kubernetes"} {
				add(s, f)
			}
		case strings.HasPrefix(f, "benchmarks/gpu/"):
			for _, s := range []string{"unit", "cpu", "gpu", "kubernetes"} {
				add(s, f)
			}
		case strings.HasPrefix(f, "benchmarks/tpu/"):
			for _, s := range []string{"unit", "cpu", "tpu", "kubernetes"} {
				add(s, f)
			}
		default:
			all(f) // shared workloads, runtime, CI, selectors, unknown files
		}
	}
	for _, s := range suites {
		if len(p.Reasons[s]) > 0 {
			p.Required = append(p.Required, s)
			sort.Strings(p.Reasons[s])
		}
	}
	return p, nil
}
