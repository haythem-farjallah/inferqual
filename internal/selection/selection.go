// Package selection selects qualification suites from changed repository paths.
// It plans tests; it does not execute or certify them.
package selection

import (
	"fmt"
	"path"
	"sort"
	"strings"
)

// Full hardware suites are intentionally selected for unknown changes.
var suites = []string{"unit", "cpu", "numa", "gpu", "tpu", "kubernetes"}

type Plan struct {
	Required []string            `json:"required"`
	Reasons  map[string][]string `json:"reasons"`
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
