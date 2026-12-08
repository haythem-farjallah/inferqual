package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/haythem-farjallah/inferqual/internal/selection"
)

const (
	base = "1111111111111111111111111111111111111111"
	head = "2222222222222222222222222222222222222222"
)

func TestRun(t *testing.T) {
	tests := []struct {
		name   string
		args   []string
		stdin  string
		code   int
		stderr string
	}{
		{"valid", []string{"-base", base, "-head", head}, "benchmarks/gpu/x.py\x00", 0, ""},
		{"missing base", []string{"-head", head}, "README.md\x00", 2, "-base must be"},
		{"missing head", []string{"-base", base}, "README.md\x00", 2, "-head must be"},
		{"short sha", []string{"-base", base[:7], "-head", head}, "README.md\x00", 2, "-base must be"},
		{"symbolic ref", []string{"-base", base, "-head", "HEAD"}, "README.md\x00", 2, "-head must be"},
		{"no NUL terminator", []string{"-base", base, "-head", head}, "README.md", 2, "NUL-delimited"},
		{"empty stdin", []string{"-base", base, "-head", head}, "", 2, "NUL-delimited"},
		{"invalid path", []string{"-base", base, "-head", head}, "../x\x00", 2, "invalid repository path"},
		{"positional", []string{"-base", base, "-head", head, "x"}, "README.md\x00", 2, "unexpected arguments"},
		{"unknown flag", []string{"-base", base, "-head", head, "-x"}, "README.md\x00", 2, "flag provided but not defined"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var out, errOut bytes.Buffer
			code := run(tt.args, strings.NewReader(tt.stdin), &out, &errOut)
			if code != tt.code || !strings.Contains(errOut.String(), tt.stderr) {
				t.Fatalf("exit %d (want %d) stderr %q", code, tt.code, errOut.String())
			}
			if code != 0 {
				return
			}
			var p selection.Plan
			if err := json.Unmarshal(out.Bytes(), &p); err != nil {
				t.Fatal(err)
			}
			d, err := p.Digest()
			if err != nil || p.PlanSHA256 != d || p.SchemaVersion != 1 || p.BaseSHA != base || p.CandidateSHA != head {
				t.Fatalf("plan not bound: %+v (digest %s)", p, d)
			}
			if strings.Join(p.Required, ",") != "unit,cpu,gpu,kubernetes" {
				t.Fatalf("required = %v", p.Required)
			}
		})
	}
}
