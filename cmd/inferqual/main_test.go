package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/haythem-farjallah/inferqual/internal/gate"
)

const examples = "../../examples"

func report(mutate func(w, m map[string]any, top map[string]any)) map[string]any {
	w := map[string]any{"model": "mlp", "batch": 8, "width": 64, "threads": 1, "device": "cpu",
		"runtime": "2.10.0+cpu", "hardware": "host", "iterations": 100, "warmup": 10}
	m := map[string]any{"p50_ms": 1.0, "p95_ms": 2.0, "samples_per_second": 100.0}
	top := map[string]any{"schema_version": 1, "workload": w, "metrics": m}
	if mutate != nil {
		mutate(w, m, top)
	}
	return top
}

func writeJSON(t *testing.T, dir, name string, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return writeRaw(t, dir, name, string(b))
}

func writeRaw(t *testing.T, dir, name, body string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func runCLI(args ...string) (int, string, string) {
	var out, errOut bytes.Buffer
	code := run(args, &out, &errOut)
	return code, out.String(), errOut.String()
}

// The default output for the committed v1 examples must stay byte-identical.
func TestLegacyExamplesUnchanged(t *testing.T) {
	for _, tt := range []struct {
		candidate, golden string
		code              int
	}{
		{"baseline.json", "pass.json", 0},
		{"injected.json", "fail.json", 1},
	} {
		code, out, errOut := runCLI("--baseline", filepath.Join(examples, "baseline.json"), "--candidate", filepath.Join(examples, tt.candidate))
		want, err := os.ReadFile(filepath.Join(examples, tt.golden))
		if err != nil {
			t.Fatal(err)
		}
		if code != tt.code || out != string(want) || errOut != "" {
			t.Fatalf("%s: code=%d stderr=%q\n got: %s\nwant: %s", tt.candidate, code, errOut, out, want)
		}
	}
}

func TestCompareExitCodes(t *testing.T) {
	dir := t.TempDir()
	base := writeJSON(t, dir, "base.json", report(nil))
	write := func(name string, mutate func(w, m, top map[string]any)) string {
		return writeJSON(t, dir, name, report(mutate))
	}
	same := write("same.json", nil)
	slow := write("slow.json", func(_, m, _ map[string]any) { m["p95_ms"] = 2.6 })
	edge := write("edge.json", func(_, m, _ map[string]any) { m["p95_ms"] = 2.5; m["samples_per_second"] = 80.0 })
	p50slow := write("p50.json", func(_, m, _ map[string]any) { m["p50_ms"] = 1.5 })
	runtime := write("runtime.json", func(w, _, _ map[string]any) { w["runtime"] = "2.11.0+cpu" })
	gpu := write("gpu.json", func(w, _, _ map[string]any) { w["device"] = "cuda"; w["hardware"] = "NVIDIA L4" })
	badCorrect := write("badcorrect.json", func(_, _, top map[string]any) {
		top["correctness"] = map[string]any{"checked": true, "passed": false, "reason": "max_abs_error 0.5"}
	})
	goodCorrect := write("goodcorrect.json", func(_, _, top map[string]any) {
		top["correctness"] = map[string]any{"checked": true, "passed": true, "finite_outputs": true}
	})
	notRun := writeRaw(t, dir, "notrun.json", `{"schema_version": 1, "status": "NOT_RUN", "status_reason": "CUDA unavailable", "workload": {}, "metrics": null}`)
	failed := writeRaw(t, dir, "failed.json", `{"schema_version": 1, "status": "FAIL", "status_reason": "runner crashed", "workload": {}}`)
	nanMetric := writeRaw(t, dir, "nan.json", strings.Replace(mustJSON(t, report(nil)), `"p50_ms":1`, `"p50_ms":NaN`, 1))
	zeroMetric := write("zero.json", func(_, m, _ map[string]any) { m["samples_per_second"] = 0 })
	negMetric := write("neg.json", func(_, m, _ map[string]any) { m["p50_ms"] = -1 })
	missingField := write("missing.json", func(w, _, _ map[string]any) { delete(w, "hardware") })
	unknownTop := write("unknown.json", func(_, _, top map[string]any) { top["status_code"] = 0 })
	truncated := writeRaw(t, dir, "trunc.json", mustJSON(t, report(nil))[:50])
	empty := writeRaw(t, dir, "empty.json", "")
	nonexistent := filepath.Join(dir, "does-not-exist.json")

	tests := []struct {
		name   string
		args   []string
		code   int
		stderr string
	}{
		{"identical", []string{"-baseline", base, "-candidate", same}, 0, ""},
		{"at both limits passes", []string{"-baseline", base, "-candidate", edge}, 0, ""},
		{"p95 regression", []string{"-baseline", base, "-candidate", slow}, 1, ""},
		{"custom p95 limit absorbs regression", []string{"-baseline", base, "-candidate", slow, "-max-p95-regression", "30"}, 0, ""},
		{"p50 ungated by default", []string{"-baseline", base, "-candidate", p50slow}, 0, ""},
		{"p50 gated when flag set", []string{"-baseline", base, "-candidate", p50slow, "-max-p50-regression", "10"}, 1, ""},
		{"p50 gated at zero", []string{"-baseline", base, "-candidate", p50slow, "-max-p50-regression", "0"}, 1, ""},
		{"runtime change rejected", []string{"-baseline", base, "-candidate", runtime}, 2, `workload.runtime baseline="2.10.0+cpu" candidate="2.11.0+cpu"`},
		{"runtime change allowed", []string{"-baseline", base, "-candidate", runtime, "-allow-change", "runtime"}, 0, ""},
		{"device class never comparable", []string{"-baseline", base, "-candidate", gpu, "-allow-change", "runtime"}, 2, "device class cpu vs gpu"},
		{"allow device rejected", []string{"-baseline", base, "-candidate", gpu, "-allow-change", "runtime,device"}, 2, "can never be an allowed change"},
		{"allow unknown rejected", []string{"-baseline", base, "-candidate", same, "-allow-change", "os"}, 2, "unknown allowed-change"},
		{"negative threshold", []string{"-baseline", base, "-candidate", same, "-max-p95-regression", "-1"}, 2, "invalid policy"},
		{"NaN threshold", []string{"-baseline", base, "-candidate", same, "-max-throughput-regression", "NaN"}, 2, "invalid policy"},
		{"throughput threshold above 100", []string{"-baseline", base, "-candidate", same, "-max-throughput-regression", "101"}, 2, "invalid policy"},
		{"p95 threshold above 1000", []string{"-baseline", base, "-candidate", same, "-max-p95-regression", "1001"}, 2, "invalid policy"},
		{"non-numeric threshold", []string{"-baseline", base, "-candidate", same, "-max-p95-regression", "abc"}, 2, "invalid value"},
		{"correctness failure", []string{"-baseline", base, "-candidate", badCorrect}, 1, ""},
		{"correctness pass", []string{"-baseline", base, "-candidate", goodCorrect, "-require-correctness"}, 0, ""},
		{"correctness required but absent", []string{"-baseline", base, "-candidate", same, "-require-correctness"}, 2, "correctness is required"},
		{"failed baseline correctness", []string{"-baseline", badCorrect, "-candidate", same}, 2, "a baseline must be correct"},
		{"candidate NOT_RUN", []string{"-baseline", base, "-candidate", notRun}, 2, "status NOT_RUN (CUDA unavailable)"},
		{"candidate FAIL", []string{"-baseline", base, "-candidate", failed}, 1, ""},
		{"baseline NOT_RUN", []string{"-baseline", notRun, "-candidate", base}, 2, "baseline: status NOT_RUN"},
		{"NaN metric", []string{"-baseline", base, "-candidate", nanMetric}, 2, "malformed JSON"},
		{"zero metric", []string{"-baseline", base, "-candidate", zeroMetric}, 2, "metrics.samples_per_second"},
		{"zero baseline metric", []string{"-baseline", zeroMetric, "-candidate", base}, 2, "baseline: invalid report: metrics.samples_per_second"},
		{"negative metric", []string{"-baseline", base, "-candidate", negMetric}, 2, "metrics.p50_ms"},
		{"missing field", []string{"-baseline", base, "-candidate", missingField}, 2, "workload.hardware"},
		{"unknown top-level field", []string{"-baseline", base, "-candidate", unknownTop}, 2, "unknown top-level field(s): status_code"},
		{"truncated", []string{"-baseline", base, "-candidate", truncated}, 2, "malformed JSON"},
		{"empty file", []string{"-baseline", base, "-candidate", empty}, 2, "empty input"},
		{"nonexistent", []string{"-baseline", base, "-candidate", nonexistent}, 2, "no such file"},
		{"missing candidate flag", []string{"-baseline", base}, 2, "both --baseline and --candidate are required"},
		{"no args", nil, 2, "required"},
		{"unknown flag", []string{"-baseline", base, "-candidate", same, "-max-p99-regression", "5"}, 2, "flag provided but not defined"},
		{"positional args", []string{"-baseline", base, "-candidate", same, "extra"}, 2, "unexpected arguments"},
		{"help", []string{"-h"}, 0, "usage"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			code, out, errOut := runCLI(tt.args...)
			if code != tt.code {
				t.Fatalf("exit %d, want %d\nstdout: %s\nstderr: %s", code, tt.code, out, errOut)
			}
			if tt.stderr != "" && !strings.Contains(errOut, tt.stderr) {
				t.Fatalf("stderr %q missing %q", errOut, tt.stderr)
			}
			if code == 2 && out != "" {
				t.Fatalf("invalid input must not print a verdict on stdout: %q", out)
			}
		})
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func readDiag(t *testing.T, path string) gate.Diagnostic {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var d gate.Diagnostic
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&d); err != nil {
		t.Fatal(err)
	}
	return d
}

func TestCompareDiagnosticReport(t *testing.T) {
	dir := t.TempDir()
	base := writeJSON(t, dir, "base.json", report(nil))
	slow := writeJSON(t, dir, "slow.json", report(func(w, m, _ map[string]any) { m["p95_ms"] = 3.0; w["runtime"] = "new" }))
	gpu := writeJSON(t, dir, "gpu.json", report(func(w, _, _ map[string]any) { w["device"] = "cuda"; w["threads"] = 4 }))
	out := filepath.Join(dir, "diag.json")

	code, _, _ := runCLI("-baseline", base, "-candidate", slow, "-allow-change", "runtime", "-max-p50-regression", "5", "-report", out)
	d := readDiag(t, out)
	if code != 1 || d.ExitCode != 1 || d.Verdict != "FAIL" || d.Command != "compare" {
		t.Fatalf("code=%d diag=%+v", code, d)
	}
	if len(d.Checks) != 3 || d.Checks[1].Metric != "p95_ms" || d.Checks[1].Passed || d.Checks[1].RegressionPercent != 50 {
		t.Fatalf("checks = %+v", d.Checks)
	}
	if len(d.Failures) != 1 || !strings.Contains(d.Failures[0], "p95_ms regressed 50%") {
		t.Fatalf("failures = %v", d.Failures)
	}
	if len(d.AllowedChanges) != 1 || d.AllowedChanges[0].Candidate != "new" {
		t.Fatalf("allowed changes = %+v", d.AllowedChanges)
	}
	if d.Qualifying || d.Workload == nil || d.Workload.Runtime != "new" || len(d.InputSHA256["candidate"]) != 64 {
		t.Fatalf("a FAIL must not qualify; workload and input digests must be recorded: %+v", d)
	}
	if d.Policy == nil || d.Policy.MaxP50RegressionPercent == nil || *d.Policy.MaxP50RegressionPercent != 5 || d.Policy.AllowChanges[0] != "runtime" {
		t.Fatalf("policy = %+v", d.Policy)
	}

	code, _, _ = runCLI("-baseline", base, "-candidate", gpu, "-report", out)
	d = readDiag(t, out)
	if code != 2 || d.ExitCode != 2 || d.Verdict != "INVALID" || len(d.Mismatches) != 2 {
		t.Fatalf("code=%d diag=%+v", code, d)
	}
	if d.Mismatches[0].Field != "threads" || d.Mismatches[1].Field != "device" || !strings.Contains(d.Mismatches[1].Note, "cpu vs gpu") {
		t.Fatalf("mismatches = %+v", d.Mismatches)
	}

	bad := writeJSON(t, dir, "bad.json", report(func(w, m, _ map[string]any) { w["model"] = ""; m["p50_ms"] = 0 }))
	code, _, _ = runCLI("-baseline", bad, "-candidate", bad, "-report", out)
	d = readDiag(t, out)
	if code != 2 || len(d.Errors) != 4 || !strings.HasPrefix(d.Errors[0], "baseline: workload.model") || !strings.HasPrefix(d.Errors[2], "candidate: workload.model") {
		t.Fatalf("errors = %q", d.Errors)
	}

	// A diagnostic that cannot be written fails closed even if the verdict passed.
	code, _, errOut := runCLI("-baseline", base, "-candidate", base, "-report", filepath.Join(dir, "no-such-dir", "diag.json"))
	if code != 2 || !strings.Contains(errOut, "writing diagnostic report") {
		t.Fatalf("code=%d stderr=%q", code, errOut)
	}
}

func TestCompareQualifyingFlag(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "diag.json")
	base := filepath.Join(examples, "baseline.json")
	// Legacy compare: same verdict and exit code, but not a qualification.
	if code, _, _ := runCLI("-baseline", base, "-candidate", base, "-report", out); code != 0 {
		t.Fatalf("legacy pass exit %d", code)
	}
	if d := readDiag(t, out); d.Verdict != "PASS" || d.Qualifying {
		t.Fatalf("legacy diag = %+v", d)
	}
	// The committed v1 examples carry no correctness object, so they cannot qualify.
	if code, _, errOut := runCLI("-baseline", base, "-candidate", base, "-require-correctness"); code != 2 || !strings.Contains(errOut, "correctness is required") {
		t.Fatalf("exit %d stderr %q", code, errOut)
	}
	good := writeJSON(t, dir, "good.json", report(func(_, _, top map[string]any) {
		top["correctness"] = map[string]any{"checked": true, "passed": true, "finite_outputs": true}
	}))
	if code, _, _ := runCLI("-baseline", good, "-candidate", good, "-require-correctness", "-report", out); code != 0 {
		t.Fatalf("exit %d", code)
	}
	if d := readDiag(t, out); !d.Qualifying {
		t.Fatalf("correctness-gated pass must qualify: %+v", d)
	}
}

const contract = "../../examples/contract"

var trustedBaselines = filepath.Join(contract, "trusted-baselines.json")

// Every committed contract example must produce its documented verdict.
func TestReleaseContractExamples(t *testing.T) {
	want := map[string]struct {
		verdict string
		code    int
	}{
		"evidence-qualified.json":                {"QUALIFIED", 0},
		"evidence-fail.json":                     {"NOT_QUALIFIED", 1},
		"evidence-incomplete.json":               {"INCOMPLETE", 2},
		"evidence-hash-mismatch.json":            {"INCOMPLETE", 2},
		"evidence-gate-without-correctness.json": {"INCOMPLETE", 2},
		"evidence-stale-sha.json":                {"INVALID", 2},
	}
	files, err := filepath.Glob(filepath.Join(contract, "evidence-*.json"))
	if err != nil || len(files) != len(want) {
		t.Fatalf("contract evidence files %v (%v) do not match the test table", files, err)
	}
	for _, f := range files {
		name := filepath.Base(f)
		t.Run(name, func(t *testing.T) {
			w, ok := want[name]
			if !ok {
				t.Fatalf("no expectation for %s", name)
			}
			diag := filepath.Join(t.TempDir(), "d.json")
			code, out, errOut := runCLI("release", "-plan", filepath.Join(contract, "plan.json"), "-evidence", f, "-trusted-baselines", trustedBaselines, "-report", diag)
			d := readDiag(t, diag)
			if code != w.code || d.Verdict != w.verdict || d.ExitCode != w.code || !strings.Contains(out, "release verdict: "+w.verdict) {
				t.Fatalf("exit %d verdict %s\nstdout: %s\nstderr: %s", code, d.Verdict, out, errOut)
			}
			if d.Qualifying != (code == 0) {
				t.Fatalf("qualifying = %v", d.Qualifying)
			}
		})
	}
}

func TestReleaseCLI(t *testing.T) {
	plan := filepath.Join(contract, "plan.json")
	qualified := filepath.Join(contract, "evidence-qualified.json")
	dir := t.TempDir()
	// Copy the qualified evidence elsewhere: artifacts then resolve only via -artifact-root.
	b, err := os.ReadFile(qualified)
	if err != nil {
		t.Fatal(err)
	}
	moved := writeRaw(t, dir, "evidence.json", string(b))
	// Same evidence, but artifacts/ is a symlink to the real tree.
	linkDir := t.TempDir()
	abs, err := filepath.Abs(filepath.Join(contract, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(abs, filepath.Join(linkDir, "artifacts")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	linked := writeRaw(t, linkDir, "evidence.json", string(b))
	badTrust := writeRaw(t, dir, "trusted.json", `{"schema_version":1,"baselines":{"cpu":["nope"]}}`)
	dup := writeRaw(t, dir, "dup.json", strings.Replace(string(b), `"schema_version": 1,`, `"schema_version": 1, "schema_version": 1,`, 1))
	tests := []struct {
		name   string
		args   []string
		code   int
		stdout string
		stderr string
	}{
		{"qualified", []string{"-plan", plan, "-evidence", qualified, "-trusted-baselines", trustedBaselines}, 0, "QUALIFIED (exit 0)", ""},
		{"no trusted baselines", []string{"-plan", plan, "-evidence", qualified}, 2, "is not an approved cpu baseline", ""},
		{"invalid trusted baselines", []string{"-plan", plan, "-evidence", qualified, "-trusted-baselines", badTrust}, 2, "INVALID", "invalid trusted baselines"},
		{"missing trusted baselines file", []string{"-plan", plan, "-evidence", qualified, "-trusted-baselines", filepath.Join(dir, "nope.json")}, 2, "INVALID", "no such file"},
		{"moved evidence without root", []string{"-plan", plan, "-evidence", moved, "-trusted-baselines", trustedBaselines}, 2, "no such file", ""},
		{"moved evidence with root", []string{"-plan", plan, "-evidence", moved, "-artifact-root", contract, "-trusted-baselines", trustedBaselines}, 0, "QUALIFIED", ""},
		{"missing artifact root", []string{"-plan", plan, "-evidence", qualified, "-artifact-root", filepath.Join(dir, "nope")}, 2, "INVALID", "artifact root"},
		{"symlinked artifact tree", []string{"-plan", plan, "-evidence", linked}, 2, "symbolic links are not allowed", ""},
		{"duplicate key in evidence", []string{"-plan", plan, "-evidence", dup}, 2, "INVALID", `duplicate JSON key "schema_version"`},
		{"legacy unbound plan", []string{"-plan", "../../evidence/phase1/example-plan.json", "-evidence", qualified}, 2, "INVALID", "schema_version must be 1"},
		{"missing evidence flag", []string{"-plan", plan}, 2, "INVALID", "both -plan and -evidence are required"},
		{"nonexistent evidence", []string{"-plan", plan, "-evidence", filepath.Join(dir, "nope.json")}, 2, "INVALID", "no such file"},
		{"positional", []string{"-plan", plan, "-evidence", qualified, "x"}, 2, "INVALID", "unexpected arguments"},
		{"unknown flag", []string{"-plan", plan, "-evidence", qualified, "-force"}, 2, "", "flag provided but not defined"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			code, out, errOut := runCLI(append([]string{"release"}, tt.args...)...)
			if code != tt.code || !strings.Contains(out, tt.stdout) || !strings.Contains(errOut, tt.stderr) {
				t.Fatalf("exit %d (want %d)\nstdout: %s\nstderr: %s", code, tt.code, out, errOut)
			}
		})
	}
	diag := filepath.Join(dir, "release.json")
	if code, _, _ := runCLI("release", "-plan", plan, "-evidence", qualified, "-trusted-baselines", trustedBaselines, "-report", diag); code != 0 {
		t.Fatalf("exit %d", code)
	}
	d := readDiag(t, diag)
	if d.BaseSHA == "" || d.CandidateSHA == "" || len(d.PlanSHA256) != 64 || len(d.Suites) != 4 || !d.Suites[1].Accepted || d.Inputs["trusted_baselines"] != trustedBaselines {
		t.Fatalf("release diagnostic = %+v", d)
	}
}
