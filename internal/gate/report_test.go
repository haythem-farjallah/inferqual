package gate

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const validReport = `{
  "schema_version": 1,
  "workload": {"model": "mlp", "batch": 8, "width": 64, "threads": 1, "device": "cpu",
               "runtime": "2.10.0+cpu", "hardware": "host", "iterations": 100, "warmup": 10},
  "metrics": {"p50_ms": 1, "p95_ms": 2, "samples_per_second": 100}
}`

// withTop replaces the closing brace of validReport to add top-level keys.
func withTop(extra string) string {
	return strings.TrimSuffix(strings.TrimSpace(validReport), "}") + ", " + extra + "}"
}

func TestParse(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		wantErr string // substring; empty means success
	}{
		{"valid v1", validReport, ""},
		{"optional objects", withTop(`"environment": {"os": "Linux"}, "provenance": {"git_commit": null}, "experiment": {"injected_delay_ms": 0}`), ""},
		{"null optional objects", withTop(`"environment": null, "correctness": null`), ""},
		{"correctness with benchmark-owned keys", withTop(`"correctness": {"checked": true, "passed": true, "max_abs_error": 0.0001, "tolerance": 0.001}`), ""},
		{"status PASS", withTop(`"status": "PASS"`), ""},
		{"NOT_RUN without metrics", `{"schema_version": 1, "status": "NOT_RUN", "status_reason": "no GPU", "workload": {"model": "m"}, "metrics": null}`, ""},
		{"empty file", "", "empty input"},
		{"whitespace only", "  \n", "empty input"},
		{"truncated", validReport[:60], "malformed JSON"},
		{"null", "null", "JSON object"},
		{"array", "[]", "malformed JSON"},
		{"string", `"report"`, "malformed JSON"},
		{"trailing data", validReport + " {}", "unexpected data after value"},
		{"NaN literal", strings.Replace(validReport, `"p50_ms": 1`, `"p50_ms": NaN`, 1), "malformed JSON"},
		{"Infinity literal", strings.Replace(validReport, `"p95_ms": 2`, `"p95_ms": Infinity`, 1), "malformed JSON"},
		{"unknown top-level field", withTop(`"extra": 1`), "unknown top-level field(s): extra"},
		{"unknown workload field", strings.Replace(validReport, `"warmup": 10`, `"warmup": 10, "precision": "fp16"`, 1), `workload: malformed JSON: json: unknown field "precision"`},
		{"unknown metrics field", strings.Replace(validReport, `"samples_per_second": 100`, `"samples_per_second": 100, "p99_ms": 3`, 1), `metrics: malformed JSON: json: unknown field "p99_ms"`},
		{"missing workload", `{"schema_version": 1, "metrics": {"p50_ms": 1, "p95_ms": 2, "samples_per_second": 1}}`, "missing required field(s): workload"},
		{"missing metrics", `{"schema_version": 1, "workload": {}}`, "missing required field(s): metrics"},
		{"null metrics on PASS", strings.Replace(validReport, `"metrics": {"p50_ms": 1, "p95_ms": 2, "samples_per_second": 100}`, `"metrics": null`, 1), "missing required field(s): metrics"},
		{"missing schema_version", `{"workload": {}, "metrics": {}}`, "missing required field(s): schema_version"},
		{"workload wrong type", `{"schema_version": 1, "workload": "x", "metrics": {"p50_ms": 1, "p95_ms": 2, "samples_per_second": 1}}`, "workload: malformed JSON"},
		{"schema_version wrong type", strings.Replace(validReport, `"schema_version": 1`, `"schema_version": "1"`, 1), "schema_version: malformed JSON"},
		{"batch as string", strings.Replace(validReport, `"batch": 8`, `"batch": "8"`, 1), "workload: malformed JSON"},
		{"batch fractional", strings.Replace(validReport, `"batch": 8`, `"batch": 8.5`, 1), "workload: malformed JSON"},
		{"metric as string", strings.Replace(validReport, `"p50_ms": 1`, `"p50_ms": "1"`, 1), "metrics: malformed JSON"},
		{"environment not object", withTop(`"environment": "Linux"`), "environment: malformed JSON"},
		{"correctness not object", withTop(`"correctness": true`), "correctness: malformed JSON"},
		{"duplicate top-level key", withTop(`"schema_version": 1`), `duplicate JSON key "schema_version" in $`},
		{"duplicate workload key", strings.Replace(validReport, `"batch": 8`, `"batch": 8, "batch": 16`, 1), `duplicate JSON key "batch" in $.workload`},
		{"duplicate metrics key", strings.Replace(validReport, `"p95_ms": 2`, `"p95_ms": 2, "p95_ms": 1`, 1), `duplicate JSON key "p95_ms" in $.metrics`},
		{"duplicate correctness key", withTop(`"correctness": {"passed": false, "passed": true}`), `duplicate JSON key "passed" in $.correctness`},
		{"duplicate key in array element", withTop(`"provenance": {"runs": [{"a": 1}, {"b": 1, "b": 2}]}`), `duplicate JSON key "b" in $.provenance.runs[1]`},
		{"same key in sibling objects is fine", withTop(`"environment": {"x": {"k": 1}, "y": {"k": 2}}`), ""},
		{"correctness passed not bool", withTop(`"correctness": {"passed": "yes"}`), "correctness: malformed JSON"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Parse([]byte(tt.in))
			switch {
			case tt.wantErr == "" && err != nil:
				t.Fatalf("unexpected error: %v", err)
			case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
				t.Fatalf("error = %v, want substring %q", err, tt.wantErr)
			}
		})
	}
}

func TestLoad(t *testing.T) {
	dir := t.TempDir()
	if _, err := Load(filepath.Join(dir, "missing.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("nonexistent file: got %v", err)
	}
	p := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(p, []byte(validReport[:40]), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(p); err == nil || !strings.Contains(err.Error(), p) {
		t.Fatalf("truncated file: error should name the path, got %v", err)
	}
}

// The committed v1 evidence must keep parsing and validating.
func TestCommittedExamplesStillValid(t *testing.T) {
	for _, name := range []string{"baseline.json", "injected.json"} {
		r, err := Load(filepath.Join("..", "..", "examples", name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if err := Validate(r); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

func bptr(b bool) *bool { return &b }

func TestValidate(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Report)
		want   []string // every substring must appear; nil means valid
	}{
		{"valid", func(*Report) {}, nil},
		{"schema", func(r *Report) { r.Schema = 2 }, []string{"schema_version must be 1, got 2"}},
		{"empty model", func(r *Report) { r.Workload.Model = "" }, []string{"workload.model"}},
		{"blank device", func(r *Report) { r.Workload.Device = "  " }, []string{"workload.device"}},
		{"empty runtime", func(r *Report) { r.Workload.Runtime = "" }, []string{"workload.runtime"}},
		{"empty hardware", func(r *Report) { r.Workload.Hardware = "" }, []string{"workload.hardware"}},
		{"batch zero", func(r *Report) { r.Workload.Batch = 0 }, []string{"workload.batch must be >= 1, got 0"}},
		{"width negative", func(r *Report) { r.Workload.Width = -1 }, []string{"workload.width"}},
		{"threads zero", func(r *Report) { r.Workload.Threads = 0 }, []string{"workload.threads"}},
		{"iterations one", func(r *Report) { r.Workload.Iterations = 1 }, []string{"workload.iterations must be >= 2"}},
		{"iterations zero", func(r *Report) { r.Workload.Iterations = 0 }, []string{"workload.iterations"}},
		{"warmup zero", func(r *Report) { r.Workload.Warmup = 0 }, []string{"workload.warmup must be >= 1"}},
		{"warmup negative", func(r *Report) { r.Workload.Warmup = -1 }, []string{"workload.warmup"}},
		{"p50 zero", func(r *Report) { r.Metrics.P50 = 0 }, []string{"metrics.p50_ms"}},
		{"p95 negative", func(r *Report) { r.Metrics.P95 = -1 }, []string{"metrics.p95_ms"}},
		{"throughput NaN", func(r *Report) { r.Metrics.Throughput = nan() }, []string{"metrics.samples_per_second", "NaN"}},
		{"p95 +Inf", func(r *Report) { r.Metrics.P95 = inf() }, []string{"metrics.p95_ms"}},
		{"p50 -Inf", func(r *Report) { r.Metrics.P50 = -inf() }, []string{"metrics.p50_ms"}},
		{"p95 below p50", func(r *Report) { r.Metrics.P50 = 3 }, []string{"metrics.p95_ms (2) must be >= metrics.p50_ms (3)"}},
		{"p95 equals p50", func(r *Report) { r.Metrics.P50 = 2 }, nil},
		{"all errors reported", func(r *Report) { r.Workload = Workload{}; r.Metrics = Metrics{} },
			[]string{"workload.model", "workload.hardware", "workload.batch", "workload.warmup", "metrics.p50_ms", "metrics.samples_per_second"}},
		{"unknown status", func(r *Report) { r.Status = "pass" }, []string{`status must be one of PASS, FAIL, NOT_RUN, got "pass"`}},
		{"NOT_RUN needs reason", func(r *Report) { r.Status = ReportNotRun }, []string{"status_reason is required"}},
		{"FAIL needs reason", func(r *Report) { r.Status = ReportFail; r.StatusReason = " " }, []string{"status_reason is required"}},
		{"NOT_RUN with reason skips metrics", func(r *Report) { r.Status = ReportNotRun; r.StatusReason = "no GPU"; r.Metrics = Metrics{} }, nil},
		{"correctness passed missing", func(r *Report) { r.Correctness = &Correctness{} }, []string{"correctness.passed must be a boolean"}},
		{"correctness checked but passed missing", func(r *Report) { r.Correctness = &Correctness{Checked: bptr(true)} }, []string{"correctness.passed"}},
		{"correctness not checked yet passed", func(r *Report) { r.Correctness = &Correctness{Checked: bptr(false), Passed: bptr(true)} }, []string{"checked is false"}},
		{"correctness not checked", func(r *Report) { r.Correctness = &Correctness{Checked: bptr(false)} }, nil},
		{"correctness failed is valid input", func(r *Report) { r.Correctness = &Correctness{Passed: bptr(false)} }, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := fixture()
			tt.mutate(&r)
			err := Validate(r)
			if tt.want == nil {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			var ve *ValidationError
			if !errors.As(err, &ve) {
				t.Fatalf("want *ValidationError, got %v", err)
			}
			for _, w := range tt.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q missing %q", err, w)
				}
			}
		})
	}
}

func TestCorrectnessOf(t *testing.T) {
	tests := []struct {
		name string
		c    *Correctness
		want CorrectnessState
	}{
		{"absent", nil, CorrectnessNotEvaluated},
		{"not checked", &Correctness{Checked: bptr(false)}, CorrectnessNotEvaluated},
		{"passed", &Correctness{Passed: bptr(true)}, CorrectnessPassed},
		{"passed finite", &Correctness{Checked: bptr(true), Passed: bptr(true), FiniteOutputs: bptr(true)}, CorrectnessPassed},
		{"failed", &Correctness{Passed: bptr(false), Reason: "max_abs_error 0.3 > 0.001"}, CorrectnessFailed},
		{"non-finite outputs", &Correctness{Passed: bptr(true), FiniteOutputs: bptr(false)}, CorrectnessFailed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := fixture()
			r.Correctness = tt.c
			if got, why := CorrectnessOf(r); got != tt.want {
				t.Fatalf("got %v (%s), want %v", got, why, tt.want)
			}
		})
	}
}
