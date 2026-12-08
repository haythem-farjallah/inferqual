// Package gate validates v1 benchmark reports and decides whether a candidate
// regresses against a baseline. It also aggregates required-suite evidence for
// release qualification (see release.go). Every path fails closed: missing,
// malformed or unexecuted inputs never produce a pass.
package gate

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
)

// Report status values. A report without a status is a legacy v1 report and
// is treated as ReportPass (it must then carry valid metrics).
const (
	ReportPass   = "PASS"
	ReportFail   = "FAIL"
	ReportNotRun = "NOT_RUN"
)

type Workload struct {
	Model      string `json:"model"`
	Batch      int    `json:"batch"`
	Width      int    `json:"width"`
	Threads    int    `json:"threads"`
	Device     string `json:"device"`
	Runtime    string `json:"runtime"`
	Hardware   string `json:"hardware"`
	Iterations int    `json:"iterations"`
	Warmup     int    `json:"warmup"`
}

type Metrics struct {
	P50        float64 `json:"p50_ms"`
	P95        float64 `json:"p95_ms"`
	Throughput float64 `json:"samples_per_second"`
}

// Correctness is the optional correctness object. Only the keys below are
// interpreted; other keys (tolerances, error magnitudes, reference ids) are
// owned by the benchmark side and ignored here.
type Correctness struct {
	// Checked=false means correctness was not evaluated. When Checked is
	// absent the object asserts a result, so Passed is then required.
	Checked       *bool  `json:"checked"`
	Passed        *bool  `json:"passed"`
	FiniteOutputs *bool  `json:"finite_outputs"`
	Reason        string `json:"reason"`
}

type Report struct {
	Schema       int      `json:"schema_version"`
	Status       string   `json:"status,omitempty"`
	StatusReason string   `json:"status_reason,omitempty"`
	Workload     Workload `json:"workload"`
	Metrics      Metrics  `json:"metrics"`
	// Optional v1-compatible objects. Free-form apart from Correctness.
	Environment map[string]any `json:"environment,omitempty"`
	Provenance  map[string]any `json:"provenance,omitempty"`
	Experiment  map[string]any `json:"experiment,omitempty"`
	Correctness *Correctness   `json:"correctness,omitempty"`
}

// ValidationError lists every problem found in one report, each naming the
// offending field.
type ValidationError struct {
	Subject  string // "report", "baseline" or "candidate"
	Problems []string
}

func (e *ValidationError) Error() string {
	return fmt.Sprintf("%s: invalid report: %s", e.Subject, strings.Join(e.Problems, "; "))
}

var topLevelFields = map[string]bool{
	"schema_version": true, "status": true, "status_reason": true,
	"workload": true, "metrics": true,
	"environment": true, "provenance": true, "experiment": true, "correctness": true,
}

// Load reads and strictly decodes a report file. It does not run Validate.
func Load(path string) (Report, error) {
	r, _, err := LoadDigest(path)
	return r, err
}

// LoadDigest is Load that also returns the lowercase hex SHA-256 of the exact
// bytes that were parsed.
func LoadDigest(path string) (Report, string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Report{}, "", err
	}
	r, err := Parse(b)
	if err != nil {
		return Report{}, "", fmt.Errorf("%s: %w", path, err)
	}
	return r, SHA256Hex(b), nil
}

// SHA256Hex returns the lowercase hex SHA-256 of b.
func SHA256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// Parse decodes one JSON report. Unknown top-level fields and unknown keys in
// workload/metrics are rejected; environment, provenance and experiment must
// be objects when present. Trailing data after the object is rejected.
func Parse(data []byte) (Report, error) {
	var top map[string]json.RawMessage
	if err := decodeOne(data, &top, false); err != nil {
		return Report{}, err
	}
	if top == nil {
		return Report{}, errors.New("report must be a JSON object, got null")
	}
	var unknown []string
	for k := range top {
		if !topLevelFields[k] {
			unknown = append(unknown, k)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return Report{}, fmt.Errorf("unknown top-level field(s): %s", strings.Join(unknown, ", "))
	}
	present := func(k string) bool { raw, ok := top[k]; return ok && !isNull(raw) }

	var r Report
	fields := []struct {
		key    string
		dst    any
		strict bool
	}{
		{"schema_version", &r.Schema, true},
		{"status", &r.Status, true},
		{"status_reason", &r.StatusReason, true},
		{"workload", &r.Workload, true},
		{"metrics", &r.Metrics, true},
		{"environment", &r.Environment, true},
		{"provenance", &r.Provenance, true},
		{"experiment", &r.Experiment, true},
		{"correctness", &r.Correctness, false}, // benchmark-owned extra keys allowed
	}
	for _, f := range fields {
		if !present(f.key) {
			continue
		}
		if err := decodeOne(top[f.key], f.dst, f.strict); err != nil {
			return Report{}, fmt.Errorf("%s: %w", f.key, err)
		}
	}
	var missing []string
	for _, k := range []string{"schema_version", "workload"} {
		if !present(k) {
			missing = append(missing, k)
		}
	}
	if (r.Status == "" || r.Status == ReportPass) && !present("metrics") {
		missing = append(missing, "metrics")
	}
	if len(missing) > 0 {
		return Report{}, fmt.Errorf("missing required field(s): %s", strings.Join(missing, ", "))
	}
	return r, nil
}

func isNull(raw json.RawMessage) bool { return string(bytes.TrimSpace(raw)) == "null" }

// decodeOne decodes exactly one JSON value from data, rejecting duplicate
// object keys anywhere in it.
func decodeOne(data []byte, v any, strict bool) error {
	if len(bytes.TrimSpace(data)) == 0 {
		return errors.New("empty input")
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	if strict {
		dec.DisallowUnknownFields()
	}
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("malformed JSON: %w", err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return errors.New("malformed JSON: unexpected data after value")
	}
	return checkDuplicateKeys(data)
}

// checkDuplicateKeys walks the token stream of syntactically valid JSON and
// reports the first object key that appears twice in the same object.
// encoding/json would otherwise silently keep the last value.
func checkDuplicateKeys(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var walk func(path string) error
	walk = func(path string) error {
		tok, err := dec.Token()
		if err != nil {
			return fmt.Errorf("malformed JSON: %w", err)
		}
		switch tok {
		case json.Delim('{'):
			seen := map[string]bool{}
			for dec.More() {
				kt, err := dec.Token()
				if err != nil {
					return fmt.Errorf("malformed JSON: %w", err)
				}
				k, _ := kt.(string)
				if seen[k] {
					return fmt.Errorf("duplicate JSON key %q in %s", k, path)
				}
				seen[k] = true
				if err := walk(path + "." + k); err != nil {
					return err
				}
			}
		case json.Delim('['):
			for i := 0; dec.More(); i++ {
				if err := walk(fmt.Sprintf("%s[%d]", path, i)); err != nil {
					return err
				}
			}
		default:
			return nil
		}
		_, err = dec.Token() // closing delimiter
		return err
	}
	return walk("$")
}

func finitePositive(x float64) bool { return x > 0 && !math.IsInf(x, 0) && !math.IsNaN(x) }

// Validate checks one report and returns a *ValidationError listing every
// problem, or nil. Reports with a non-PASS status only need a schema version
// and a status_reason: they are never compared (see CompareWithPolicy).
func Validate(r Report) error {
	var p []string
	add := func(format string, a ...any) { p = append(p, fmt.Sprintf(format, a...)) }
	if r.Schema != 1 {
		add("schema_version must be 1, got %d", r.Schema)
	}
	switch r.Status {
	case "", ReportPass:
	case ReportFail, ReportNotRun:
		if strings.TrimSpace(r.StatusReason) == "" {
			add("status_reason is required when status is %s", r.Status)
		}
		return asValidationError(p)
	default:
		add("status must be one of PASS, FAIL, NOT_RUN, got %q", r.Status)
		return asValidationError(p)
	}

	w, m := r.Workload, r.Metrics
	for _, s := range []struct{ name, val string }{
		{"model", w.Model}, {"device", w.Device}, {"runtime", w.Runtime}, {"hardware", w.Hardware},
	} {
		if strings.TrimSpace(s.val) == "" {
			add("workload.%s must be a non-empty string", s.name)
		}
	}
	for _, n := range []struct {
		name     string
		val, min int
	}{
		{"batch", w.Batch, 1}, {"width", w.Width, 1}, {"threads", w.Threads, 1},
		{"iterations", w.Iterations, 2}, {"warmup", w.Warmup, 1},
	} {
		if n.val < n.min {
			add("workload.%s must be >= %d, got %d", n.name, n.min, n.val)
		}
	}
	for _, f := range []struct {
		name string
		val  float64
	}{
		{"p50_ms", m.P50}, {"p95_ms", m.P95}, {"samples_per_second", m.Throughput},
	} {
		if !finitePositive(f.val) {
			add("metrics.%s must be a finite number > 0, got %v", f.name, f.val)
		}
	}
	if finitePositive(m.P50) && finitePositive(m.P95) && m.P95 < m.P50 {
		add("metrics.p95_ms (%v) must be >= metrics.p50_ms (%v)", m.P95, m.P50)
	}
	if c := r.Correctness; c != nil {
		if c.Checked != nil && !*c.Checked && c.Passed != nil && *c.Passed {
			add("correctness.passed is true but correctness.checked is false")
		}
		if (c.Checked == nil || *c.Checked) && c.Passed == nil {
			add("correctness.passed must be a boolean when correctness is checked")
		}
	}
	return asValidationError(p)
}

func asValidationError(p []string) error {
	if len(p) == 0 {
		return nil
	}
	return &ValidationError{Subject: "report", Problems: p}
}

// CorrectnessState summarises the optional correctness object.
type CorrectnessState int

const (
	CorrectnessNotEvaluated CorrectnessState = iota
	CorrectnessPassed
	CorrectnessFailed
)

// CorrectnessOf assumes r passed Validate. A result that claims to pass but
// declares non-finite outputs counts as failed.
func CorrectnessOf(r Report) (CorrectnessState, string) {
	c := r.Correctness
	if c == nil || (c.Checked != nil && !*c.Checked) || c.Passed == nil {
		return CorrectnessNotEvaluated, ""
	}
	switch {
	case !*c.Passed:
		return CorrectnessFailed, withReason("correctness.passed is false", c.Reason)
	case c.FiniteOutputs != nil && !*c.FiniteOutputs:
		return CorrectnessFailed, withReason("correctness.finite_outputs is false", c.Reason)
	}
	return CorrectnessPassed, ""
}

func withReason(msg, reason string) string {
	if strings.TrimSpace(reason) == "" {
		return msg
	}
	return msg + ": " + reason
}
