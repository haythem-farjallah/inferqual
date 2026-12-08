package gate

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Threshold limits, in percent. A latency limit above 1000% (11x slower) or a
// throughput limit above 100% (throughput may drop to zero) is rejected as a
// configuration mistake rather than silently disabling the gate.
const (
	MaxLatencyLimitPercent    = 1000
	MaxThroughputLimitPercent = 100
	// boundaryEpsilon absorbs float rounding when a regression equals its
	// limit: a regression exactly at the limit passes.
	boundaryEpsilon = 1e-9
)

// changeableFields are the workload fields a caller may explicitly allow to
// differ. Everything else, in particular device and hardware, must match.
var changeableFields = map[string]bool{"runtime": true}

var workloadFields = []string{"model", "batch", "width", "threads", "device", "runtime", "hardware", "iterations", "warmup"}

// Policy is the regression decision policy. Limits are percentages.
type Policy struct {
	MaxP95RegressionPercent        float64
	MaxThroughputRegressionPercent float64
	// MaxP50RegressionPercent is nil when p50 is not gated (legacy behaviour).
	MaxP50RegressionPercent *float64
	// AllowChanges lists workload fields allowed to differ (only "runtime").
	AllowChanges []string
	// RequireCorrectness makes a candidate without an evaluated correctness
	// result invalid instead of comparable.
	RequireCorrectness bool
}

// DefaultPolicy matches the historical CLI defaults.
func DefaultPolicy() Policy {
	return Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20}
}

func (p Policy) Validate() error {
	var probs []string
	limit := func(name string, v, max float64) {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > max {
			probs = append(probs, fmt.Sprintf("%s must be a finite percentage in [0, %v], got %v", name, max, v))
		}
	}
	limit("max p95 regression", p.MaxP95RegressionPercent, MaxLatencyLimitPercent)
	limit("max throughput regression", p.MaxThroughputRegressionPercent, MaxThroughputLimitPercent)
	if p.MaxP50RegressionPercent != nil {
		limit("max p50 regression", *p.MaxP50RegressionPercent, MaxLatencyLimitPercent)
	}
	for _, f := range p.AllowChanges {
		switch {
		case changeableFields[f]:
		case isWorkloadField(f):
			probs = append(probs, fmt.Sprintf("workload.%s can never be an allowed change (only: runtime)", f))
		default:
			probs = append(probs, fmt.Sprintf("unknown allowed-change dimension %q (only: runtime)", f))
		}
	}
	if len(probs) > 0 {
		return fmt.Errorf("invalid policy: %s", strings.Join(probs, "; "))
	}
	return nil
}

func isWorkloadField(f string) bool {
	for _, w := range workloadFields {
		if w == f {
			return true
		}
	}
	return false
}

// Mismatch is one workload field that differs between baseline and candidate.
type Mismatch struct {
	Field     string `json:"field"`
	Baseline  string `json:"baseline"`
	Candidate string `json:"candidate"`
	Note      string `json:"note,omitempty"`
}

// IncompatibleError reports every workload field that prevents comparison.
type IncompatibleError struct{ Mismatches []Mismatch }

func (e *IncompatibleError) Error() string {
	parts := make([]string, len(e.Mismatches))
	for i, m := range e.Mismatches {
		parts[i] = fmt.Sprintf("workload.%s baseline=%q candidate=%q", m.Field, m.Baseline, m.Candidate)
		if m.Note != "" {
			parts[i] += " (" + m.Note + ")"
		}
	}
	return "incomparable workloads: " + strings.Join(parts, "; ")
}

type Check struct {
	Metric            string  `json:"metric"`
	Baseline          float64 `json:"baseline"`
	Candidate         float64 `json:"candidate"`
	RegressionPercent float64 `json:"regression_percent"`
	LimitPercent      float64 `json:"limit_percent"`
	Passed            bool    `json:"passed"`
}

// Result is the comparison verdict. Failures holds reasons other than metric
// checks (correctness, FAIL status). Failures and AllowedChanges are omitted
// when empty so legacy output is byte-for-byte unchanged.
type Result struct {
	Passed         bool       `json:"passed"`
	Checks         []Check    `json:"checks"`
	Failures       []string   `json:"failures,omitempty"`
	AllowedChanges []Mismatch `json:"allowed_changes,omitempty"`
}

// Compare is the legacy entry point: p95 and throughput limits in percent,
// no allowed changes.
func Compare(b, c Report, latencyLimit, throughputLimit float64) (Result, error) {
	return CompareWithPolicy(b, c, Policy{MaxP95RegressionPercent: latencyLimit, MaxThroughputRegressionPercent: throughputLimit})
}

// CompareWithPolicy returns an error for invalid or incomparable input (exit
// code 2) and a Result with Passed=false for a regression, a FAIL candidate or
// a correctness failure (exit code 1).
func CompareWithPolicy(b, c Report, p Policy) (Result, error) {
	if err := p.Validate(); err != nil {
		return Result{}, err
	}
	if err := errors.Join(subject("baseline", Validate(b)), subject("candidate", Validate(c))); err != nil {
		return Result{}, err
	}
	if b.Status == ReportFail || b.Status == ReportNotRun {
		return Result{}, fmt.Errorf("baseline: status %s (%s): a baseline must be a passing measurement", b.Status, b.StatusReason)
	}
	switch c.Status {
	case ReportNotRun:
		return Result{}, fmt.Errorf("candidate: status NOT_RUN (%s): no measurement to qualify", c.StatusReason)
	case ReportFail:
		// No metrics to compare; this can only fail, never pass.
		return Result{Passed: false, Checks: []Check{}, Failures: []string{"candidate reported status FAIL: " + c.StatusReason}}, nil
	}

	allowed := map[string]bool{}
	for _, f := range p.AllowChanges {
		allowed[f] = true
	}
	mismatches, changes := compatibility(b.Workload, c.Workload, allowed)
	if len(mismatches) > 0 {
		return Result{}, &IncompatibleError{Mismatches: mismatches}
	}

	if st, why := CorrectnessOf(b); st == CorrectnessFailed {
		return Result{}, fmt.Errorf("baseline: %s: a baseline must be correct", why)
	}
	var failures []string
	switch st, why := CorrectnessOf(c); {
	case st == CorrectnessFailed:
		failures = append(failures, "candidate "+why)
	case st == CorrectnessNotEvaluated && p.RequireCorrectness:
		return Result{}, errors.New("candidate: correctness is required but was not evaluated")
	}

	var checks []Check
	add := func(name string, base, cand, limit float64, lowerBetter bool) error {
		delta := (cand - base) / base * 100
		if !lowerBetter {
			delta = -delta
		}
		if math.IsNaN(delta) || math.IsInf(delta, 0) {
			return fmt.Errorf("%s: regression is not a finite number (baseline=%v candidate=%v)", name, base, cand)
		}
		checks = append(checks, Check{name, base, cand, delta, limit, delta <= limit+boundaryEpsilon})
		return nil
	}
	if p.MaxP50RegressionPercent != nil {
		if err := add("p50_ms", b.Metrics.P50, c.Metrics.P50, *p.MaxP50RegressionPercent, true); err != nil {
			return Result{}, err
		}
	}
	if err := add("p95_ms", b.Metrics.P95, c.Metrics.P95, p.MaxP95RegressionPercent, true); err != nil {
		return Result{}, err
	}
	if err := add("samples_per_second", b.Metrics.Throughput, c.Metrics.Throughput, p.MaxThroughputRegressionPercent, false); err != nil {
		return Result{}, err
	}

	out := Result{Passed: len(failures) == 0, Checks: checks, Failures: failures, AllowedChanges: changes}
	for _, ch := range checks {
		out.Passed = out.Passed && ch.Passed
	}
	return out, nil
}

func subject(s string, err error) error {
	var ve *ValidationError
	if errors.As(err, &ve) {
		return &ValidationError{Subject: s, Problems: ve.Problems}
	}
	return err
}

func compatibility(b, c Workload, allowed map[string]bool) (mismatches, changes []Mismatch) {
	pairs := []struct{ field, b, c string }{
		{"model", b.Model, c.Model},
		{"batch", strconv.Itoa(b.Batch), strconv.Itoa(c.Batch)},
		{"width", strconv.Itoa(b.Width), strconv.Itoa(c.Width)},
		{"threads", strconv.Itoa(b.Threads), strconv.Itoa(c.Threads)},
		{"device", b.Device, c.Device},
		{"runtime", b.Runtime, c.Runtime},
		{"hardware", b.Hardware, c.Hardware},
		{"iterations", strconv.Itoa(b.Iterations), strconv.Itoa(c.Iterations)},
		{"warmup", strconv.Itoa(b.Warmup), strconv.Itoa(c.Warmup)},
	}
	for _, x := range pairs {
		if x.b == x.c {
			continue
		}
		m := Mismatch{Field: x.field, Baseline: x.b, Candidate: x.c}
		if x.field == "device" {
			if bc, cc := DeviceClass(x.b), DeviceClass(x.c); bc != cc {
				m.Note = fmt.Sprintf("device class %s vs %s is never comparable", bc, cc)
			}
		}
		if allowed[x.field] {
			m.Note = "allowed by policy"
			changes = append(changes, m)
		} else {
			mismatches = append(mismatches, m)
		}
	}
	return mismatches, changes
}

// DeviceClass maps a device string to cpu, gpu, tpu, xla or unknown. An XLA
// device is not assumed to be a TPU.
func DeviceClass(device string) string {
	d := strings.ToLower(strings.TrimSpace(device))
	for _, c := range []struct{ prefix, class string }{
		{"cpu", "cpu"}, {"cuda", "gpu"}, {"gpu", "gpu"}, {"rocm", "gpu"}, {"hip", "gpu"},
		{"tpu", "tpu"}, {"xla", "xla"},
	} {
		if strings.HasPrefix(d, c.prefix) {
			return c.class
		}
	}
	return "unknown"
}
