package gate

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func nan() float64            { return math.NaN() }
func inf() float64            { return math.Inf(1) }
func fptr(f float64) *float64 { return &f }

// Boundary semantics: a regression exactly equal to its limit passes; anything
// measurably above it fails. Baseline fixture: p50=1, p95=2, throughput=100.
func TestThresholdBoundaries(t *testing.T) {
	tests := []struct {
		name          string
		p50, p95, thr float64
		policy        Policy
		pass          bool
	}{
		{"identical", 1, 2, 100, DefaultPolicy(), true},
		{"improvement", 0.5, 1, 200, DefaultPolicy(), true},
		{"p95 just below limit", 1, 2.4999, 100, DefaultPolicy(), true},
		{"p95 at limit", 1, 2.5, 100, DefaultPolicy(), true},
		{"p95 just above limit", 1, 2.5001, 100, DefaultPolicy(), false},
		{"throughput just below limit", 1, 2, 80.0001, DefaultPolicy(), true},
		{"throughput at limit", 1, 2, 80, DefaultPolicy(), true},
		{"throughput just above limit", 1, 2, 79.9999, DefaultPolicy(), false},
		{"p50 not gated by default", 10, 10, 100, Policy{MaxP95RegressionPercent: 1000, MaxThroughputRegressionPercent: 20}, true},
		// 1.1 is not exactly representable: (1.1-1)/1*100 = 10.000000000000009.
		{"p50 at limit despite float rounding", 1.1, 2, 100, Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, MaxP50RegressionPercent: fptr(10)}, true},
		{"p50 just below limit", 1.0999, 2, 100, Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, MaxP50RegressionPercent: fptr(10)}, true},
		{"p50 just above limit", 1.1001, 2, 100, Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, MaxP50RegressionPercent: fptr(10)}, false},
		{"zero limits identical", 1, 2, 100, Policy{MaxP50RegressionPercent: fptr(0)}, true},
		{"zero limits tiny regression", 1, 2.0001, 100, Policy{MaxP50RegressionPercent: fptr(0)}, false},
		{"throughput limit 100 allows collapse", 1, 2, 1e-9, Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 100}, true},
		{"latency limit 1000 at limit", 1, 22, 100, Policy{MaxP95RegressionPercent: 1000, MaxThroughputRegressionPercent: 20}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, c := fixture(), fixture()
			c.Metrics = Metrics{P50: tt.p50, P95: tt.p95, Throughput: tt.thr}
			r, err := CompareWithPolicy(b, c, tt.policy)
			if err != nil {
				t.Fatal(err)
			}
			if r.Passed != tt.pass {
				t.Fatalf("passed=%v want %v: %+v", r.Passed, tt.pass, r.Checks)
			}
		})
	}
}

func TestChecksContent(t *testing.T) {
	b, c := fixture(), fixture()
	c.Metrics = Metrics{P50: 1.5, P95: 3, Throughput: 50}
	r, err := CompareWithPolicy(b, c, Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, MaxP50RegressionPercent: fptr(60)})
	if err != nil {
		t.Fatal(err)
	}
	want := []Check{
		{"p50_ms", 1, 1.5, 50, 60, true},
		{"p95_ms", 2, 3, 50, 25, false},
		{"samples_per_second", 100, 50, 50, 20, false},
	}
	if len(r.Checks) != len(want) {
		t.Fatalf("checks = %+v", r.Checks)
	}
	for i := range want {
		if r.Checks[i] != want[i] {
			t.Errorf("check %d = %+v, want %+v", i, r.Checks[i], want[i])
		}
	}
	if r.Passed || len(r.Failures) != 0 {
		t.Fatalf("regressions belong in Checks only: %+v", r)
	}
}

func TestInvalidPolicy(t *testing.T) {
	tests := []struct {
		name string
		p    Policy
		want string
	}{
		{"negative p95", Policy{MaxP95RegressionPercent: -1, MaxThroughputRegressionPercent: 20}, "max p95 regression"},
		{"NaN p95", Policy{MaxP95RegressionPercent: nan(), MaxThroughputRegressionPercent: 20}, "max p95 regression"},
		{"Inf p95", Policy{MaxP95RegressionPercent: inf(), MaxThroughputRegressionPercent: 20}, "max p95 regression"},
		{"p95 above max", Policy{MaxP95RegressionPercent: 1000.001, MaxThroughputRegressionPercent: 20}, "[0, 1000]"},
		{"negative throughput", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: -0.1}, "max throughput regression"},
		{"throughput above 100", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 100.5}, "[0, 100]"},
		{"NaN throughput", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: nan()}, "max throughput regression"},
		{"negative p50", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, MaxP50RegressionPercent: fptr(-5)}, "max p50 regression"},
		{"Inf p50", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, MaxP50RegressionPercent: fptr(inf())}, "max p50 regression"},
		{"allow device", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, AllowChanges: []string{"device"}}, "workload.device can never be an allowed change"},
		{"allow hardware", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, AllowChanges: []string{"hardware"}}, "workload.hardware can never"},
		{"allow unknown", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, AllowChanges: []string{"kernel"}}, `unknown allowed-change dimension "kernel"`},
		{"allow empty", Policy{MaxP95RegressionPercent: 25, MaxThroughputRegressionPercent: 20, AllowChanges: []string{""}}, "unknown allowed-change"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := CompareWithPolicy(fixture(), fixture(), tt.p)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestCompatibility(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(*Workload)
		allow   []string
		fields  []string // expected mismatches; nil means comparable
		changes []string // expected allowed changes
		note    string
	}{
		{"model", func(w *Workload) { w.Model = "other" }, nil, []string{"model"}, nil, ""},
		{"batch", func(w *Workload) { w.Batch = 16 }, nil, []string{"batch"}, nil, ""},
		{"width", func(w *Workload) { w.Width = 128 }, nil, []string{"width"}, nil, ""},
		{"threads", func(w *Workload) { w.Threads = 2 }, nil, []string{"threads"}, nil, ""},
		{"iterations", func(w *Workload) { w.Iterations = 50 }, nil, []string{"iterations"}, nil, ""},
		{"warmup", func(w *Workload) { w.Warmup = 5 }, nil, []string{"warmup"}, nil, ""},
		{"hardware", func(w *Workload) { w.Hardware = "other host" }, nil, []string{"hardware"}, nil, ""},
		{"runtime without policy", func(w *Workload) { w.Runtime = "2.11.0+cpu" }, nil, []string{"runtime"}, nil, ""},
		{"runtime allowed", func(w *Workload) { w.Runtime = "2.11.0+cpu" }, []string{"runtime"}, nil, []string{"runtime"}, ""},
		{"runtime allowed but identical", func(*Workload) {}, []string{"runtime"}, nil, nil, ""},
		{"runtime allowed, hardware still blocks", func(w *Workload) { w.Runtime = "x"; w.Hardware = "y" }, []string{"runtime"}, []string{"hardware"}, []string{"runtime"}, ""},
		{"cpu vs gpu", func(w *Workload) { w.Device = "cuda" }, nil, []string{"device"}, nil, "device class cpu vs gpu"},
		{"cpu vs tpu with runtime allowed", func(w *Workload) { w.Device = "tpu"; w.Runtime = "jax" }, []string{"runtime"}, []string{"device"}, []string{"runtime"}, "device class cpu vs tpu"},
		{"cpu vs xla is not assumed tpu", func(w *Workload) { w.Device = "xla:0" }, nil, []string{"device"}, nil, "cpu vs xla"},
		{"same class different device", func(w *Workload) { w.Device = "cpu:1" }, nil, []string{"device"}, nil, ""},
		{"many", func(w *Workload) {
			*w = Workload{Model: "m2", Batch: 1, Width: 1, Threads: 9, Device: "cuda:0", Runtime: "r", Hardware: "h", Iterations: 9, Warmup: 9}
		},
			nil, []string{"model", "batch", "width", "threads", "device", "runtime", "hardware", "iterations", "warmup"}, nil, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, c := fixture(), fixture()
			tt.mutate(&c.Workload)
			p := DefaultPolicy()
			p.AllowChanges = tt.allow
			r, err := CompareWithPolicy(b, c, p)
			if tt.fields == nil {
				if err != nil {
					t.Fatal(err)
				}
				if got := fieldNames(r.AllowedChanges); strings.Join(got, ",") != strings.Join(tt.changes, ",") {
					t.Fatalf("allowed changes = %v, want %v", got, tt.changes)
				}
				return
			}
			var ie *IncompatibleError
			if !errors.As(err, &ie) {
				t.Fatalf("want *IncompatibleError, got %v", err)
			}
			if got := fieldNames(ie.Mismatches); strings.Join(got, ",") != strings.Join(tt.fields, ",") {
				t.Fatalf("mismatches = %v, want %v", got, tt.fields)
			}
			for _, m := range ie.Mismatches {
				if m.Baseline == m.Candidate {
					t.Errorf("mismatch %s must show both differing values", m.Field)
				}
			}
			if tt.note != "" && !strings.Contains(err.Error(), tt.note) {
				t.Fatalf("error %q missing note %q", err, tt.note)
			}
		})
	}
}

func fieldNames(ms []Mismatch) []string {
	var out []string
	for _, m := range ms {
		out = append(out, m.Field)
	}
	return out
}

func TestDeviceClass(t *testing.T) {
	for in, want := range map[string]string{
		"cpu": "cpu", "CPU": "cpu", "cuda": "gpu", "cuda:1": "gpu", "gpu": "gpu", "rocm": "gpu",
		"tpu": "tpu", "TPU v5e": "tpu", "xla": "xla", "xla:0": "xla", "mps": "unknown", "": "unknown",
	} {
		if got := DeviceClass(in); got != want {
			t.Errorf("DeviceClass(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCorrectnessPolicy(t *testing.T) {
	failed := &Correctness{Passed: bptr(false), Reason: "max_abs_error 0.2 > tolerance 0.001"}
	tests := []struct {
		name        string
		base, cand  *Correctness
		require     bool
		wantErr     string
		wantPass    bool
		wantFailure string
	}{
		{"absent both", nil, nil, false, "", true, ""},
		{"candidate passed", nil, &Correctness{Passed: bptr(true)}, false, "", true, ""},
		{"candidate failed", nil, failed, false, "", false, "tolerance 0.001"},
		{"candidate non-finite outputs", nil, &Correctness{Passed: bptr(true), FiniteOutputs: bptr(false)}, false, "", false, "finite_outputs is false"},
		{"baseline failed", failed, nil, false, "baseline: correctness.passed is false", false, ""},
		{"required but absent", nil, nil, true, "correctness is required", false, ""},
		{"required but not checked", nil, &Correctness{Checked: bptr(false)}, true, "correctness is required", false, ""},
		{"required and passed", nil, &Correctness{Checked: bptr(true), Passed: bptr(true), FiniteOutputs: bptr(true)}, true, "", true, ""},
		{"required and failed is a failure not invalid", nil, failed, true, "", false, "correctness.passed is false"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, c := fixture(), fixture()
			b.Correctness, c.Correctness = tt.base, tt.cand
			p := DefaultPolicy()
			p.RequireCorrectness = tt.require
			r, err := CompareWithPolicy(b, c, p)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if r.Passed != tt.wantPass {
				t.Fatalf("passed = %v, want %v (%+v)", r.Passed, tt.wantPass, r)
			}
			if tt.wantFailure != "" && !strings.Contains(strings.Join(r.Failures, "\n"), tt.wantFailure) {
				t.Fatalf("failures %v missing %q", r.Failures, tt.wantFailure)
			}
		})
	}
}

func TestReportStatusPolicy(t *testing.T) {
	notRun := func(r *Report) { r.Status, r.StatusReason, r.Metrics = ReportNotRun, "CUDA unavailable", Metrics{} }
	fail := func(r *Report) { r.Status, r.StatusReason, r.Metrics = ReportFail, "kernel crashed", Metrics{} }
	tests := []struct {
		name       string
		base, cand func(*Report)
		wantErr    string
		wantPass   bool
	}{
		{"explicit PASS", func(r *Report) { r.Status = ReportPass }, func(r *Report) { r.Status = ReportPass }, "", true},
		{"candidate NOT_RUN is invalid", nil, notRun, "candidate: status NOT_RUN (CUDA unavailable)", false},
		{"candidate FAIL fails", nil, fail, "", false},
		{"baseline NOT_RUN is invalid", notRun, nil, "baseline: status NOT_RUN", false},
		{"baseline FAIL is invalid", fail, nil, "baseline: status FAIL", false},
		{"unknown candidate status", nil, func(r *Report) { r.Status = "SKIPPED" }, "candidate: invalid report", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, c := fixture(), fixture()
			if tt.base != nil {
				tt.base(&b)
			}
			if tt.cand != nil {
				tt.cand(&c)
			}
			r, err := CompareWithPolicy(b, c, DefaultPolicy())
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if r.Passed != tt.wantPass {
				t.Fatalf("passed = %v, want %v", r.Passed, tt.wantPass)
			}
		})
	}
}

func TestBothReportsInvalidReportsBoth(t *testing.T) {
	b, c := fixture(), fixture()
	b.Workload.Model = ""
	c.Metrics.P95 = nan()
	_, err := CompareWithPolicy(b, c, DefaultPolicy())
	if err == nil {
		t.Fatal("expected error")
	}
	for _, want := range []string{"baseline: invalid report: workload.model", "candidate: invalid report: metrics.p95_ms"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q missing %q", err, want)
		}
	}
}

func TestNonFiniteRegressionRejected(t *testing.T) {
	b, c := fixture(), fixture()
	b.Metrics = Metrics{P50: 1e-300, P95: 1e-300, Throughput: 100}
	c.Metrics = Metrics{P50: 1e-300, P95: 1e300, Throughput: 100}
	if _, err := CompareWithPolicy(b, c, DefaultPolicy()); err == nil || !strings.Contains(err.Error(), "not a finite number") {
		t.Fatalf("got %v", err)
	}
}
