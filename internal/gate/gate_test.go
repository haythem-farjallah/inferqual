package gate

import (
	"math"
	"testing"
)

func fixture() Report {
	return Report{Schema: 1, Workload: Workload{Model: "mlp", Batch: 8, Width: 64, Threads: 1, Device: "cpu", Runtime: "torch", Hardware: "host", Iterations: 100, Warmup: 10}, Metrics: Metrics{P50: 1, P95: 2, Throughput: 100}}
}
func TestCompare(t *testing.T) {
	tests := []struct {
		name            string
		p95, throughput float64
		pass            bool
	}{
		{"identical", 2, 100, true}, {"improvement", 1, 120, true}, {"boundary", 2.5, 80, true}, {"latency", 2.6, 100, false}, {"throughput", 2, 79, false}, {"both", 3, 50, false}}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, c := fixture(), fixture()
			c.Metrics.P95 = tt.p95
			c.Metrics.Throughput = tt.throughput
			r, e := Compare(b, c, 25, 20)
			if e != nil || r.Passed != tt.pass {
				t.Fatalf("got %+v, %v", r, e)
			}
		})
	}
}
func TestRejectIncomparable(t *testing.T) {
	b, c := fixture(), fixture()
	c.Workload.Threads = 2
	if _, e := Compare(b, c, 25, 20); e == nil {
		t.Fatal("expected error")
	}
}
func TestRejectInvalidMetrics(t *testing.T) {
	for _, x := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		b, c := fixture(), fixture()
		c.Metrics.Throughput = x
		if _, e := Compare(b, c, 25, 20); e == nil {
			t.Fatal("expected error")
		}
	}
}
func TestRejectInvalidThreshold(t *testing.T) {
	b := fixture()
	if _, e := Compare(b, b, -1, 20); e == nil {
		t.Fatal("expected error")
	}
}
func TestRejectInvalidSchema(t *testing.T) {
	b, c := fixture(), fixture()
	c.Schema = 2
	if _, e := Compare(b, c, 25, 20); e == nil {
		t.Fatal("expected error")
	}
}
func TestRejectInvalidOrdering(t *testing.T) {
	b, c := fixture(), fixture()
	c.Metrics.P50 = 3
	if _, e := Compare(b, c, 25, 20); e == nil {
		t.Fatal("expected error")
	}
}
