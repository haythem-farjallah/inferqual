package gate

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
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
type Report struct {
	Schema   int      `json:"schema_version"`
	Workload Workload `json:"workload"`
	Metrics  Metrics  `json:"metrics"`
}
type Check struct {
	Metric            string  `json:"metric"`
	Baseline          float64 `json:"baseline"`
	Candidate         float64 `json:"candidate"`
	RegressionPercent float64 `json:"regression_percent"`
	LimitPercent      float64 `json:"limit_percent"`
	Passed            bool    `json:"passed"`
}
type Result struct {
	Passed bool    `json:"passed"`
	Checks []Check `json:"checks"`
}

func Load(path string) (Report, error) {
	var r Report
	b, err := os.ReadFile(path)
	if err != nil {
		return r, err
	}
	err = json.Unmarshal(b, &r)
	return r, err
}
func valid(x float64) bool { return x > 0 && !math.IsInf(x, 0) && !math.IsNaN(x) }
func Validate(r Report) error {
	w, m := r.Workload, r.Metrics
	if r.Schema != 1 || w.Model == "" || w.Device == "" || w.Runtime == "" || w.Hardware == "" || w.Batch < 1 || w.Width < 1 || w.Threads < 1 || w.Iterations < 2 || w.Warmup < 1 {
		return fmt.Errorf("invalid schema or workload metadata")
	}
	if !valid(m.P50) || !valid(m.P95) || !valid(m.Throughput) || m.P95 < m.P50 {
		return fmt.Errorf("invalid benchmark metrics")
	}
	return nil
}
func Compare(b, c Report, latencyLimit, throughputLimit float64) (Result, error) {
	if err := Validate(b); err != nil {
		return Result{}, fmt.Errorf("baseline: %w", err)
	}
	if err := Validate(c); err != nil {
		return Result{}, fmt.Errorf("candidate: %w", err)
	}
	if b.Workload != c.Workload {
		return Result{}, fmt.Errorf("incomparable workloads: hardware/runtime/device/model/config must match")
	}
	if math.IsNaN(latencyLimit) || math.IsInf(latencyLimit, 0) || latencyLimit < 0 || math.IsNaN(throughputLimit) || math.IsInf(throughputLimit, 0) || throughputLimit < 0 || throughputLimit > 100 {
		return Result{}, fmt.Errorf("invalid regression thresholds")
	}
	checks := []Check{}
	add := func(name string, base, cand, limit float64, lowerBetter bool) {
		delta := (cand - base) / base * 100
		if !lowerBetter {
			delta = -delta
		}
		checks = append(checks, Check{name, base, cand, delta, limit, delta <= limit+1e-9})
	}
	add("p95_ms", b.Metrics.P95, c.Metrics.P95, latencyLimit, true)
	add("samples_per_second", b.Metrics.Throughput, c.Metrics.Throughput, throughputLimit, false)
	out := Result{Passed: true, Checks: checks}
	for _, v := range checks {
		out.Passed = out.Passed && v.Passed
	}
	return out, nil
}
