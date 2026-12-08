package gate

// Diagnostic is the machine-readable report written by `inferqual -report`.
// A compare diagnostic is also the gate artifact that release evidence for a
// workload suite must reference.
type Diagnostic struct {
	Command  string `json:"command"` // "compare" or "release"
	Verdict  string `json:"verdict"`
	ExitCode int    `json:"exit_code"`
	// Qualifying is true only for a compare PASS under a policy that required
	// correctness, or a QUALIFIED release. A legacy compare PASS is a
	// regression-gate pass, not a qualification.
	Qualifying     bool              `json:"qualifying"`
	Inputs         map[string]string `json:"inputs"`
	InputSHA256    map[string]string `json:"input_sha256,omitempty"`
	Workload       *Workload         `json:"workload,omitempty"` // candidate workload, when comparable
	Policy         *PolicyDoc        `json:"policy,omitempty"`
	BaseSHA        string            `json:"base_sha,omitempty"`
	CandidateSHA   string            `json:"candidate_sha,omitempty"`
	PlanSHA256     string            `json:"plan_sha256,omitempty"`
	Errors         []string          `json:"errors,omitempty"`
	Mismatches     []Mismatch        `json:"mismatches,omitempty"`
	AllowedChanges []Mismatch        `json:"allowed_changes,omitempty"`
	Checks         []Check           `json:"checks,omitempty"`
	Failures       []string          `json:"failures,omitempty"`
	Suites         []SuiteOutcome    `json:"suites,omitempty"`
}

type PolicyDoc struct {
	MaxP50RegressionPercent        *float64 `json:"max_p50_regression_percent"`
	MaxP95RegressionPercent        float64  `json:"max_p95_regression_percent"`
	MaxThroughputRegressionPercent float64  `json:"max_throughput_regression_percent"`
	AllowChanges                   []string `json:"allow_changes"`
	RequireCorrectness             bool     `json:"require_correctness"`
	BoundaryRule                   string   `json:"boundary_rule"`
}

// PolicyDocOf describes p for diagnostics.
func PolicyDocOf(p Policy) *PolicyDoc {
	return &PolicyDoc{
		MaxP50RegressionPercent:        p.MaxP50RegressionPercent,
		MaxP95RegressionPercent:        p.MaxP95RegressionPercent,
		MaxThroughputRegressionPercent: p.MaxThroughputRegressionPercent,
		AllowChanges:                   append([]string{}, p.AllowChanges...),
		RequireCorrectness:             p.RequireCorrectness,
		BoundaryRule:                   "a regression equal to its limit passes; only strictly greater fails",
	}
}
