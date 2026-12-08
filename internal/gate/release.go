package gate

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/haythem-farjallah/inferqual/internal/selection"
)

// Suite evidence statuses. Only an accepted PASS contributes to qualification.
const (
	SuitePass        = "PASS"
	SuiteFail        = "FAIL"
	SuiteNotRun      = "NOT_RUN"
	SuiteUnavailable = "UNAVAILABLE"
	SuiteError       = "ERROR"
	// SuiteMissing is never valid input; it marks a required suite with no record.
	SuiteMissing = "MISSING"
)

var suiteStatuses = map[string]bool{SuitePass: true, SuiteFail: true, SuiteNotRun: true, SuiteUnavailable: true, SuiteError: true}

// Artifact kinds. Only log artifacts are opaque; every other kind is parsed
// and validated when it supports a PASS.
const (
	ArtifactBenchmarkReport = "benchmark_report" // candidate run report (workload, kubernetes, numa)
	ArtifactBaselineReport  = "baseline_report"  // baseline report the gate compared against
	ArtifactGateDiagnostic  = "gate_diagnostic"  // `inferqual -report` output of the compare gate
	ArtifactGoTestJSON      = "go_test_json"     // `go test -json` output
	ArtifactK8sJob          = "k8s_job"          // final `kubectl get job NAME -o json`
	ArtifactLog             = "log"              // any other file; hash-checked only
)

var artifactKinds = map[string]bool{
	ArtifactBenchmarkReport: true, ArtifactBaselineReport: true, ArtifactGateDiagnostic: true,
	ArtifactGoTestJSON: true, ArtifactK8sJob: true, ArtifactLog: true,
}

// workloadSuites map a workload suite to the device class its reports must
// have. A PASS for these suites must carry a correctness-gated comparison.
var workloadSuites = map[string]string{"cpu": "cpu", "gpu": "gpu", "tpu": "tpu"}

// Release verdicts and their exit codes.
const (
	VerdictQualified    = "QUALIFIED"     // 0: every required suite has an accepted PASS
	VerdictNotQualified = "NOT_QUALIFIED" // 1: at least one valid FAIL record
	VerdictIncomplete   = "INCOMPLETE"    // 2: required evidence missing, not run, unavailable, errored or rejected
	VerdictInvalid      = "INVALID"       // 2: malformed, stale or inconsistent plan/evidence
)

type Artifact struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Kind   string `json:"kind"`
}

// SuiteRecord is one suite's evidence as produced by CI.
type SuiteRecord struct {
	Suite     string     `json:"suite"`
	Status    string     `json:"status"`
	Reason    string     `json:"reason,omitempty"`
	Artifacts []Artifact `json:"artifacts,omitempty"`
}

// Evidence is the evidence file, bound to one plan and one commit pair.
type Evidence struct {
	Schema       int           `json:"schema_version"`
	BaseSHA      string        `json:"base_sha"`
	CandidateSHA string        `json:"candidate_sha"`
	PlanSHA256   string        `json:"plan_sha256"`
	Suites       []SuiteRecord `json:"suites"`
}

// SuiteOutcome is the per-suite decision. Problems lists why a record was
// not accepted (missing/mismatched artifacts, invalid report, ...).
type SuiteOutcome struct {
	Suite     string   `json:"suite"`
	Required  bool     `json:"required"`
	Status    string   `json:"status"`
	Accepted  bool     `json:"accepted"`
	Blocking  bool     `json:"blocking"`
	Reason    string   `json:"reason,omitempty"`
	Problems  []string `json:"problems,omitempty"`
	Artifacts []string `json:"artifacts,omitempty"`
}

type ReleaseResult struct {
	Verdict string         `json:"verdict"`
	Suites  []SuiteOutcome `json:"suites"`
}

// ExitCode maps a verdict to the CLI exit code.
func ExitCode(verdict string) int {
	switch verdict {
	case VerdictQualified:
		return 0
	case VerdictNotQualified:
		return 1
	}
	return 2
}

// LoadPlan strictly decodes a qualplan output file and validates it,
// including its digest.
func LoadPlan(path string) (selection.Plan, error) {
	var p selection.Plan
	b, err := os.ReadFile(path)
	if err != nil {
		return p, err
	}
	if err := decodeOne(b, &p, true); err != nil {
		return p, fmt.Errorf("%s: %w", path, err)
	}
	if err := ValidatePlan(p); err != nil {
		return p, fmt.Errorf("%s: %w", path, err)
	}
	return p, nil
}

func knownSuite(s string) bool {
	for _, k := range selection.Suites() {
		if k == s {
			return true
		}
	}
	return false
}

// ValidatePlan rejects plans that cannot drive a release decision. A plan
// with no required suites is invalid: a plan alone never qualifies anything.
func ValidatePlan(p selection.Plan) error {
	var probs []string
	add := func(format string, a ...any) { probs = append(probs, fmt.Sprintf(format, a...)) }
	if p.SchemaVersion != 1 {
		add("schema_version must be 1, got %d", p.SchemaVersion)
	}
	if !selection.IsCommitSHA(p.BaseSHA) {
		add("base_sha must be a full 40-hex commit SHA, got %q", p.BaseSHA)
	}
	if !selection.IsCommitSHA(p.CandidateSHA) {
		add("candidate_sha must be a full 40-hex commit SHA, got %q", p.CandidateSHA)
	}
	if len(p.Required) == 0 {
		add("no required suites; an empty plan cannot qualify a release")
	}
	seen := map[string]bool{}
	for _, s := range p.Required {
		switch {
		case !knownSuite(s):
			add("unknown required suite %q (known: %s)", s, strings.Join(selection.Suites(), ", "))
		case seen[s]:
			add("required suite %q listed twice", s)
		case len(p.Reasons[s]) == 0:
			add("required suite %q has no reasons", s)
		}
		seen[s] = true
	}
	var extra []string
	for s := range p.Reasons {
		if !seen[s] {
			extra = append(extra, s)
		}
	}
	sort.Strings(extra)
	for _, s := range extra {
		add("reasons given for suite %q which is not required", s)
	}
	if digest, err := p.Digest(); err != nil {
		add("cannot compute digest: %v", err)
	} else if p.PlanSHA256 != digest {
		add("plan_sha256 %q does not match the plan's canonical digest %q", p.PlanSHA256, digest)
	}
	if len(probs) > 0 {
		return fmt.Errorf("invalid plan: %s", strings.Join(probs, "; "))
	}
	return nil
}

// LoadEvidence strictly decodes and validates an evidence file.
func LoadEvidence(path string) (Evidence, error) {
	var e Evidence
	b, err := os.ReadFile(path)
	if err != nil {
		return e, err
	}
	if err := decodeOne(b, &e, true); err != nil {
		return e, fmt.Errorf("%s: %w", path, err)
	}
	if err := ValidateEvidence(e); err != nil {
		return e, fmt.Errorf("%s: %w", path, err)
	}
	return e, nil
}

// TrustedBaselines is the release owner's approved baseline configuration:
// for each workload suite, the sha256 of every baseline report that may be
// compared against. It must come from a trusted source (for example a file
// on the protected default branch), never from the suite producers.
type TrustedBaselines struct {
	Schema    int                 `json:"schema_version"`
	Baselines map[string][]string `json:"baselines"`
}

// LoadTrustedBaselines strictly decodes and validates a trusted baseline file.
func LoadTrustedBaselines(path string) (TrustedBaselines, error) {
	var t TrustedBaselines
	b, err := os.ReadFile(path)
	if err != nil {
		return t, err
	}
	if err := decodeOne(b, &t, true); err != nil {
		return t, fmt.Errorf("%s: %w", path, err)
	}
	var probs []string
	if t.Schema != 1 {
		probs = append(probs, fmt.Sprintf("schema_version must be 1, got %d", t.Schema))
	}
	for suite, sums := range t.Baselines {
		if _, ok := workloadSuites[suite]; !ok {
			probs = append(probs, fmt.Sprintf("baselines.%s: not a workload suite (want cpu, gpu or tpu)", suite))
		}
		if len(sums) == 0 {
			probs = append(probs, fmt.Sprintf("baselines.%s: empty list", suite))
		}
		for _, s := range sums {
			if !selection.IsSHA256(s) {
				probs = append(probs, fmt.Sprintf("baselines.%s: %q is not a 64-hex SHA-256", suite, s))
			}
		}
	}
	if len(probs) > 0 {
		sort.Strings(probs)
		return t, fmt.Errorf("%s: invalid trusted baselines: %s", path, strings.Join(probs, "; "))
	}
	return t, nil
}

func (t TrustedBaselines) approves(suite, sum string) bool {
	for _, s := range t.Baselines[suite] {
		if s == sum {
			return true
		}
	}
	return false
}

// ValidateEvidence checks the structure of an evidence file on its own. It
// does not read artifacts or compare against a plan (see Qualify).
func ValidateEvidence(e Evidence) error {
	var probs []string
	add := func(format string, a ...any) { probs = append(probs, fmt.Sprintf(format, a...)) }
	if e.Schema != 1 {
		add("schema_version must be 1, got %d", e.Schema)
	}
	if !selection.IsCommitSHA(e.BaseSHA) {
		add("base_sha must be a full 40-hex commit SHA, got %q", e.BaseSHA)
	}
	if !selection.IsCommitSHA(e.CandidateSHA) {
		add("candidate_sha must be a full 40-hex commit SHA, got %q", e.CandidateSHA)
	}
	if !selection.IsSHA256(e.PlanSHA256) {
		add("plan_sha256 must be a 64-hex SHA-256, got %q", e.PlanSHA256)
	}
	seen := map[string]bool{}
	for i, r := range e.Suites {
		at := fmt.Sprintf("suites[%d]", i)
		switch {
		case !knownSuite(r.Suite):
			add("%s.suite: unknown suite %q (known: %s)", at, r.Suite, strings.Join(selection.Suites(), ", "))
		case seen[r.Suite]:
			add("%s.suite: duplicate record for %q", at, r.Suite)
		}
		seen[r.Suite] = true
		if !suiteStatuses[r.Status] {
			add("%s.status: unknown status %q (want PASS, FAIL, NOT_RUN, UNAVAILABLE or ERROR)", at, r.Status)
		}
		if r.Status != SuitePass && strings.TrimSpace(r.Reason) == "" {
			add("%s.reason: required when status is %s", at, r.Status)
		}
		if r.Status == SuitePass && len(r.Artifacts) == 0 {
			add("%s.artifacts: a PASS record needs at least one artifact", at)
		}
		paths := map[string]bool{}
		for j, a := range r.Artifacts {
			aat := fmt.Sprintf("%s.artifacts[%d]", at, j)
			if !fs.ValidPath(a.Path) || a.Path == "." {
				add("%s.path: %q must be a relative slash-separated path without '..' or a leading '/'", aat, a.Path)
			}
			if paths[a.Path] {
				add("%s.path: %q listed twice", aat, a.Path)
			}
			paths[a.Path] = true
			if !selection.IsSHA256(a.SHA256) {
				add("%s.sha256: must be a 64-hex SHA-256, got %q", aat, a.SHA256)
			}
			if !artifactKinds[a.Kind] {
				add("%s.kind: unknown kind %q (want benchmark_report, baseline_report, gate_diagnostic, go_test_json, k8s_job or log)", aat, a.Kind)
			}
		}
	}
	if len(probs) > 0 {
		return fmt.Errorf("invalid evidence: %s", strings.Join(probs, "; "))
	}
	return nil
}

// Qualify decides a release from a plan, its evidence and the artifact root
// that evidence paths are relative to. It returns an error (verdict INVALID)
// for malformed, stale or inconsistent inputs. Otherwise:
//   - each required suite needs exactly one PASS record whose artifacts all
//     exist, match their sha256 and, for workload suites, prove a passing,
//     correctness-checked comparison of a candidate built at candidate_sha;
//   - a valid FAIL on any suite gives NOT_QUALIFIED (exit 1), which takes
//     precedence over everything except INVALID;
//   - otherwise any missing, NOT_RUN, UNAVAILABLE, ERROR or rejected record
//     gives INCOMPLETE (exit 2);
//   - records for suites the plan does not require are verified the same way
//     but never count toward qualification.
//
// A workload suite PASS is accepted only when its baseline_report sha256 is
// listed for that suite in trusted, and when re-running the comparison on the
// verified reports passes; the diagnostic's own verdict is never trusted.
func Qualify(p selection.Plan, e Evidence, root fs.FS, trusted TrustedBaselines) (ReleaseResult, error) {
	invalid := ReleaseResult{Verdict: VerdictInvalid}
	if err := ValidatePlan(p); err != nil {
		return invalid, err
	}
	if err := ValidateEvidence(e); err != nil {
		return invalid, err
	}
	var stale []string
	for _, f := range []struct{ name, plan, ev string }{
		{"base_sha", p.BaseSHA, e.BaseSHA},
		{"candidate_sha", p.CandidateSHA, e.CandidateSHA},
		{"plan_sha256", p.PlanSHA256, e.PlanSHA256},
	} {
		if f.plan != f.ev {
			stale = append(stale, fmt.Sprintf("%s plan=%s evidence=%s", f.name, f.plan, f.ev))
		}
	}
	if len(stale) > 0 {
		return invalid, fmt.Errorf("stale evidence: does not belong to this plan: %s", strings.Join(stale, "; "))
	}

	byName := map[string]SuiteRecord{}
	for _, r := range e.Suites {
		byName[r.Suite] = r
	}
	required := map[string]bool{}
	var out ReleaseResult
	failed, incomplete := false, false
	decide := func(o *SuiteOutcome, r SuiteRecord) {
		o.Problems = verifyRecord(r, p.CandidateSHA, root, trusted)
		for _, a := range r.Artifacts {
			o.Artifacts = append(o.Artifacts, a.Path)
		}
		valid := len(o.Problems) == 0
		o.Accepted = valid && r.Status == SuitePass
		switch {
		case !valid:
			o.Blocking, incomplete = true, true
		case r.Status == SuiteFail:
			o.Blocking, failed = true, true
		case o.Required && r.Status != SuitePass:
			o.Blocking, incomplete = true, true
		}
	}
	for _, s := range p.Required {
		required[s] = true
		o := SuiteOutcome{Suite: s, Required: true}
		r, ok := byName[s]
		if !ok {
			o.Status, o.Reason, o.Blocking, incomplete = SuiteMissing, "no evidence record for required suite", true, true
		} else {
			o.Status, o.Reason = r.Status, r.Reason
			decide(&o, r)
		}
		out.Suites = append(out.Suites, o)
	}
	var extras []string
	for name := range byName {
		if !required[name] {
			extras = append(extras, name)
		}
	}
	sort.Strings(extras)
	for _, name := range extras {
		r := byName[name]
		o := SuiteOutcome{Suite: name, Status: r.Status, Reason: r.Reason}
		decide(&o, r)
		out.Suites = append(out.Suites, o)
	}
	switch {
	case failed:
		out.Verdict = VerdictNotQualified
	case incomplete:
		out.Verdict = VerdictIncomplete
	default:
		out.Verdict = VerdictQualified
	}
	return out, nil
}

// verifyRecord checks every artifact of r and, for a PASS, that its
// artifacts prove the suite really passed at candidateSHA.
func verifyRecord(r SuiteRecord, candidateSHA string, root fs.FS, trusted TrustedBaselines) []string {
	var probs []string
	add := func(format string, a ...any) { probs = append(probs, fmt.Sprintf(format, a...)) }
	contents := map[string][]byte{}
	byKind := map[string][]Artifact{}
	for _, a := range r.Artifacts {
		b, err := fs.ReadFile(root, a.Path)
		if err != nil {
			add("artifact %s: %v", a.Path, unwrapPathError(err))
			continue
		}
		if got := SHA256Hex(b); got != a.SHA256 {
			add("artifact %s: sha256 mismatch: evidence=%s file=%s", a.Path, a.SHA256, got)
			continue
		}
		contents[a.Path] = b
		byKind[a.Kind] = append(byKind[a.Kind], a)
	}
	if r.Status != SuitePass || len(probs) > 0 {
		return probs
	}
	// need reports whether exactly n artifacts of each kind are present.
	need := func(counts map[string]int) bool {
		ok := true
		for _, k := range []string{ArtifactBenchmarkReport, ArtifactBaselineReport, ArtifactGateDiagnostic, ArtifactK8sJob} {
			if n, want := len(byKind[k]), counts[k]; n != want && !(want < 0 && n > 0) {
				add("suite %s PASS needs %s %s artifact(s), got %d", r.Suite, countText(want), k, n)
				ok = false
			}
		}
		return ok
	}
	body := func(a Artifact) []byte { return contents[a.Path] }

	switch class, workload := workloadSuites[r.Suite]; {
	case workload:
		if !need(map[string]int{ArtifactBenchmarkReport: 1, ArtifactBaselineReport: 1, ArtifactGateDiagnostic: 1}) {
			return probs
		}
		if ba := byKind[ArtifactBaselineReport][0]; !trusted.approves(r.Suite, ba.SHA256) {
			add("baseline_report %s: sha256 %s is not an approved %s baseline in the trusted baseline configuration", ba.Path, ba.SHA256, r.Suite)
		}
		probs = append(probs, checkComparison(class, byKind, body, candidateSHA)...)
	case r.Suite == "unit":
		if len(byKind[ArtifactGoTestJSON]) == 0 {
			add("suite unit PASS needs at least one go_test_json artifact")
		}
		for _, a := range byKind[ArtifactGoTestJSON] {
			if err := checkGoTestJSON(body(a)); err != nil {
				add("go_test_json %s: %v", a.Path, err)
			}
		}
	case r.Suite == "kubernetes":
		if !need(map[string]int{ArtifactBenchmarkReport: 1, ArtifactK8sJob: 1}) {
			return probs
		}
		if err := checkK8sJob(body(byKind[ArtifactK8sJob][0])); err != nil {
			add("k8s_job %s: %v", byKind[ArtifactK8sJob][0].Path, err)
		}
		rep := byKind[ArtifactBenchmarkReport][0]
		if _, errs := checkRunReport(body(rep), candidateSHA, false); len(errs) > 0 {
			add("benchmark_report %s: %s", rep.Path, strings.Join(errs, "; "))
		}
	case r.Suite == "numa":
		if !need(map[string]int{ArtifactBenchmarkReport: 1}) {
			return probs
		}
		rep := byKind[ArtifactBenchmarkReport][0]
		errs := checkNUMA(body(rep))
		if _, more := checkRunReport(body(rep), candidateSHA, false); len(more) > 0 {
			errs = append(more, errs...)
		}
		if len(errs) > 0 {
			add("benchmark_report %s: %s", rep.Path, strings.Join(errs, "; "))
		}
	default:
		add("suite %s has no PASS evidence rule", r.Suite)
	}
	return probs
}

func countText(n int) string {
	if n < 0 {
		return "at least one"
	}
	return fmt.Sprintf("exactly %d", n)
}

// checkRunReport validates a measured PASS report. A candidate report must
// record provenance.git_commit == sha; a baseline report must record a valid
// commit that is not sha (comparing a candidate with itself proves nothing).
// Neither may come from a dirty working tree.
func checkRunReport(b []byte, sha string, baseline bool) (Report, []string) {
	rep, err := Parse(b)
	if err == nil {
		err = Validate(rep)
	}
	if err != nil {
		return rep, []string{err.Error()}
	}
	var probs []string
	if rep.Status != "" && rep.Status != ReportPass {
		probs = append(probs, "status is "+rep.Status)
	}
	if c := rep.Correctness; c == nil || c.Checked == nil || !*c.Checked || c.Passed == nil || !*c.Passed || c.FiniteOutputs == nil || !*c.FiniteOutputs {
		probs = append(probs, "correctness must have checked=true, passed=true and finite_outputs=true")
	}
	commit, _ := rep.Provenance["git_commit"].(string)
	switch {
	case !selection.IsCommitSHA(commit):
		probs = append(probs, fmt.Sprintf("provenance.git_commit must be a full 40-hex commit SHA, got %v", rep.Provenance["git_commit"]))
	case baseline && commit == sha:
		probs = append(probs, "baseline provenance.git_commit equals candidate_sha; a baseline must come from a different revision")
	case !baseline && commit != sha:
		probs = append(probs, fmt.Sprintf("provenance.git_commit %s is not candidate_sha %s", commit, sha))
	}
	if dirty, ok := rep.Provenance["git_dirty"].(bool); !ok || dirty {
		probs = append(probs, fmt.Sprintf("provenance.git_dirty must be false, got %v", rep.Provenance["git_dirty"]))
	}
	return rep, probs
}

// checkComparison validates the candidate report, the baseline report and the
// gate diagnostic that compared them.
func checkComparison(class string, byKind map[string][]Artifact, body func(Artifact) []byte, sha string) []string {
	var probs []string
	add := func(format string, a ...any) { probs = append(probs, fmt.Sprintf(format, a...)) }
	ca, ba, da := byKind[ArtifactBenchmarkReport][0], byKind[ArtifactBaselineReport][0], byKind[ArtifactGateDiagnostic][0]
	cand, errs := checkRunReport(body(ca), sha, false)
	for _, e := range errs {
		add("benchmark_report %s: %s", ca.Path, e)
	}
	base, errs := checkRunReport(body(ba), sha, true)
	for _, e := range errs {
		add("baseline_report %s: %s", ba.Path, e)
	}
	if len(probs) > 0 {
		return probs
	}
	if got := DeviceClass(cand.Workload.Device); got != class {
		add("benchmark_report %s: device %q is class %s, suite needs %s", ca.Path, cand.Workload.Device, got, class)
	}

	var d Diagnostic
	if err := decodeOne(body(da), &d, true); err != nil {
		add("gate_diagnostic %s: %v", da.Path, err)
		return probs
	}
	switch {
	case d.Command != "compare" || d.Verdict != "PASS" || d.ExitCode != 0:
		add("gate_diagnostic %s: want a compare PASS with exit_code 0, got %s %s exit %d", da.Path, d.Command, d.Verdict, d.ExitCode)
	case !d.Qualifying || d.Policy == nil || !d.Policy.RequireCorrectness:
		add("gate_diagnostic %s: comparison was not run with -require-correctness, so it does not qualify", da.Path)
	}
	if d.InputSHA256["candidate"] != ca.SHA256 {
		add("gate_diagnostic %s: candidate input sha256 %q is not the benchmark_report artifact %s", da.Path, d.InputSHA256["candidate"], ca.SHA256)
	}
	if d.InputSHA256["baseline"] != ba.SHA256 {
		add("gate_diagnostic %s: baseline input sha256 %q is not the baseline_report artifact %s", da.Path, d.InputSHA256["baseline"], ba.SHA256)
	}
	if d.Workload == nil || *d.Workload != cand.Workload {
		add("gate_diagnostic %s: workload does not match benchmark_report %s", da.Path, ca.Path)
	}
	if d.Policy == nil {
		return probs
	}
	// Recompute the decision from the verified reports under the recorded
	// policy, which may be no looser than the default release thresholds.
	def := DefaultPolicy()
	pol := Policy{
		MaxP95RegressionPercent:        d.Policy.MaxP95RegressionPercent,
		MaxThroughputRegressionPercent: d.Policy.MaxThroughputRegressionPercent,
		MaxP50RegressionPercent:        d.Policy.MaxP50RegressionPercent,
		AllowChanges:                   d.Policy.AllowChanges,
		RequireCorrectness:             true,
	}
	if pol.MaxP95RegressionPercent > def.MaxP95RegressionPercent || pol.MaxThroughputRegressionPercent > def.MaxThroughputRegressionPercent {
		add("gate_diagnostic %s: policy is looser than the release limits (p95 %v%%, throughput %v%%)", da.Path, def.MaxP95RegressionPercent, def.MaxThroughputRegressionPercent)
		return probs
	}
	res, err := CompareWithPolicy(base, cand, pol)
	switch {
	case err != nil:
		add("recomputed comparison of %s against %s: %v", ca.Path, ba.Path, err)
	case !res.Passed:
		why := append([]string{}, res.Failures...)
		for _, c := range res.Checks {
			if !c.Passed {
				why = append(why, fmt.Sprintf("%s regressed %.4g%% (limit %v%%)", c.Metric, c.RegressionPercent, c.LimitPercent))
			}
		}
		add("recomputed comparison of %s against %s fails (diagnostic %s claims PASS): %s", ca.Path, ba.Path, da.Path, strings.Join(why, "; "))
	}
	return probs
}

// checkGoTestJSON validates `go test -json` output: at least one passing
// test, no failure or build failure, and every package ends in pass or skip.
func checkGoTestJSON(b []byte) error {
	type event struct {
		Action  string
		Package string
		Test    string
	}
	passedTests, packagePasses := 0, 0
	final := map[string]string{}
	for i, line := range strings.Split(string(b), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var e event
		if err := decodeOne([]byte(line), &e, false); err != nil {
			return fmt.Errorf("line %d: %v", i+1, err)
		}
		switch {
		case e.Action == "fail" || e.Action == "build-fail":
			return fmt.Errorf("line %d: %s %s %s", i+1, e.Action, e.Package, e.Test)
		case e.Action == "pass" && e.Test != "":
			passedTests++
		case (e.Action == "pass" || e.Action == "skip") && e.Test == "" && e.Package != "":
			final[e.Package] = e.Action
			if e.Action == "pass" {
				packagePasses++
			}
		}
		if e.Package != "" && e.Test == "" && e.Action == "start" {
			final[e.Package] = ""
		}
	}
	for pkg, act := range final {
		if act == "" {
			return fmt.Errorf("package %s has no final pass or skip event", pkg)
		}
	}
	if passedTests == 0 || packagePasses == 0 {
		return fmt.Errorf("no passing tests (tests passed=%d, packages passed=%d)", passedTests, packagePasses)
	}
	return nil
}

// checkK8sJob validates the final state of a batch/v1 Job.
func checkK8sJob(b []byte) error {
	var job struct {
		APIVersion string `json:"apiVersion"`
		Kind       string `json:"kind"`
		Status     struct {
			Succeeded  int `json:"succeeded"`
			Failed     int `json:"failed"`
			Conditions []struct {
				Type   string `json:"type"`
				Status string `json:"status"`
			} `json:"conditions"`
		} `json:"status"`
	}
	if err := decodeOne(b, &job, false); err != nil {
		return err
	}
	if job.APIVersion != "batch/v1" || job.Kind != "Job" {
		return fmt.Errorf("want apiVersion batch/v1 kind Job, got %q %q", job.APIVersion, job.Kind)
	}
	complete := false
	for _, c := range job.Status.Conditions {
		if c.Type == "Failed" && c.Status == "True" {
			return errors.New("Job has condition Failed=True")
		}
		complete = complete || c.Type == "Complete" && c.Status == "True"
	}
	switch {
	case !complete:
		return errors.New("Job has no Complete=True condition")
	case job.Status.Succeeded < 1:
		return fmt.Errorf("status.succeeded is %d", job.Status.Succeeded)
	case job.Status.Failed != 0:
		return fmt.Errorf("status.failed is %d", job.Status.Failed)
	}
	return nil
}

// checkNUMA validates the experiment.numa section emitted by
// benchmarks/numa/locality.py: at least two accessible nodes and finite,
// positive local and remote measurements.
func checkNUMA(b []byte) []string {
	var r struct {
		Experiment struct {
			NUMA *struct {
				Topology struct {
					AccessibleNodes []int `json:"accessible_nodes"`
				} `json:"topology"`
				Comparison struct {
					LocalBandwidth  *float64 `json:"local_bandwidth_gbps"`
					RemoteBandwidth *float64 `json:"remote_bandwidth_gbps"`
					P50Penalty      *float64 `json:"p50_latency_penalty_percent"`
				} `json:"comparison"`
			} `json:"numa"`
		} `json:"experiment"`
	}
	if err := decodeOne(b, &r, false); err != nil {
		return []string{err.Error()}
	}
	n := r.Experiment.NUMA
	if n == nil {
		return []string{"experiment.numa is required"}
	}
	var probs []string
	nodes := map[int]bool{}
	for _, id := range n.Topology.AccessibleNodes {
		nodes[id] = true
	}
	if len(nodes) < 2 {
		probs = append(probs, fmt.Sprintf("experiment.numa.topology.accessible_nodes has %d distinct node(s); fewer than 2 must be NOT_RUN", len(nodes)))
	}
	for name, v := range map[string]*float64{"local_bandwidth_gbps": n.Comparison.LocalBandwidth, "remote_bandwidth_gbps": n.Comparison.RemoteBandwidth} {
		if v == nil || !finitePositive(*v) {
			probs = append(probs, "experiment.numa.comparison."+name+" must be a finite number > 0")
		}
	}
	if v := n.Comparison.P50Penalty; v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		probs = append(probs, "experiment.numa.comparison.p50_latency_penalty_percent must be a finite number")
	}
	sort.Strings(probs)
	return probs
}

func unwrapPathError(err error) error {
	var pe *fs.PathError
	if errors.As(err, &pe) {
		return pe.Err
	}
	return err
}
