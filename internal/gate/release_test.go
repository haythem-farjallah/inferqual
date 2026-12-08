package gate

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/haythem-farjallah/inferqual/internal/selection"
)

const (
	baseSHA  = "1111111111111111111111111111111111111111"
	headSHA  = "2222222222222222222222222222222222222222"
	otherSHA = "3333333333333333333333333333333333333333"
)

// boundPlan returns a valid plan requiring suites, bound to baseSHA/headSHA.
func boundPlan(t *testing.T, suites ...string) selection.Plan {
	t.Helper()
	p := selection.Plan{SchemaVersion: 1, BaseSHA: baseSHA, CandidateSHA: headSHA, Required: suites, Reasons: map[string][]string{}}
	for _, s := range suites {
		p.Reasons[s] = []string{"internal/gate/gate.go"}
	}
	return redigest(t, p)
}

func redigest(t *testing.T, p selection.Plan) selection.Plan {
	t.Helper()
	d, err := p.Digest()
	if err != nil {
		t.Fatal(err)
	}
	p.PlanSHA256 = d
	return p
}

// world is an in-memory artifact root.
type world struct{ fs fstest.MapFS }

func newWorld() *world { return &world{fs: fstest.MapFS{}} }

func (w *world) put(path string, body []byte, kind string) Artifact {
	w.fs[path] = &fstest.MapFile{Data: body}
	return Artifact{Path: path, SHA256: SHA256Hex(body), Kind: kind}
}

// trusted approves every baseline report in the world for its suite (the
// first path element), as a release owner's configuration would.
func (w *world) trusted() TrustedBaselines {
	t := TrustedBaselines{Schema: 1, Baselines: map[string][]string{}}
	for p, f := range w.fs {
		if suite, name, ok := strings.Cut(p, "/"); ok && name == "baseline.json" {
			t.Baselines[suite] = append(t.Baselines[suite], SHA256Hex(f.Data))
		}
	}
	return t
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// qualifyingReport is a candidate report that passes every release check.
func qualifyingReport(device string) Report {
	r := fixture()
	r.Workload.Device = device
	r.Provenance = map[string]any{"git_commit": headSHA, "git_dirty": false}
	r.Correctness = &Correctness{Checked: bptr(true), Passed: bptr(true), FiniteOutputs: bptr(true)}
	return r
}

// qualifyingBaseline is the matching baseline, measured at baseSHA.
func qualifyingBaseline(device string) Report {
	r := qualifyingReport(device)
	r.Provenance = map[string]any{"git_commit": baseSHA, "git_dirty": false}
	return r
}

func qualifyingDiagnostic(w Workload, baselineSum, candidateSum string) Diagnostic {
	p := DefaultPolicy()
	p.RequireCorrectness = true
	return Diagnostic{Command: "compare", Verdict: "PASS", Qualifying: true, Inputs: map[string]string{"baseline": "b.json", "candidate": "c.json"},
		InputSHA256: map[string]string{"baseline": baselineSum, "candidate": candidateSum}, Workload: &w, Policy: PolicyDocOf(p)}
}

func (w *world) workload(t *testing.T, suite, device string, mutRep func(*Report), mutDiag func(*Diagnostic), mutRec func(*SuiteRecord)) SuiteRecord {
	t.Helper()
	return w.workloadB(t, suite, device, nil, mutRep, mutDiag, mutRec)
}

// workloadB builds a PASS record for a workload suite; the mutators may break
// the baseline, the candidate report, the diagnostic or the record itself.
func (w *world) workloadB(t *testing.T, suite, device string, mutBase, mutRep func(*Report), mutDiag func(*Diagnostic), mutRec func(*SuiteRecord)) SuiteRecord {
	t.Helper()
	base, rep := qualifyingBaseline(device), qualifyingReport(device)
	if mutBase != nil {
		mutBase(&base)
	}
	if mutRep != nil {
		mutRep(&rep)
	}
	ba := w.put(suite+"/baseline.json", mustMarshal(t, base), ArtifactBaselineReport)
	ra := w.put(suite+"/candidate.json", mustMarshal(t, rep), ArtifactBenchmarkReport)
	d := qualifyingDiagnostic(rep.Workload, ba.SHA256, ra.SHA256)
	if mutDiag != nil {
		mutDiag(&d)
	}
	da := w.put(suite+"/gate.json", mustMarshal(t, d), ArtifactGateDiagnostic)
	rec := SuiteRecord{Suite: suite, Status: SuitePass, Artifacts: []Artifact{ba, ra, da}}
	if mutRec != nil {
		mutRec(&rec)
	}
	return rec
}

const goTestJSONPass = `{"Action":"start","Package":"example/p"}
{"Action":"run","Package":"example/p","Test":"TestA"}
{"Action":"output","Package":"example/p","Test":"TestA","Output":"=== RUN   TestA\n"}
{"Action":"pass","Package":"example/p","Test":"TestA","Elapsed":0}
{"Action":"pass","Package":"example/p","Elapsed":0.01}
{"Action":"start","Package":"example/empty"}
{"Action":"output","Package":"example/empty","Output":"?   \texample/empty\t[no test files]\n"}
{"Action":"skip","Package":"example/empty","Elapsed":0}
`

const k8sJobComplete = `{"apiVersion":"batch/v1","kind":"Job","metadata":{"name":"inferqual-x"},
 "status":{"succeeded":1,"conditions":[{"type":"SuccessCriteriaMet","status":"True"},{"type":"Complete","status":"True"}]}}`

// simple builds a record for a non-workload suite. PASS records carry the
// suite's validated evidence; other statuses carry a log.
func (w *world) simple(suite, status string) SuiteRecord {
	rec := SuiteRecord{Suite: suite, Status: status, Reason: suite + " " + status}
	dir := suite + "/" + strings.ToLower(status)
	if status != SuitePass {
		rec.Artifacts = []Artifact{w.put(dir+".log", []byte(suite+" "+status+"\n"), ArtifactLog)}
		return rec
	}
	switch suite {
	case "unit":
		rec.Artifacts = []Artifact{w.put(dir+"/go-test.json", []byte(goTestJSONPass), ArtifactGoTestJSON)}
	case "kubernetes":
		rec.Artifacts = []Artifact{
			w.put(dir+"/job.json", []byte(k8sJobComplete), ArtifactK8sJob),
			w.put(dir+"/candidate.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport),
		}
	case "numa":
		rec.Artifacts = []Artifact{w.put(dir+"/numa.json", w.numa([]int{0, 1}, 20.0, 12.0), ArtifactBenchmarkReport)}
	}
	return rec
}

func (w *world) mustJSON(v any) []byte {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}

func (w *world) numa(nodes []int, local, remote any) []byte {
	r := qualifyingReport("cpu")
	r.Experiment = map[string]any{"numa": map[string]any{
		"topology":   map[string]any{"accessible_nodes": nodes},
		"comparison": map[string]any{"local_bandwidth_gbps": local, "remote_bandwidth_gbps": remote, "p50_latency_penalty_percent": 12.5},
	}}
	return w.mustJSON(r)
}

func evidence(p selection.Plan, recs ...SuiteRecord) Evidence {
	return Evidence{Schema: 1, BaseSHA: p.BaseSHA, CandidateSHA: p.CandidateSHA, PlanSHA256: p.PlanSHA256, Suites: recs}
}

func blockingSuites(r ReleaseResult) []string {
	var out []string
	for _, s := range r.Suites {
		if s.Blocking {
			out = append(out, s.Suite)
		}
	}
	return out
}

func TestQualifyStatuses(t *testing.T) {
	w := newWorld()
	p := boundPlan(t, "unit", "kubernetes")
	notRun := SuiteRecord{Suite: "kubernetes", Status: SuiteNotRun, Reason: "no cluster"}
	tests := []struct {
		name     string
		recs     []SuiteRecord
		want     string
		blocking []string
	}{
		{"all required pass", []SuiteRecord{w.simple("unit", SuitePass), w.simple("kubernetes", SuitePass)}, VerdictQualified, nil},
		{"required FAIL", []SuiteRecord{w.simple("unit", SuitePass), w.simple("kubernetes", SuiteFail)}, VerdictNotQualified, []string{"kubernetes"}},
		{"FAIL without artifacts is still a valid FAIL", []SuiteRecord{w.simple("unit", SuitePass), {Suite: "kubernetes", Status: SuiteFail, Reason: "job crashed"}}, VerdictNotQualified, []string{"kubernetes"}},
		{"required NOT_RUN", []SuiteRecord{w.simple("unit", SuitePass), notRun}, VerdictIncomplete, []string{"kubernetes"}},
		{"required UNAVAILABLE", []SuiteRecord{w.simple("unit", SuitePass), w.simple("kubernetes", SuiteUnavailable)}, VerdictIncomplete, []string{"kubernetes"}},
		{"required ERROR", []SuiteRecord{w.simple("unit", SuitePass), w.simple("kubernetes", SuiteError)}, VerdictIncomplete, []string{"kubernetes"}},
		{"required missing", []SuiteRecord{w.simple("unit", SuitePass)}, VerdictIncomplete, []string{"kubernetes"}},
		{"no records", nil, VerdictIncomplete, []string{"unit", "kubernetes"}},
		{"FAIL outranks missing", []SuiteRecord{w.simple("unit", SuiteFail)}, VerdictNotQualified, []string{"unit", "kubernetes"}},
		{"extra PASS does not count", []SuiteRecord{w.simple("unit", SuitePass), w.simple("numa", SuitePass)}, VerdictIncomplete, []string{"kubernetes"}},
		{"extra NOT_RUN is informational", []SuiteRecord{w.simple("unit", SuitePass), w.simple("kubernetes", SuitePass), w.simple("numa", SuiteNotRun)}, VerdictQualified, nil},
		{"extra FAIL blocks", []SuiteRecord{w.simple("unit", SuitePass), w.simple("kubernetes", SuitePass), w.simple("numa", SuiteFail)}, VerdictNotQualified, []string{"numa"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := Qualify(p, evidence(p, tt.recs...), w.fs, w.trusted())
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tt.want {
				t.Fatalf("verdict = %s, want %s (%+v)", r.Verdict, tt.want, r.Suites)
			}
			if got := blockingSuites(r); strings.Join(got, ",") != strings.Join(tt.blocking, ",") {
				t.Fatalf("blocking = %v, want %v", got, tt.blocking)
			}
		})
	}
}

// Every way a workload PASS can be unsupported by its artifacts.
func TestQualifyWorkloadArtifacts(t *testing.T) {
	p := boundPlan(t, "cpu")
	tests := []struct {
		name    string
		suite   string
		device  string
		base    func(*Report)
		rep     func(*Report)
		diag    func(*Diagnostic)
		rec     func(*SuiteRecord)
		files   func(fstest.MapFS)
		problem string // empty: accepted
	}{
		{name: "qualifying cpu", suite: "cpu", device: "cpu"},
		{name: "candidate without provenance", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance = nil }, problem: "benchmark_report cpu/candidate.json: provenance.git_commit must be a full 40-hex"},
		{name: "candidate null git_commit", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance = map[string]any{"git_commit": nil} }, problem: "provenance.git_commit must be"},
		{name: "candidate short git_commit", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance["git_commit"] = headSHA[:12] }, problem: "provenance.git_commit must be"},
		{name: "candidate dirty tree", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance["git_dirty"] = true }, problem: "benchmark_report cpu/candidate.json: provenance.git_dirty must be false, got true"},
		{name: "candidate git_dirty absent", suite: "cpu", device: "cpu", rep: func(r *Report) { delete(r.Provenance, "git_dirty") }, problem: "provenance.git_dirty must be false, got <nil>"},
		{name: "candidate git_dirty not a bool", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance["git_dirty"] = "false" }, problem: "provenance.git_dirty must be false, got false"},
		{name: "baseline git_dirty absent", suite: "cpu", device: "cpu", base: func(r *Report) { delete(r.Provenance, "git_dirty") }, problem: "baseline_report cpu/baseline.json: provenance.git_dirty must be false"},
		{name: "baseline without provenance", suite: "cpu", device: "cpu", base: func(r *Report) { r.Provenance = nil }, problem: "baseline_report cpu/baseline.json: provenance.git_commit must be"},
		{name: "baseline from candidate commit", suite: "cpu", device: "cpu", base: func(r *Report) { r.Provenance["git_commit"] = headSHA }, problem: "equals candidate_sha"},
		{name: "baseline from older reviewed commit", suite: "cpu", device: "cpu", base: func(r *Report) { r.Provenance["git_commit"] = otherSHA }},
		{name: "baseline dirty tree", suite: "cpu", device: "cpu", base: func(r *Report) { r.Provenance["git_dirty"] = true }, problem: "baseline_report cpu/baseline.json: provenance.git_dirty"},
		{name: "baseline correctness absent", suite: "cpu", device: "cpu", base: func(r *Report) { r.Correctness = nil }, problem: "baseline_report cpu/baseline.json: correctness must"},
		{name: "baseline invalid metrics", suite: "cpu", device: "cpu", base: func(r *Report) { r.Metrics.P50 = 0 }, problem: "baseline_report cpu/baseline.json: report: invalid report: metrics.p50_ms"},
		{name: "baseline other hardware", suite: "cpu", device: "cpu", base: func(r *Report) { r.Workload.Hardware = "other" }, problem: `workload.hardware baseline="other"`},
		{name: "baseline other device class", suite: "gpu", device: "cuda", base: func(r *Report) { r.Workload.Device = "cpu" }, problem: `workload.device baseline="cpu"`},
		{name: "baseline other runtime not allowed", suite: "cpu", device: "cpu", base: func(r *Report) { r.Workload.Runtime = "old" }, problem: `workload.runtime baseline="old"`},
		{name: "baseline runtime allowed by gate", suite: "cpu", device: "cpu", base: func(r *Report) { r.Workload.Runtime = "old" },
			diag: func(d *Diagnostic) {
				d.AllowedChanges = []Mismatch{{Field: "runtime", Baseline: "old", Candidate: d.Workload.Runtime}}
				d.Policy.AllowChanges = []string{"runtime"}
			}},
		{name: "runtime change not in recorded policy", suite: "cpu", device: "cpu", base: func(r *Report) { r.Workload.Runtime = "old" },
			diag: func(d *Diagnostic) {
				d.AllowedChanges = []Mismatch{{Field: "runtime", Baseline: "old", Candidate: d.Workload.Runtime}}
			}, problem: `workload.runtime baseline="old"`},
		{name: "regressed candidate with PASS diagnostic", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Metrics.P95 *= 2; r.Metrics.Throughput /= 2 },
			problem: "recomputed comparison of cpu/candidate.json against cpu/baseline.json fails (diagnostic cpu/gate.json claims PASS): p95_ms regressed 100% (limit 25%); samples_per_second regressed 50% (limit 20%)"},
		{name: "regression at the limit passes", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Metrics.P95 *= 1.25 }},
		{name: "regression within looser recorded policy", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Metrics.P95 *= 1.5 },
			diag: func(d *Diagnostic) { d.Policy.MaxP95RegressionPercent = 60 }, problem: "policy is looser than the release limits"},
		{name: "looser throughput policy", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.Policy.MaxThroughputRegressionPercent = 21 }, problem: "policy is looser"},
		{name: "stricter recorded policy is applied", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Metrics.P95 *= 1.1 },
			diag: func(d *Diagnostic) { d.Policy.MaxP95RegressionPercent = 5 }, problem: "p95_ms regressed 10% (limit 5%)"},
		{name: "recorded p50 limit is applied", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Metrics.P50 *= 1.2 },
			diag: func(d *Diagnostic) { v := 10.0; d.Policy.MaxP50RegressionPercent = &v }, problem: "p50_ms regressed 20% (limit 10%)"},
		{name: "diagnostic without policy", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.Policy = nil }, problem: "-require-correctness"},
		{name: "allowed change cannot cover hardware", suite: "cpu", device: "cpu", base: func(r *Report) { r.Workload.Hardware = "other" },
			diag: func(d *Diagnostic) { d.AllowedChanges = []Mismatch{{Field: "hardware"}} }, problem: "workload.hardware"},
		{name: "diagnostic for another baseline", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.InputSHA256["baseline"] = strings.Repeat("a", 64) }, problem: "baseline input sha256"},
		{name: "baseline artifact missing", suite: "cpu", device: "cpu", rec: func(r *SuiteRecord) { r.Artifacts = r.Artifacts[1:] }, problem: "needs exactly 1 baseline_report"},
		{name: "artifact file missing", suite: "cpu", device: "cpu", files: func(f fstest.MapFS) { delete(f, "cpu/candidate.json") }, problem: "file does not exist"},
		{name: "artifact hash mismatch", suite: "cpu", device: "cpu", files: func(f fstest.MapFS) { f["cpu/gate.json"] = &fstest.MapFile{Data: []byte("{}")} }, problem: "sha256 mismatch"},
		{name: "correctness absent", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Correctness = nil }, problem: "correctness must have checked=true"},
		{name: "correctness not checked", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Correctness = &Correctness{Checked: bptr(false)} }, problem: "correctness must"},
		{name: "correctness failed", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Correctness.Passed = bptr(false) }, problem: "correctness must"},
		{name: "finite_outputs absent", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Correctness.FiniteOutputs = nil }, problem: "finite_outputs=true"},
		{name: "non-finite outputs", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Correctness.FiniteOutputs = bptr(false) }, problem: "finite_outputs=true"},
		{name: "report from another commit", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance["git_commit"] = otherSHA }, problem: "is not candidate_sha"},
		{name: "git_commit wrong type", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Provenance["git_commit"] = 42 }, problem: "provenance.git_commit must be"},
		{name: "invalid report metrics", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Metrics.P95 = 0.5 }, problem: "metrics.p95_ms"},
		{name: "NOT_RUN report under PASS", suite: "cpu", device: "cpu", rep: func(r *Report) { r.Status, r.StatusReason = ReportNotRun, "x" }, problem: "status is NOT_RUN"},
		{name: "cpu report for gpu suite", suite: "gpu", device: "cpu", problem: "suite needs gpu"},
		{name: "xla report for tpu suite", suite: "tpu", device: "xla:0", problem: "suite needs tpu"},
		{name: "diagnostic not correctness-gated", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.Qualifying = false; d.Policy.RequireCorrectness = false }, problem: "-require-correctness"},
		{name: "diagnostic says FAIL", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.Verdict, d.ExitCode = "FAIL", 1 }, problem: "want a compare PASS"},
		{name: "diagnostic is a release report", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.Command = "release" }, problem: "want a compare PASS"},
		{name: "diagnostic for another report", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.InputSHA256["candidate"] = strings.Repeat("a", 64) }, problem: "candidate input sha256"},
		{name: "diagnostic workload differs", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { w := *d.Workload; w.Batch = 99; d.Workload = &w }, problem: "workload does not match"},
		{name: "diagnostic without workload", suite: "cpu", device: "cpu", diag: func(d *Diagnostic) { d.Workload = nil }, problem: "workload does not match"},
		{name: "only log artifacts", suite: "cpu", device: "cpu", rec: func(r *SuiteRecord) {
			for i := range r.Artifacts {
				r.Artifacts[i].Kind = ArtifactLog
			}
		}, problem: "needs exactly 1 benchmark_report"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := newWorld()
			pl := p
			if tt.suite != "cpu" {
				pl = boundPlan(t, tt.suite)
			}
			rec := w.workloadB(t, tt.suite, tt.device, tt.base, tt.rep, tt.diag, tt.rec)
			if tt.files != nil {
				tt.files(w.fs)
			}
			r, err := Qualify(pl, evidence(pl, rec), w.fs, w.trusted())
			if err != nil {
				t.Fatal(err)
			}
			o := r.Suites[0]
			if tt.problem == "" {
				if !o.Accepted || r.Verdict != VerdictQualified {
					t.Fatalf("not accepted: %+v", o)
				}
				return
			}
			if o.Accepted || !o.Blocking || r.Verdict != VerdictIncomplete || !strings.Contains(strings.Join(o.Problems, "\n"), tt.problem) {
				t.Fatalf("verdict %s, outcome %+v; want problem %q", r.Verdict, o, tt.problem)
			}
		})
	}
}

func TestQualifyDuplicateKeysInArtifacts(t *testing.T) {
	p := boundPlan(t, "cpu")
	for _, which := range []string{"cpu/candidate.json", "cpu/gate.json"} {
		t.Run(which, func(t *testing.T) {
			w := newWorld()
			rec := w.workload(t, "cpu", "cpu", nil, nil, nil)
			body := string(w.fs[which].Data)
			body = strings.Replace(body, "{", `{"verdict":"FAIL",`, 1)
			if which == "cpu/candidate.json" {
				body = strings.Replace(string(w.fs[which].Data), "{", `{"schema_version":2,`, 1)
			}
			for i := range rec.Artifacts {
				if rec.Artifacts[i].Path == which {
					rec.Artifacts[i] = w.put(which, []byte(body), rec.Artifacts[i].Kind)
				}
			}
			r, err := Qualify(p, evidence(p, rec), w.fs, w.trusted())
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != VerdictIncomplete || !strings.Contains(strings.Join(r.Suites[0].Problems, ""), "duplicate JSON key") {
				t.Fatalf("got %+v", r)
			}
		})
	}
}

func TestQualifyFailPrecedence(t *testing.T) {
	w := newWorld()
	p := boundPlan(t, "unit", "cpu")
	badPass := w.workload(t, "cpu", "cpu", func(r *Report) { r.Correctness = nil }, nil, nil)
	r, err := Qualify(p, evidence(p, w.simple("unit", SuiteFail), badPass), w.fs, w.trusted())
	if err != nil || r.Verdict != VerdictNotQualified || ExitCode(r.Verdict) != 1 {
		t.Fatalf("valid FAIL must win: %v %+v", err, r)
	}
	// A FAIL record whose artifact does not verify is not a valid FAIL.
	badFail := w.simple("unit", SuiteFail)
	badFail.Artifacts[0].SHA256 = strings.Repeat("0", 64)
	r, err = Qualify(p, evidence(p, badFail, w.workload(t, "cpu", "cpu", nil, nil, nil)), w.fs, w.trusted())
	if err != nil || r.Verdict != VerdictIncomplete {
		t.Fatalf("unverifiable FAIL: %v %+v", err, r)
	}
}

func TestQualifyOutcomeDetails(t *testing.T) {
	w := newWorld()
	p := boundPlan(t, "unit", "gpu", "kubernetes")
	r, err := Qualify(p, evidence(p, w.simple("unit", SuitePass), SuiteRecord{Suite: "gpu", Status: SuiteUnavailable, Reason: "no CUDA device"}, w.simple("numa", SuitePass)), w.fs, w.trusted())
	if err != nil {
		t.Fatal(err)
	}
	want := []SuiteOutcome{
		{Suite: "unit", Required: true, Status: SuitePass, Accepted: true, Reason: "unit PASS", Artifacts: []string{"unit/pass/go-test.json"}},
		{Suite: "gpu", Required: true, Status: SuiteUnavailable, Blocking: true, Reason: "no CUDA device"},
		{Suite: "kubernetes", Required: true, Status: SuiteMissing, Blocking: true, Reason: "no evidence record for required suite"},
		{Suite: "numa", Status: SuitePass, Accepted: true, Reason: "numa PASS", Artifacts: []string{"numa/pass/numa.json"}},
	}
	if got, exp := mustMarshal(t, r.Suites), mustMarshal(t, want); string(got) != string(exp) {
		t.Fatalf("suites\n got %s\nwant %s", got, exp)
	}
}

func TestQualifyInvalidInputs(t *testing.T) {
	w := newWorld()
	good := boundPlan(t, "unit")
	pass := w.simple("unit", SuitePass)
	plan := func(mut func(*selection.Plan), redo bool) selection.Plan {
		p := boundPlan(t, "unit")
		mut(&p)
		if redo {
			p = redigest(t, p)
		}
		return p
	}
	ev := func(mut func(*Evidence)) Evidence {
		e := evidence(good, pass)
		mut(&e)
		return e
	}
	art := func(mut func(*Artifact)) Evidence {
		return ev(func(e *Evidence) {
			a := pass.Artifacts[0]
			mut(&a)
			e.Suites = []SuiteRecord{{Suite: "unit", Status: SuitePass, Artifacts: []Artifact{a}}}
		})
	}
	tests := []struct {
		name string
		plan selection.Plan
		ev   Evidence
		want string
	}{
		{"unbound legacy plan", selection.Plan{Required: []string{"unit"}, Reasons: map[string][]string{"unit": {"a"}}}, evidence(good, pass), "schema_version must be 1"},
		{"plan short sha", plan(func(p *selection.Plan) { p.BaseSHA = "1111111" }, true), evidence(good, pass), "base_sha must be a full 40-hex"},
		{"plan uppercase sha", plan(func(p *selection.Plan) { p.CandidateSHA = strings.ToUpper(strings.Repeat("a", 40)) }, true), evidence(good, pass), "candidate_sha must be"},
		{"plan edited after digest", plan(func(p *selection.Plan) { p.Required = append(p.Required, "cpu"); p.Reasons["cpu"] = []string{"x"} }, false), evidence(good, pass), "does not match the plan's canonical digest"},
		{"plan digest missing", plan(func(p *selection.Plan) { p.PlanSHA256 = "" }, false), evidence(good, pass), "plan_sha256"},
		{"empty plan", plan(func(p *selection.Plan) { p.Required, p.Reasons = nil, map[string][]string{} }, true), evidence(good, pass), "no required suites"},
		{"unknown required suite", plan(func(p *selection.Plan) { p.Required = []string{"fpga"}; p.Reasons = map[string][]string{"fpga": {"a"}} }, true), evidence(good, pass), `unknown required suite "fpga"`},
		{"duplicate required suite", plan(func(p *selection.Plan) { p.Required = []string{"unit", "unit"} }, true), evidence(good, pass), "listed twice"},
		{"required without reasons", plan(func(p *selection.Plan) { p.Reasons = map[string][]string{} }, true), evidence(good, pass), "has no reasons"},
		{"reasons for unrequired suite", plan(func(p *selection.Plan) { p.Reasons["gpu"] = []string{"b"} }, true), evidence(good, pass), `suite "gpu" which is not required`},
		{"stale base", good, ev(func(e *Evidence) { e.BaseSHA = otherSHA }), "stale evidence: does not belong to this plan: base_sha"},
		{"stale candidate", good, ev(func(e *Evidence) { e.CandidateSHA = otherSHA }), "stale evidence: does not belong to this plan: candidate_sha"},
		{"stale plan digest", good, ev(func(e *Evidence) { e.PlanSHA256 = strings.Repeat("b", 64) }), "plan_sha256 plan="},
		{"evidence schema", good, ev(func(e *Evidence) { e.Schema = 0 }), "schema_version must be 1"},
		{"evidence sha format", good, ev(func(e *Evidence) { e.CandidateSHA = "HEAD" }), "candidate_sha must be"},
		{"evidence digest format", good, ev(func(e *Evidence) { e.PlanSHA256 = "abc" }), "plan_sha256 must be a 64-hex"},
		{"unknown suite record", good, ev(func(e *Evidence) {
			e.Suites = append(e.Suites, SuiteRecord{Suite: "fpga", Status: SuiteNotRun, Reason: "x"})
		}), `unknown suite "fpga"`},
		{"duplicate record", good, ev(func(e *Evidence) { e.Suites = append(e.Suites, pass) }), `duplicate record for "unit"`},
		{"lowercase status", good, ev(func(e *Evidence) { e.Suites[0].Status = "pass" }), `unknown status "pass"`},
		{"MISSING is not input", good, ev(func(e *Evidence) { e.Suites[0].Status = SuiteMissing; e.Suites[0].Reason = "x" }), "unknown status"},
		{"NOT_RUN without reason", good, ev(func(e *Evidence) { e.Suites[0] = SuiteRecord{Suite: "unit", Status: SuiteNotRun} }), "reason: required when status is NOT_RUN"},
		{"FAIL without reason", good, ev(func(e *Evidence) { e.Suites[0].Status, e.Suites[0].Reason = SuiteFail, " " }), "reason: required when status is FAIL"},
		{"PASS without artifacts", good, ev(func(e *Evidence) { e.Suites[0].Artifacts = nil }), "a PASS record needs at least one artifact"},
		{"absolute artifact path", good, art(func(a *Artifact) { a.Path = "/etc/passwd" }), "must be a relative"},
		{"escaping artifact path", good, art(func(a *Artifact) { a.Path = "../secrets.json" }), "must be a relative"},
		{"unclean artifact path", good, art(func(a *Artifact) { a.Path = "unit/./test.log" }), "must be a relative"},
		{"dot artifact path", good, art(func(a *Artifact) { a.Path = "." }), "must be a relative"},
		{"bad artifact digest", good, art(func(a *Artifact) { a.SHA256 = strings.ToUpper(a.SHA256) }), "sha256: must be a 64-hex"},
		{"unknown artifact kind", good, art(func(a *Artifact) { a.Kind = "screenshot" }), `unknown kind "screenshot"`},
		{"duplicate artifact path", good, ev(func(e *Evidence) { e.Suites[0].Artifacts = append(e.Suites[0].Artifacts, e.Suites[0].Artifacts[0]) }), "listed twice"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := Qualify(tt.plan, tt.ev, w.fs, w.trusted())
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want %q", err, tt.want)
			}
			if r.Verdict != VerdictInvalid || ExitCode(r.Verdict) != 2 {
				t.Fatalf("verdict = %q", r.Verdict)
			}
		})
	}
}

// A plan produced by the real planner, digested the way qualplan does it,
// must be consumable as-is.
func TestQualifySelectionPlan(t *testing.T) {
	p, err := selection.Select([]string{"benchmarks/gpu/runner.py"})
	if err != nil {
		t.Fatal(err)
	}
	p.SchemaVersion, p.BaseSHA, p.CandidateSHA = 1, baseSHA, headSHA
	p = redigest(t, p)
	w := newWorld()
	var recs []SuiteRecord
	for _, s := range p.Required {
		if dev, ok := workloadSuites[s]; ok {
			if dev == "gpu" {
				dev = "cuda:0"
			}
			recs = append(recs, w.workload(t, s, dev, nil, nil, nil))
		} else {
			recs = append(recs, w.simple(s, SuitePass))
		}
	}
	if r, err := Qualify(p, evidence(p, recs...), w.fs, w.trusted()); err != nil || r.Verdict != VerdictQualified {
		t.Fatalf("all PASS: %v %+v", err, r)
	}
	recs[len(recs)-1] = SuiteRecord{Suite: recs[len(recs)-1].Suite, Status: SuiteNotRun, Reason: "skipped"}
	if r, _ := Qualify(p, evidence(p, recs...), w.fs, w.trusted()); r.Verdict != VerdictIncomplete {
		t.Fatalf("one NOT_RUN: %+v", r)
	}
}

func TestExitCode(t *testing.T) {
	for v, want := range map[string]int{VerdictQualified: 0, VerdictNotQualified: 1, VerdictIncomplete: 2, VerdictInvalid: 2, "": 2, "bogus": 2} {
		if got := ExitCode(v); got != want {
			t.Errorf("ExitCode(%q) = %d, want %d", v, got, want)
		}
	}
}

func TestLoadPlanAndEvidence(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	// The phase 1 example predates commit binding and must now be rejected.
	if _, err := LoadPlan(filepath.Join("..", "..", "evidence", "phase1", "example-plan.json")); err == nil || !strings.Contains(err.Error(), "schema_version must be 1") {
		t.Fatalf("unbound phase1 plan: %v", err)
	}
	good := string(mustMarshal(t, boundPlan(t, "unit")))
	planTests := []struct{ name, body, want string }{
		{"valid", good, ""},
		{"duplicate top-level key", strings.Replace(good, `{`, `{"required":["cpu"],`, 1), `duplicate JSON key "required" in $`},
		{"duplicate nested key", strings.Replace(good, `"unit":[`, `"unit":["x"],"unit":[`, 1), `duplicate JSON key "unit" in $.reasons`},
		{"unknown field", strings.Replace(good, `{`, `{"passed":true,`, 1), `unknown field "passed"`},
		{"truncated", good[:20], "malformed JSON"},
		{"empty file", ``, "empty input"},
		{"array", `["unit"]`, "malformed JSON"},
	}
	for _, tt := range planTests {
		t.Run("plan "+tt.name, func(t *testing.T) {
			_, err := LoadPlan(write("plan.json", tt.body))
			checkErr(t, err, tt.want)
		})
	}
	w := newWorld()
	goodEv := string(mustMarshal(t, evidence(boundPlan(t, "unit"), w.simple("unit", SuitePass))))
	evTests := []struct{ name, body, want string }{
		{"valid", goodEv, ""},
		{"duplicate suite key", strings.Replace(goodEv, `"suite":"unit"`, `"suite":"unit","suite":"cpu"`, 1), `duplicate JSON key "suite" in $.suites[0]`},
		{"duplicate status key", strings.Replace(goodEv, `"status":"PASS"`, `"status":"FAIL","status":"PASS"`, 1), `duplicate JSON key "status"`},
		{"unknown record field", strings.Replace(goodEv, `"suite":"unit"`, `"suite":"unit","passed":true`, 1), `unknown field "passed"`},
		{"unknown top field", strings.Replace(goodEv, `{`, `{"verdict":"PASS",`, 1), `unknown field "verdict"`},
		{"status wrong type", strings.Replace(goodEv, `"status":"PASS"`, `"status":true`, 1), "malformed JSON"},
		{"truncated", goodEv[:30], "malformed JSON"},
		{"trailing", goodEv + " x", "unexpected data"},
	}
	for _, tt := range evTests {
		t.Run("evidence "+tt.name, func(t *testing.T) {
			_, err := LoadEvidence(write("evidence.json", tt.body))
			checkErr(t, err, tt.want)
		})
	}
	if _, err := LoadPlan(filepath.Join(dir, "nope.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("nonexistent plan: %v", err)
	}
	if _, err := LoadEvidence(filepath.Join(dir, "nope.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("nonexistent evidence: %v", err)
	}
}

func checkErr(t *testing.T, err error, want string) {
	t.Helper()
	switch {
	case want == "" && err != nil:
		t.Fatalf("unexpected error: %v", err)
	case want != "" && (err == nil || !strings.Contains(err.Error(), want)):
		t.Fatalf("error = %v, want %q", err, want)
	}
}

// A workload PASS needs a baseline the release owner approved for that suite.
func TestQualifyTrustedBaselines(t *testing.T) {
	tests := []struct {
		name    string
		trusted func(w *world) TrustedBaselines
		problem string // empty: accepted
	}{
		{"approved baseline", func(w *world) TrustedBaselines { return w.trusted() }, ""},
		{"no configuration", func(*world) TrustedBaselines { return TrustedBaselines{} }, "is not an approved cpu baseline"},
		{"other baseline approved", func(*world) TrustedBaselines {
			return TrustedBaselines{Schema: 1, Baselines: map[string][]string{"cpu": {strings.Repeat("a", 64)}}}
		}, "is not an approved cpu baseline"},
		{"approved for another suite only", func(w *world) TrustedBaselines {
			return TrustedBaselines{Schema: 1, Baselines: map[string][]string{"gpu": w.trusted().Baselines["cpu"]}}
		}, "is not an approved cpu baseline"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := newWorld()
			p := boundPlan(t, "cpu")
			r, err := Qualify(p, evidence(p, w.workload(t, "cpu", "cpu", nil, nil, nil)), w.fs, tt.trusted(w))
			if err != nil {
				t.Fatal(err)
			}
			o := r.Suites[0]
			if tt.problem == "" {
				if !o.Accepted || r.Verdict != VerdictQualified {
					t.Fatalf("not accepted: %+v", o)
				}
				return
			}
			if o.Accepted || r.Verdict != VerdictIncomplete || !strings.Contains(strings.Join(o.Problems, "\n"), tt.problem) {
				t.Fatalf("verdict %s, problems %q; want %q", r.Verdict, o.Problems, tt.problem)
			}
		})
	}
}

func TestLoadTrustedBaselines(t *testing.T) {
	sum := strings.Repeat("b", 64)
	tests := []struct {
		name, body, err string // err empty: valid
	}{
		{"valid", `{"schema_version":1,"baselines":{"cpu":["` + sum + `"],"gpu":["` + sum + `"]}}`, ""},
		{"empty baselines", `{"schema_version":1,"baselines":{}}`, ""},
		{"wrong schema", `{"schema_version":2,"baselines":{}}`, "schema_version must be 1"},
		{"non-workload suite", `{"schema_version":1,"baselines":{"unit":["` + sum + `"]}}`, "baselines.unit: not a workload suite"},
		{"empty list", `{"schema_version":1,"baselines":{"cpu":[]}}`, "baselines.cpu: empty list"},
		{"bad digest", `{"schema_version":1,"baselines":{"cpu":["abc"]}}`, `"abc" is not a 64-hex SHA-256`},
		{"unknown field", `{"schema_version":1,"baselines":{},"extra":1}`, "unknown field"},
		{"duplicate key", `{"schema_version":1,"baselines":{"cpu":["` + sum + `"],"cpu":["` + sum + `"]}}`, "duplicate JSON key"},
		{"trailing data", `{"schema_version":1,"baselines":{}} {}`, "trailing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "trusted.json")
			if err := os.WriteFile(path, []byte(tt.body), 0o600); err != nil {
				t.Fatal(err)
			}
			_, err := LoadTrustedBaselines(path)
			if tt.err == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("err %v, want %q", err, tt.err)
			}
		})
	}
	if _, err := LoadTrustedBaselines(filepath.Join(t.TempDir(), "missing.json")); err == nil {
		t.Fatal("missing file accepted")
	}
}
