package gate

import (
	"strings"
	"testing"
)

// Non-workload suites: hashes alone never support a PASS.
func TestQualifySuiteEvidence(t *testing.T) {
	failEvent := goTestJSONPass + `{"Action":"fail","Package":"example/q","Test":"TestB"}` + "\n"
	tests := []struct {
		name    string
		suite   string
		arts    func(w *world) []Artifact
		problem string // empty: accepted
	}{
		{"unit go test json", "unit", func(w *world) []Artifact { return w.simple("unit", SuitePass).Artifacts }, ""},
		{"unit log only", "unit", func(w *world) []Artifact { return []Artifact{w.put("u.log", []byte("ok\n"), ArtifactLog)} }, "needs at least one go_test_json"},
		{"unit failing test", "unit", func(w *world) []Artifact { return []Artifact{w.put("u.json", []byte(failEvent), ArtifactGoTestJSON)} }, "fail example/q TestB"},
		{"unit build failure", "unit", func(w *world) []Artifact {
			return []Artifact{w.put("u.json", []byte(goTestJSONPass+`{"Action":"build-fail","ImportPath":"example/r"}`+"\n"), ArtifactGoTestJSON)}
		}, "build-fail"},
		{"unit package never finished", "unit", func(w *world) []Artifact {
			return []Artifact{w.put("u.json", []byte(goTestJSONPass+`{"Action":"start","Package":"example/hang"}`+"\n"), ArtifactGoTestJSON)}
		}, "package example/hang has no final pass or skip"},
		{"unit only skipped packages", "unit", func(w *world) []Artifact {
			return []Artifact{w.put("u.json", []byte(`{"Action":"start","Package":"p"}`+"\n"+`{"Action":"skip","Package":"p"}`+"\n"), ArtifactGoTestJSON)}
		}, "no passing tests"},
		{"unit plain text log", "unit", func(w *world) []Artifact {
			return []Artifact{w.put("u.json", []byte("ok  \texample/p\t0.01s\n"), ArtifactGoTestJSON)}
		}, "line 1: malformed JSON"},
		{"unit empty", "unit", func(w *world) []Artifact { return []Artifact{w.put("u.json", []byte("\n"), ArtifactGoTestJSON)} }, "no passing tests"},
		{"unit duplicate keys", "unit", func(w *world) []Artifact {
			return []Artifact{w.put("u.json", []byte(strings.Replace(goTestJSONPass, `{"Action":"pass","Package":"example/p","Elapsed"`, `{"Action":"fail","Action":"pass","Package":"example/p","Elapsed"`, 1)), ArtifactGoTestJSON)}
		}, "duplicate JSON key"},

		{"kubernetes complete job", "kubernetes", func(w *world) []Artifact { return w.simple("kubernetes", SuitePass).Artifacts }, ""},
		{"kubernetes submitted manifest only", "kubernetes", func(w *world) []Artifact {
			return []Artifact{w.put("job.json", []byte(`{"apiVersion":"batch/v1","kind":"Job","spec":{}}`), ArtifactK8sJob), w.put("c.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport)}
		}, "no Complete=True condition"},
		{"kubernetes failed condition", "kubernetes", func(w *world) []Artifact {
			return []Artifact{w.put("job.json", []byte(`{"apiVersion":"batch/v1","kind":"Job","status":{"succeeded":1,"conditions":[{"type":"Complete","status":"True"},{"type":"Failed","status":"True"}]}}`), ArtifactK8sJob), w.put("c.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport)}
		}, "Failed=True"},
		{"kubernetes failed pods", "kubernetes", func(w *world) []Artifact {
			return []Artifact{w.put("job.json", []byte(`{"apiVersion":"batch/v1","kind":"Job","status":{"succeeded":1,"failed":1,"conditions":[{"type":"Complete","status":"True"}]}}`), ArtifactK8sJob), w.put("c.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport)}
		}, "status.failed is 1"},
		{"kubernetes nothing succeeded", "kubernetes", func(w *world) []Artifact {
			return []Artifact{w.put("job.json", []byte(`{"apiVersion":"batch/v1","kind":"Job","status":{"conditions":[{"type":"Complete","status":"True"}]}}`), ArtifactK8sJob), w.put("c.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport)}
		}, "status.succeeded is 0"},
		{"kubernetes not a job", "kubernetes", func(w *world) []Artifact {
			return []Artifact{w.put("job.json", []byte(`{"apiVersion":"v1","kind":"Pod"}`), ArtifactK8sJob), w.put("c.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport)}
		}, "want apiVersion batch/v1 kind Job"},
		{"kubernetes report without provenance", "kubernetes", func(w *world) []Artifact {
			r := qualifyingReport("cpu")
			r.Provenance = map[string]any{"git_commit": nil}
			return []Artifact{w.put("job.json", []byte(k8sJobComplete), ArtifactK8sJob), w.put("c.json", w.mustJSON(r), ArtifactBenchmarkReport)}
		}, "provenance.git_commit must be"},
		{"kubernetes without report", "kubernetes", func(w *world) []Artifact {
			return []Artifact{w.put("job.json", []byte(k8sJobComplete), ArtifactK8sJob)}
		}, "needs exactly 1 benchmark_report"},

		{"numa two nodes", "numa", func(w *world) []Artifact { return w.simple("numa", SuitePass).Artifacts }, ""},
		{"numa single node", "numa", func(w *world) []Artifact {
			return []Artifact{w.put("n.json", w.numa([]int{0}, 20.0, 12.0), ArtifactBenchmarkReport)}
		}, "fewer than 2 must be NOT_RUN"},
		{"numa repeated node id", "numa", func(w *world) []Artifact {
			return []Artifact{w.put("n.json", w.numa([]int{0, 0}, 20.0, 12.0), ArtifactBenchmarkReport)}
		}, "1 distinct node"},
		{"numa missing bandwidth", "numa", func(w *world) []Artifact {
			return []Artifact{w.put("n.json", w.numa([]int{0, 1}, nil, 12.0), ArtifactBenchmarkReport)}
		}, "local_bandwidth_gbps must be a finite number > 0"},
		{"numa zero bandwidth", "numa", func(w *world) []Artifact {
			return []Artifact{w.put("n.json", w.numa([]int{0, 1}, 20.0, 0.0), ArtifactBenchmarkReport)}
		}, "remote_bandwidth_gbps"},
		{"numa without experiment", "numa", func(w *world) []Artifact {
			return []Artifact{w.put("n.json", w.mustJSON(qualifyingReport("cpu")), ArtifactBenchmarkReport)}
		}, "experiment.numa is required"},
		{"numa log only", "numa", func(w *world) []Artifact { return []Artifact{w.put("n.log", []byte("2 nodes"), ArtifactLog)} }, "needs exactly 1 benchmark_report"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := newWorld()
			p := boundPlan(t, tt.suite)
			r, err := Qualify(p, evidence(p, SuiteRecord{Suite: tt.suite, Status: SuitePass, Artifacts: tt.arts(w)}), w.fs, w.trusted())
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
