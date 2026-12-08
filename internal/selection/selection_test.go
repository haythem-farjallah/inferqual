package selection

import (
	"crypto/sha256"
	"encoding/hex"
	"reflect"
	"testing"
)

func TestSelection(t *testing.T) {
	for _, tc := range []struct {
		name        string
		paths, want []string
	}{
		{"docs", []string{"README.md", "docs/guide.md"}, []string{"unit"}},
		{"tpu", []string{"benchmarks/tpu/runner.py"}, []string{"unit", "cpu", "tpu", "kubernetes"}},
		{"gpu", []string{"benchmarks/gpu/runner.py"}, []string{"unit", "cpu", "gpu", "kubernetes"}},
		{"numa", []string{"benchmarks/numa/locality.py"}, []string{"unit", "cpu", "numa", "kubernetes"}},
		{"combined", []string{"benchmarks/tpu/runner.py", "benchmarks/numa/locality.py"}, []string{"unit", "cpu", "numa", "tpu", "kubernetes"}},
		{"shared", []string{"benchmarks/inference.py"}, suites},
		{"gate", []string{"internal/gate/gate.go"}, suites},
		{"unknown", []string{"runtime/firmware-manifest.json"}, suites},
		{"ci", []string{".github/workflows/qualification.yml"}, suites},
		{"selector", []string{"internal/selection/selection.go"}, suites},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := Select(tc.paths)
			if err != nil || !reflect.DeepEqual(got.Required, tc.want) {
				t.Fatalf("got %+v, %v; want %v", got, err, tc.want)
			}
		})
	}
}
func TestInvalid(t *testing.T) {
	for _, p := range [][]string{nil, {""}, {"../a"}, {"/a"}, {"docs/../x"}, {"a\nb"}, {"a\\b"}} {
		if _, err := Select(p); err == nil {
			t.Fatalf("expected invalid: %q", p)
		}
	}
}
func TestReasons(t *testing.T) {
	p, err := Select([]string{"README.md", "README.md", "docs/a.md"})
	if err != nil || !reflect.DeepEqual(p.Reasons["unit"], []string{"README.md", "docs/a.md"}) {
		t.Fatalf("got %+v %v", p, err)
	}
}

func TestSuites(t *testing.T) {
	got := Suites()
	if !reflect.DeepEqual(got, suites) {
		t.Fatalf("Suites() = %v", got)
	}
	got[0] = "mutated"
	if suites[0] == "mutated" {
		t.Fatal("Suites must return a copy")
	}
}

func TestSHAFormats(t *testing.T) {
	sha40 := "0123456789abcdef0123456789abcdef01234567"
	for s, want := range map[string]bool{
		sha40: true, sha40[:39]: false, sha40 + "0": false, "0123456789ABCDEF0123456789abcdef01234567": false,
		"g123456789abcdef0123456789abcdef01234567": false, "": false,
	} {
		if IsCommitSHA(s) != want {
			t.Errorf("IsCommitSHA(%q) != %v", s, want)
		}
	}
	if !IsSHA256(sha40+sha40[:24]) || IsSHA256(sha40) {
		t.Error("IsSHA256 length check")
	}
}

// The canonical bytes are part of the shared contract; pin them exactly.
func TestDigestCanonicalBytes(t *testing.T) {
	p := Plan{SchemaVersion: 1, BaseSHA: "1111111111111111111111111111111111111111", CandidateSHA: "2222222222222222222222222222222222222222",
		Required: []string{"unit", "cpu"}, Reasons: map[string][]string{"unit": {"a&b<c>.md"}, "cpu": {"x"}}, PlanSHA256: "ignored"}
	canonical := `{"schema_version":1,"base_sha":"1111111111111111111111111111111111111111","candidate_sha":"2222222222222222222222222222222222222222","required":["unit","cpu"],"reasons":{"cpu":["x"],"unit":["a&b<c>.md"]}}`
	sum := sha256.Sum256([]byte(canonical))
	got, err := p.Digest()
	if err != nil || got != hex.EncodeToString(sum[:]) {
		t.Fatalf("Digest() = %s, %v; want sha256 of %s", got, err, canonical)
	}
	p.Reasons["cpu"] = []string{"y"}
	if changed, _ := p.Digest(); changed == got {
		t.Fatal("digest must change when the plan changes")
	}
}
