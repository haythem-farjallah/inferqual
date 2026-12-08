package selection

import (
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
