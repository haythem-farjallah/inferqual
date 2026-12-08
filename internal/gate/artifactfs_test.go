//go:build unix

package gate

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

func TestSafeDirFS(t *testing.T) {
	outside := t.TempDir()
	secret := filepath.Join(outside, "secret.json")
	write := func(p, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	link := func(target, p string) {
		t.Helper()
		if err := os.Symlink(target, p); err != nil {
			t.Skipf("symlinks unavailable: %v", err)
		}
	}
	write(secret, "secret")
	root := t.TempDir()
	write(filepath.Join(root, "a", "ok.json"), "ok")
	link(secret, filepath.Join(root, "file-link.json"))                       // file symlink to outside
	link(filepath.Join(root, "a", "ok.json"), filepath.Join(root, "in.json")) // file symlink inside root
	link(outside, filepath.Join(root, "dir-link"))                            // directory symlink to outside
	link(filepath.Join(root, "a"), filepath.Join(root, "dir-in"))             // directory symlink inside root
	link("missing", filepath.Join(root, "dangling.json"))
	if err := os.Mkdir(filepath.Join(root, "sub"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(filepath.Join(root, "fifo"), 0o600); err != nil {
		t.Logf("mkfifo unavailable: %v", err)
	}

	fsys, err := SafeDirFS(root)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := fs.ReadFile(fsys, "a/ok.json"); err != nil || string(b) != "ok" {
		t.Fatalf("regular file: %q %v", b, err)
	}
	for name, want := range map[string]error{
		"file-link.json":       errSymlink,
		"in.json":              errSymlink,
		"dir-link/secret.json": errSymlink,
		"dir-in/ok.json":       errSymlink,
		"dangling.json":        errSymlink,
		"../secret.json":       fs.ErrInvalid,
		"/etc/passwd":          fs.ErrInvalid,
		"a/../a/ok.json":       fs.ErrInvalid,
		".":                    fs.ErrInvalid,
		"missing.json":         fs.ErrNotExist,
		"a/ok.json/x":          nil, // any error
		"sub":                  nil,
		"fifo":                 nil,
	} {
		_, err := fs.ReadFile(fsys, name)
		if err == nil {
			t.Errorf("%s: opened, want an error", name)
			continue
		}
		if want != nil && !errors.Is(err, want) {
			t.Errorf("%s: error %v, want %v", name, err, want)
		}
	}

	// A symlinked root is resolved once and is allowed (it is chosen by the operator).
	linkedRoot := filepath.Join(t.TempDir(), "root-link")
	link(root, linkedRoot)
	if fsys, err := SafeDirFS(linkedRoot); err != nil {
		t.Fatal(err)
	} else if _, err := fs.ReadFile(fsys, "a/ok.json"); err != nil {
		t.Fatalf("via linked root: %v", err)
	}
	if _, err := SafeDirFS(filepath.Join(root, "a", "ok.json")); err == nil {
		t.Fatal("file as root must be rejected")
	}
	if _, err := SafeDirFS(filepath.Join(root, "nope")); err == nil {
		t.Fatal("missing root must be rejected")
	}

	// End to end: evidence pointing through a symlink is not accepted.
	p := boundPlan(t, "unit")
	write(filepath.Join(root, "unit.json"), goTestJSONPass)
	link(filepath.Join(root, "unit.json"), filepath.Join(root, "unit-link.json"))
	art := Artifact{Path: "unit-link.json", SHA256: SHA256Hex([]byte(goTestJSONPass)), Kind: ArtifactGoTestJSON}
	r, err := Qualify(p, evidence(p, SuiteRecord{Suite: "unit", Status: SuitePass, Artifacts: []Artifact{art}}), fsys, TrustedBaselines{})
	if err != nil || r.Verdict != VerdictIncomplete || !strings.Contains(strings.Join(r.Suites[0].Problems, ""), "symbolic links are not allowed") {
		t.Fatalf("symlinked artifact: %v %+v", err, r)
	}
}
