// qualplan emits a qualification plan, not a qualification result.
//
//	git diff --name-only --no-renames -z BASE HEAD | qualplan -base BASE_SHA -head HEAD_SHA
//
// The plan is bound to both commits and carries its own SHA-256 digest
// (see selection.Plan.Digest) so evidence can be tied to it.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/haythem-farjallah/inferqual/internal/selection"
)

func main() { os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr)) }

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("qualplan", flag.ContinueOnError)
	fs.SetOutput(stderr)
	base := fs.String("base", "", "full 40-hex base commit SHA (required)")
	head := fs.String("head", "", "full 40-hex candidate commit SHA (required)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintln(stderr, err); return 2 }
	switch {
	case fs.NArg() > 0:
		return fail(fmt.Errorf("unexpected arguments: %q", fs.Args()))
	case !selection.IsCommitSHA(*base):
		return fail(fmt.Errorf("-base must be a full 40-character lowercase hex commit SHA, got %q", *base))
	case !selection.IsCommitSHA(*head):
		return fail(fmt.Errorf("-head must be a full 40-character lowercase hex commit SHA, got %q", *head))
	}
	// NUL-delimited git diff paths preserve spaces. Rename detection should be disabled.
	b, err := io.ReadAll(stdin)
	if err != nil {
		return fail(err)
	}
	if len(b) == 0 || b[len(b)-1] != 0 {
		return fail(errors.New("expected nonempty NUL-delimited paths (git diff --name-only --no-renames -z)"))
	}
	p, err := selection.Select(strings.Split(string(b[:len(b)-1]), "\x00"))
	if err != nil {
		return fail(err)
	}
	p.SchemaVersion, p.BaseSHA, p.CandidateSHA = 1, *base, *head
	if p.PlanSHA256, err = p.Digest(); err != nil {
		return fail(err)
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err := enc.Encode(p); err != nil {
		return fail(err)
	}
	return 0
}
