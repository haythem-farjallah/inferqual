// qualplan emits a qualification plan, not a qualification result.
package main

import (
	"encoding/json"
	"fmt"
	"github.com/haythem-farjallah/inferqual/internal/selection"
	"io"
	"os"
	"strings"
)

func main() {
	// NUL-delimited git diff paths preserve spaces. Rename detection should be disabled.
	b, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if len(b) == 0 || b[len(b)-1] != 0 {
		fmt.Fprintln(os.Stderr, "expected nonempty NUL-delimited paths (git diff --name-only --no-renames -z)")
		os.Exit(2)
	}
	p, err := selection.Select(strings.Split(string(b[:len(b)-1]), "\x00"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(p); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}
