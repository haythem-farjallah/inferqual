// inferqual compares a candidate benchmark report with a baseline, or (with
// the release subcommand) aggregates required-suite evidence.
//
// Exit codes: 0 pass/qualified, 1 regression/failed suite, 2 invalid,
// incomparable, missing or unexecuted input.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"

	"github.com/haythem-farjallah/inferqual/internal/gate"
)

func main() { os.Exit(run(os.Args[1:], os.Stdout, os.Stderr)) }

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) > 0 && args[0] == "release" {
		return runRelease(args[1:], stdout, stderr)
	}
	return runCompare(args, stdout, stderr)
}

func runCompare(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("inferqual", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: inferqual -baseline FILE -candidate FILE [flags]\n       inferqual release -plan FILE -evidence FILE [-artifact-root DIR] [-report FILE]")
		fs.PrintDefaults()
	}
	def := gate.DefaultPolicy()
	base := fs.String("baseline", "", "baseline JSON report")
	candidate := fs.String("candidate", "", "candidate JSON report")
	latency := fs.Float64("max-p95-regression", def.MaxP95RegressionPercent, "allowed p95 increase (%)")
	throughput := fs.Float64("max-throughput-regression", def.MaxThroughputRegressionPercent, "allowed throughput decrease (%)")
	p50 := fs.Float64("max-p50-regression", 0, "allowed p50 increase (%); p50 is only gated when this flag is set")
	allow := fs.String("allow-change", "", "comma-separated workload fields allowed to differ (only: runtime)")
	requireCorrectness := fs.Bool("require-correctness", false, "treat a candidate without an evaluated correctness result as invalid")
	reportPath := fs.String("report", "", "write a JSON diagnostic report to this file")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	pol := gate.Policy{
		MaxP95RegressionPercent:        *latency,
		MaxThroughputRegressionPercent: *throughput,
		RequireCorrectness:             *requireCorrectness,
	}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "max-p50-regression" {
			pol.MaxP50RegressionPercent = p50
		}
	})
	if *allow != "" {
		for _, f := range strings.Split(*allow, ",") {
			pol.AllowChanges = append(pol.AllowChanges, strings.TrimSpace(f))
		}
	}
	d := gate.Diagnostic{
		Command: "compare",
		Inputs:  map[string]string{"baseline": *base, "candidate": *candidate},
		Policy:  gate.PolicyDocOf(pol),
	}
	code := compare(&d, fs.Args(), *base, *candidate, pol, stdout, stderr)
	return finish(d, code, *reportPath, stderr)
}

func compare(d *gate.Diagnostic, extra []string, base, candidate string, pol gate.Policy, stdout, stderr io.Writer) int {
	fail := func(err error) int {
		fmt.Fprintln(stderr, err)
		d.Verdict = "INVALID"
		d.Errors = append(d.Errors, flatten(err)...)
		var ie *gate.IncompatibleError
		if errors.As(err, &ie) {
			d.Mismatches = ie.Mismatches
		}
		return 2
	}
	if len(extra) > 0 {
		return fail(fmt.Errorf("unexpected arguments: %q", extra))
	}
	if base == "" || candidate == "" {
		return fail(errors.New("both --baseline and --candidate are required"))
	}
	b, bSum, err := gate.LoadDigest(base)
	if err != nil {
		return fail(err)
	}
	c, cSum, err := gate.LoadDigest(candidate)
	if err != nil {
		return fail(err)
	}
	d.InputSHA256 = map[string]string{"baseline": bSum, "candidate": cSum}
	r, err := gate.CompareWithPolicy(b, c, pol)
	if err != nil {
		return fail(err)
	}
	if c.Status != gate.ReportFail {
		d.Workload = &c.Workload
	}
	d.Checks, d.AllowedChanges = r.Checks, r.AllowedChanges
	d.Failures = append(d.Failures, r.Failures...)
	for _, ch := range r.Checks {
		if !ch.Passed {
			d.Failures = append(d.Failures, fmt.Sprintf("%s regressed %.4g%% (limit %.4g%%)", ch.Metric, ch.RegressionPercent, ch.LimitPercent))
		}
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return fail(err)
	}
	if !r.Passed {
		d.Verdict = "FAIL"
		return 1
	}
	d.Verdict = "PASS"
	// Only a correctness-gated pass counts as workload qualification.
	d.Qualifying = pol.RequireCorrectness
	return 0
}

func runRelease(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("inferqual release", flag.ContinueOnError)
	fs.SetOutput(stderr)
	planPath := fs.String("plan", "", "qualification plan JSON (qualplan output)")
	evidencePath := fs.String("evidence", "", "suite evidence JSON")
	root := fs.String("artifact-root", "", "directory artifact paths are relative to (default: the evidence file's directory)")
	reportPath := fs.String("report", "", "write a JSON diagnostic report to this file")
	trustedPath := fs.String("trusted-baselines", "", "approved baseline configuration JSON; without it no workload suite (cpu, gpu, tpu) can qualify")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *root == "" {
		*root = filepath.Dir(*evidencePath)
	}
	d := gate.Diagnostic{Command: "release", Inputs: map[string]string{"plan": *planPath, "evidence": *evidencePath, "artifact_root": *root}}
	if *trustedPath != "" {
		d.Inputs["trusted_baselines"] = *trustedPath
	}
	invalid := func(err error) int {
		fmt.Fprintln(stderr, err)
		d.Verdict = gate.VerdictInvalid
		d.Errors = append(d.Errors, flatten(err)...)
		fmt.Fprintf(stdout, "release verdict: %s (exit 2)\n", gate.VerdictInvalid)
		return finish(d, 2, *reportPath, stderr)
	}
	switch {
	case fs.NArg() > 0:
		return invalid(fmt.Errorf("unexpected arguments: %q", fs.Args()))
	case *planPath == "" || *evidencePath == "":
		return invalid(errors.New("both -plan and -evidence are required"))
	}
	plan, err := gate.LoadPlan(*planPath)
	if err != nil {
		return invalid(err)
	}
	ev, err := gate.LoadEvidence(*evidencePath)
	if err != nil {
		return invalid(err)
	}
	d.BaseSHA, d.CandidateSHA, d.PlanSHA256 = plan.BaseSHA, plan.CandidateSHA, plan.PlanSHA256
	rootFS, err := gate.SafeDirFS(*root)
	if err != nil {
		return invalid(fmt.Errorf("artifact root: %w", err))
	}
	var trusted gate.TrustedBaselines
	if *trustedPath != "" {
		if trusted, err = gate.LoadTrustedBaselines(*trustedPath); err != nil {
			return invalid(err)
		}
	}
	res, err := gate.Qualify(plan, ev, rootFS, trusted)
	if err != nil {
		return invalid(err)
	}
	code := gate.ExitCode(res.Verdict)
	d.Verdict, d.Suites, d.Qualifying = res.Verdict, res.Suites, res.Verdict == gate.VerdictQualified
	fmt.Fprintf(stdout, "release verdict: %s (exit %d)\n", res.Verdict, code)
	tw := tabwriter.NewWriter(stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "SUITE\tREQUIRED\tSTATUS\tACCEPTED\tBLOCKING\tREASON")
	for _, s := range res.Suites {
		why := oneLine(s.Reason)
		if len(s.Problems) > 0 {
			why = oneLine(strings.Join(s.Problems, "; "))
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n", s.Suite, yesNo(s.Required), s.Status, yesNo(s.Accepted), yesNo(s.Blocking), why)
	}
	if err := tw.Flush(); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	return finish(d, code, *reportPath, stderr)
}

// finish writes the diagnostic report if requested. Failing to write it is
// itself an error (exit 2), so CI never loses evidence silently.
func finish(d gate.Diagnostic, code int, path string, stderr io.Writer) int {
	if path == "" {
		return code
	}
	d.ExitCode = code
	b, err := json.MarshalIndent(d, "", "  ")
	if err == nil {
		err = os.WriteFile(path, append(b, '\n'), 0o644)
	}
	if err != nil {
		fmt.Fprintf(stderr, "writing diagnostic report: %v\n", err)
		return 2
	}
	return code
}

// flatten turns joined and validation errors into one message per problem.
func flatten(err error) []string {
	var ve *gate.ValidationError
	if errors.As(err, &ve) && ve.Error() == err.Error() {
		out := make([]string, len(ve.Problems))
		for i, p := range ve.Problems {
			out[i] = ve.Subject + ": " + p
		}
		return out
	}
	if j, ok := err.(interface{ Unwrap() []error }); ok {
		var out []string
		for _, e := range j.Unwrap() {
			out = append(out, flatten(e)...)
		}
		return out
	}
	return []string{err.Error()}
}

func yesNo(b bool) string {
	if b {
		return "yes"
	}
	return "no"
}

func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }
