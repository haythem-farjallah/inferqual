package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"github.com/haythem-farjallah/inferqual/internal/gate"
	"os"
)

func run() int {
	base := flag.String("baseline", "", "baseline JSON report")
	candidate := flag.String("candidate", "", "candidate JSON report")
	latency := flag.Float64("max-p95-regression", 25, "allowed p95 increase (%)")
	throughput := flag.Float64("max-throughput-regression", 20, "allowed throughput decrease (%)")
	flag.Parse()
	fail := func(err error) int { fmt.Fprintln(os.Stderr, err); return 2 }
	if *base == "" || *candidate == "" {
		return fail(fmt.Errorf("both --baseline and --candidate are required"))
	}
	b, e := gate.Load(*base)
	if e != nil {
		return fail(e)
	}
	c, e := gate.Load(*candidate)
	if e != nil {
		return fail(e)
	}
	r, e := gate.Compare(b, c, *latency, *throughput)
	if e != nil {
		return fail(e)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if e = enc.Encode(r); e != nil {
		return fail(e)
	}
	if !r.Passed {
		return 1
	}
	return 0
}
func main() { os.Exit(run()) }
