// Command bench is AgentCache's standalone benchmark harness (PLAN.md §19 M1).
// It replays synthetic agent workloads through the real proxy against a
// deterministic fake upstream and prints a reproducible baseline table.
//
//	go run ./cmd/bench                      # default run, Markdown to stdout
//	go run ./cmd/bench -out bench/REPORT.md # also write the report
//	go run ./cmd/bench -scale 4 -threshold 0.9
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"agentcache/internal/bench"
)

func main() {
	seed := flag.Uint64("seed", 42, "RNG seed (reproducibility)")
	scale := flag.Int("scale", 1, "workload size multiplier")
	threshold := flag.Float64("threshold", 0.95, "semantic serve threshold")
	rewordedThreshold := flag.Float64("reworded-threshold", 0.55, "serve threshold for the reworded credibility workload (tuned for a real embedder)")
	fpBudget := flag.Float64("fp-budget", 0.01, "false-positive budget for PASS/FAIL")
	latencyMS := flag.Int("latency-ms", 15, "simulated per-call upstream latency")
	out := flag.String("out", "", "optional path to write the Markdown report")
	requireSemantic := flag.Bool("require-semantic", false, "fail unless built with a real semantic embedder (-tags onnx)")
	externalURL := flag.String("external-url", "", "OpenAI-compatible external cache proxy URL to benchmark as a baseline (default: not run)")
	externalName := flag.String("external-name", "litellm", "label for the external baseline row")
	flag.Parse()

	latency := time.Duration(*latencyMS) * time.Millisecond
	s := *scale
	if s < 1 {
		s = 1
	}

	startup := measureStartup(latency)

	workloads := []bench.Workload{
		bench.GenToolExact(*seed, 25*s, 8),
		bench.GenSemantic(*seed^1, 25*s, 8),
		bench.GenMixed(*seed ^ 2),
	}
	// The surface workloads optionally compare against an external baseline (opt-in;
	// default network-free). Only the semantic-lane workloads benefit from an
	// external semantic cache, but running it across all keeps the table uniform.
	var ext bench.Runner
	if *externalURL != "" {
		ext = bench.NewExternal(*externalName, *externalURL)
	}
	reports := make([]bench.WorkloadReport, 0, len(workloads)+1)
	for _, w := range workloads {
		reports = append(reports, bench.RunWorkloadWithExternal(w, *threshold, latency, ext))
	}

	// Reworded credibility workload (M21): genuine disjoint-vocabulary paraphrases.
	// On the bag baseline it is a DIAGNOSTIC — it MUST fail to recall (proving the
	// bench measures meaning, not token overlap); under -tags onnx it is MEASURED.
	rewordedRep, recall, semantic := bench.RunReworded(*seed^4, *rewordedThreshold, latency)
	reports = append(reports, rewordedRep)

	if *requireSemantic && !semantic {
		fmt.Fprintln(os.Stderr, "FAIL: -require-semantic set but this binary uses the lexical bag baseline; rebuild with -tags onnx")
		os.Exit(1)
	}
	if !semantic {
		// DIAGNOSTIC guard: the bag embedder must NOT recall genuine rewordings. If it
		// does, the workload is not actually hard (a paraphrase shares too much
		// vocabulary) and the credibility claim is void.
		const maxBagRecall = 0.10
		fmt.Fprintf(os.Stderr, "reworded DIAGNOSTIC (bag): paraphrase recall=%.1f%% (%d/%d), hard-negative FP=%d\n",
			recall.Recall*100, recall.ParaphraseHits, recall.Paraphrases, recall.HardNegFP)
		if recall.Recall >= maxBagRecall {
			fmt.Fprintf(os.Stderr, "FAIL: bag recall %.1f%% >= %.0f%% — the reworded paraphrases are not disjoint enough\n",
				recall.Recall*100, maxBagRecall*100)
			os.Exit(1)
		}
	} else {
		fmt.Fprintf(os.Stderr, "reworded MEASURED (semantic): paraphrase recall=%.1f%% (%d/%d), hard-negative FP=%d\n",
			recall.Recall*100, recall.ParaphraseHits, recall.Paraphrases, recall.HardNegFP)
	}

	coalesce := bench.RunCoalesce(64, latency)

	sweepWL := bench.GenConfusable(*seed^3, 12*s, 6)
	sweep := bench.RunSweep(sweepWL, []float64{0.80, 0.85, 0.90, 0.95, 0.99}, latency)

	var ms runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&ms)

	md := bench.RenderReport(reports, coalesce, sweep, bench.Meta{
		Seed: *seed, Threshold: *threshold, Latency: latency, FPBudget: *fpBudget,
		StartupNS: startup, HeapBytes: ms.HeapAlloc, GoVersion: runtime.Version(),
		GeneratedAt:      fmt.Sprintf("seed=%d scale=%d", *seed, s),
		ExternalRan:      ext != nil,
		EmbedderSemantic: semantic,
	})

	fmt.Print(md)
	if *out != "" {
		if dir := filepath.Dir(*out); dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				fmt.Fprintln(os.Stderr, "mkdir report dir:", err)
				os.Exit(1)
			}
		}
		if err := os.WriteFile(*out, []byte(md), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, "write report:", err)
			os.Exit(1)
		}
		fmt.Fprintln(os.Stderr, "wrote", *out)
	}
}

// measureStartup times building one cold proxy (proxy.New + lanes + registry).
func measureStartup(latency time.Duration) time.Duration {
	w := bench.GenToolExact(1, 1, 1)
	up := bench.NewUpstream(w, latency)
	defer up.Close()
	start := time.Now()
	r := bench.NewAgentCache(up, 0.95)
	d := time.Since(start)
	r.Close()
	return d
}
