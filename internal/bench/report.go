package bench

import (
	"fmt"
	"strings"
	"time"
)

// Meta carries run parameters for the report header.
type Meta struct {
	Seed        uint64
	Threshold   float64
	Latency     time.Duration
	FPBudget    float64
	StartupNS   time.Duration
	HeapBytes   uint64
	GoVersion   string
	GeneratedAt string // caller-stamped (no time source inside)
}

// RenderReport renders the full benchmark as Markdown.
func RenderReport(reports []WorkloadReport, coalesce CoalesceResult, sweep []SweepRow, m Meta) string {
	var b strings.Builder
	w := func(format string, a ...any) { fmt.Fprintf(&b, format, a...) }

	w("# AgentCache — Benchmark Report\n\n")
	if m.GeneratedAt != "" {
		w("_Generated %s_\n\n", m.GeneratedAt)
	}
	w("Reproducible, network-free harness (`internal/bench`). The fake upstream is the\n")
	w("false-positive ground truth: a cache hit serving a different intent's answer is\n")
	w("a provable FP. Token reduction is measured against the no-cache baseline run.\n\n")
	w("| Parameter | Value |\n|---|---|\n")
	w("| seed | `%d` |\n", m.Seed)
	w("| semantic threshold | `%.2f` |\n", m.Threshold)
	w("| simulated upstream latency | `%s` |\n", m.Latency)
	w("| FP budget | `%.1f%%` |\n", m.FPBudget*100)
	w("| Go | `%s` |\n", m.GoVersion)
	w("| proxy startup (build) | `%s` |\n", m.StartupNS.Round(time.Microsecond))
	w("| heap after run | `%.1f MiB` |\n\n", float64(m.HeapBytes)/(1<<20))

	w("## Per-workload: no-cache vs AgentCache\n\n")
	w("| Workload | Runner | Hit rate | Token reduction | FP rate | Upstream calls | p50 | p99 | $ saved |\n")
	w("|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, rep := range reports {
		for i, r := range rep.Results {
			name := ""
			if i == 0 {
				name = rep.Workload
			}
			w("| %s | %s | %s | %s | %s | %d | %s | %s | %s |\n",
				name, r.Runner, pct(r.HitRate), redux(r), fp(r),
				r.UpstreamCalls, dur(r.P50), dur(r.P99), usd(r))
		}
	}
	w("\n")

	w("## Coalescing (Pattern 3)\n\n")
	w("%d byte-identical requests fired **concurrently** through a cold cache reached\n", coalesce.Concurrent)
	w("the upstream **%d** time(s) — in-flight dedup collapses a thundering herd to one\n", coalesce.UpstreamCalls)
	w("real call (ideal: 1).\n\n")

	if len(sweep) > 0 {
		w("## Threshold sweep (confusable intents) — the FP/hit-rate dial\n\n")
		w("Heavily-overlapping intent pairs with different answers. A low serve threshold\n")
		w("lets a query match the other cluster (false positives); raising it trades a\n")
		w("little hit-rate for a lower FP-rate. This is the knob the threshold learner\n")
		w("turns automatically.\n\n")
		w("| Threshold | Hit rate | FP rate | Under budget (%.1f%%)? |\n|---:|---:|---:|:---:|\n", m.FPBudget*100)
		for _, s := range sweep {
			ok := "✅"
			if s.FPRate > m.FPBudget {
				ok = "❌"
			}
			w("| %.2f | %s | %s | %s |\n", s.Threshold, pct(s.HitRate), pctp(s.FPRate), ok)
		}
		w("\n")
	}

	w("## Notes\n\n")
	w("- The synthetic workloads model agent repetitiveness (exact tool re-calls,\n")
	w("  paraphrased questions, mixed traces). Real datasets (ShareGPT, captured agent\n")
	w("  traces) and external baselines (GPTCache, LiteLLM, Helicone) plug in behind the\n")
	w("  `Workload` and `Runner` seams — those require their own services/network and\n")
	w("  are out of scope for this self-contained run.\n")
	w("- FP is measured exactly against the deterministic upstream (no LLM judge); for\n")
	w("  real-API datasets the harness exposes a judge hook in its place.\n")
	w("- The dependency-free bag-of-tokens embedder treats surface variants (reorder,\n")
	w("  case, spacing) as paraphrases; the production ONNX MiniLM embedder generalizes\n")
	w("  to genuinely reworded paraphrases, raising semantic hit-rate further.\n")
	return b.String()
}

func pct(f float64) string  { return fmt.Sprintf("%.1f%%", f*100) }
func pctp(f float64) string { return fmt.Sprintf("%.2f%%", f*100) }
func dur(d time.Duration) string {
	return d.Round(time.Microsecond).String()
}
func usd(r Result) string {
	if r.Runner == "no-cache" {
		return "—"
	}
	return fmt.Sprintf("$%.4f", r.USDSaved)
}
func redux(r Result) string {
	if r.Runner == "no-cache" {
		return "—"
	}
	return pct(r.TokenReduction)
}
func fp(r Result) string {
	if r.Runner == "no-cache" || r.Hits == 0 {
		return "—"
	}
	return pctp(r.FPRate)
}
