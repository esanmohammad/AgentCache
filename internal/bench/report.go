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
	// ExternalRan is true when an external baseline (LiteLLM/GPTCache/…) was run
	// (a third row appears). EmbedderSemantic is true when the proxy ran a real
	// semantic embedder (-tags onnx) rather than the lexical bag baseline — it
	// labels the reworded workload's rows DIAGNOSTIC vs MEASURED (R4).
	ExternalRan      bool
	EmbedderSemantic bool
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
	w("  traces) plug in behind the `Workload` seam.\n")
	w("- FP is measured exactly against the deterministic upstream (no LLM judge); for\n")
	w("  real-API datasets the harness exposes a judge hook in its place.\n")
	embLabel := "lexical bag-of-words baseline (DIAGNOSTIC)"
	if m.EmbedderSemantic {
		embLabel = "real semantic embedder (MEASURED)"
	}
	w("- Embedder for this run: **%s**.\n", embLabel)
	if m.ExternalRan {
		w("- An external baseline row is included (its upstream is outside the bench, so\n")
		w("  only its hit-rate and exact FP-rate are scored — token/$ columns are blank).\n")
	} else {
		w("- External baseline: **not run** (pass `-external-url` to include one; the\n")
		w("  default run is network-free).\n")
	}

	// Always-on honesty section (M21): state plainly what the headline does NOT prove,
	// so a repeat-heavy hit-rate is never read as a paraphrase-recall capability claim.
	w("\n## What this benchmark does NOT prove\n\n")
	w("- **The headline hit-rate is a repeat-ratio ceiling, not a field estimate.** A\n")
	w("  workload of N requests with R repeats each can hit at most `1 − 1/R`; e.g. 8\n")
	w("  requests per key caps hit-rate at 87.5%%. That is an arithmetic property of the\n")
	w("  workload's repetitiveness, not a measurement of how often a real deployment hits.\n")
	w("- **The bag baseline does NOT do semantic recall.** The surface workload's\n")
	w("  \"paraphrases\" are token-shuffles that embed at cosine ~1.0 on the bag embedder —\n")
	w("  exact duplicates in disguise. Genuine rewording (disjoint vocabulary) is the\n")
	w("  separate `reworded` workload, which the bag build is REQUIRED to miss (a\n")
	w("  DIAGNOSTIC). Real paraphrase recall is MEASURED only under `-tags onnx` / a\n")
	w("  configured remote embedder.\n")
	w("- **FP is exact only against the fake upstream.** The provable-FP guarantee holds\n")
	w("  because the deterministic upstream is the ground truth. For real APIs, FP is an\n")
	w("  LLM/human judgment (see the live bench's cross-family judge + `-gold` path) with\n")
	w("  a reported confidence interval — not an exact count.\n")
	w("- **Latency ratios are memory-hit vs network-round-trip**, dominated by the\n")
	w("  simulated upstream latency — they are a plumbing demonstration, not a SLA.\n")
	if !m.ExternalRan {
		w("- **No external baseline was run**, so AgentCache's numbers are not yet compared\n")
		w("  against LiteLLM/GPTCache here.\n")
	}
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
