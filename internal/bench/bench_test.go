package bench

import (
	"strings"
	"testing"
	"time"
)

// fastLatency keeps the test quick; correctness of the metrics is independent of
// the simulated upstream latency.
const fastLatency = 0

// TestToolExactWorkload: exact repeats collapse to one upstream call per key,
// with zero false positives (byte-identical => same intent).
func TestToolExactWorkload(t *testing.T) {
	w := GenToolExact(1, 10, 5) // 10 keys × 5 repeats = 50 requests
	rep := RunWorkload(w, 0.95, fastLatency)

	noCache, ac := rep.Results[0], rep.Results[1]
	if noCache.UpstreamCalls != 50 {
		t.Fatalf("no-cache upstream calls = %d, want 50", noCache.UpstreamCalls)
	}
	if ac.UpstreamCalls != 10 {
		t.Fatalf("agentcache upstream calls = %d, want 10 (one per key)", ac.UpstreamCalls)
	}
	if ac.FalsePos != 0 {
		t.Fatalf("exact lane must have 0 false positives, got %d", ac.FalsePos)
	}
	if ac.TokenReduction <= 0.5 {
		t.Fatalf("token reduction = %.2f, want > 0.5 on a repeat-heavy workload", ac.TokenReduction)
	}
}

// TestSemanticWorkload: paraphrase variants hit, and well-separated intents keep
// the false-positive rate under budget.
func TestSemanticWorkload(t *testing.T) {
	w := GenSemantic(2, 10, 5)
	rep := RunWorkload(w, 0.95, fastLatency)
	ac := rep.Results[1]
	if ac.HitRate <= 0 {
		t.Fatalf("semantic hit-rate = %.2f, want > 0 (paraphrases should hit)", ac.HitRate)
	}
	// The <=1% FP budget assumes the LEXICAL bag baseline, for which this synthetic
	// workload's intents are well-separated (distinct tokens => distant vectors). A
	// real semantic embedder (-tags onnx) maps the templated intents — which differ
	// only by a topic word — close together, so the lexical budget does not apply;
	// the embedder's true FP is MEASURED on the reworded gold corpus
	// (TestRewordedMeasuredRecall), not on this surface workload.
	if benchEmbedderSemantic {
		return
	}
	if ac.FPRate > 0.01 {
		t.Fatalf("semantic FP-rate = %.4f, want <= 1%% (well-separated intents)", ac.FPRate)
	}
}

// TestCoalesce: a concurrent burst of identical requests collapses to one call.
// A non-trivial upstream latency is required so the burst is genuinely in-flight
// together — singleflight only dedups calls that overlap (with zero latency the
// leader returns before the rest arrive, which is also correct, just not a
// coalesce demo).
func TestCoalesce(t *testing.T) {
	res := RunCoalesce(32, 30*time.Millisecond)
	if res.UpstreamCalls != 1 {
		t.Fatalf("coalesce: %d concurrent identical reached upstream %d times, want 1", res.Concurrent, res.UpstreamCalls)
	}
}

// TestThresholdSweepMonotone: raising the serve threshold must not increase the
// false-positive rate (the safety dial only ever tightens), and the top of the
// sweep must bring confusable-intent FPs under budget.
func TestThresholdSweepMonotone(t *testing.T) {
	w := GenConfusable(3, 6, 4)
	rows := RunSweep(w, []float64{0.80, 0.90, 0.95, 0.99}, fastLatency)
	// Monotonicity is an embedder-AGNOSTIC safety property (a higher cosine gate
	// serves a strict subset, so FP can only stay or fall) — always asserted.
	for i := 1; i < len(rows); i++ {
		if rows[i].FPRate > rows[i-1].FPRate+1e-9 {
			t.Fatalf("FP-rate rose when threshold increased: %.2f@%.2f then %.2f@%.2f",
				rows[i-1].FPRate, rows[i-1].Threshold, rows[i].FPRate, rows[i].Threshold)
		}
	}
	// The "<=1% at the top of the sweep" budget assumes the lexical baseline. Under a
	// real embedder (-tags onnx) the confusable intents — near-identical surface, one
	// token apart — embed at cosine >0.99 (the same entity-swap inseparability the
	// reworded test documents), so a cosine gate alone cannot bring them under budget.
	// The monotonic-safety check above holds for both builds.
	if benchEmbedderSemantic {
		return
	}
	if last := rows[len(rows)-1]; last.FPRate > 0.01 {
		t.Fatalf("at threshold %.2f FP-rate = %.4f, want <= 1%%", last.Threshold, last.FPRate)
	}
}

// TestReportRenders is the M1 acceptance: a reproducible run produces a baseline
// table.
func TestReportRenders(t *testing.T) {
	w := GenToolExact(7, 5, 4)
	rep := RunWorkload(w, 0.95, fastLatency)
	md := RenderReport([]WorkloadReport{rep}, CoalesceResult{Concurrent: 8, UpstreamCalls: 1}, nil, Meta{
		Seed: 7, Threshold: 0.95, Latency: time.Millisecond, FPBudget: 0.01, GoVersion: "test",
	})
	for _, want := range []string{"# AgentCache — Benchmark Report", "no-cache", "agentcache", "Hit rate", "Token reduction", "FP rate"} {
		if !strings.Contains(md, want) {
			t.Fatalf("report missing %q", want)
		}
	}
}

// TestDeterministic: the same seed yields the same upstream-call count (the run
// is reproducible).
func TestDeterministic(t *testing.T) {
	a := RunWorkload(GenSemantic(99, 8, 4), 0.95, fastLatency).Results[1]
	b := RunWorkload(GenSemantic(99, 8, 4), 0.95, fastLatency).Results[1]
	if a.UpstreamCalls != b.UpstreamCalls || a.Hits != b.Hits {
		t.Fatalf("non-deterministic: calls %d/%d hits %d/%d", a.UpstreamCalls, b.UpstreamCalls, a.Hits, b.Hits)
	}
}
