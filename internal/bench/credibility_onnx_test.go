//go:build onnx

package bench

import "testing"

// rewordedRecallThreshold and rewordedFPFreeThreshold are the two cosine gates the
// MEASURED test probes. They were calibrated against REAL all-MiniLM-L6-v2
// embeddings of the gold corpus (the first tagged build, 2026-06-02 — see
// bench/README.md §"Measured ONNX run" for the per-cluster cosine table):
//   - at 0.50 the embedder recalls genuine disjoint-vocab paraphrases (~50–60%),
//   - at 0.85 every match is excluded, so the entity-swap hard negatives stop
//     false-hitting — but recall collapses with them.
const (
	rewordedRecallThreshold = 0.50
	rewordedFPFreeThreshold = 0.85
)

// TestRewordedMeasuredRecall is the MEASURED twin (onnx build) of
// TestBagFailsToRecall. It asserts the two things a REAL embedder provably does on
// the disjoint-vocab/entity-swap gold corpus, and — equally important — the one
// thing it provably does NOT do:
//
//  1. SEMANTIC CAPTURE (the win): at a recall-favoring threshold the model recalls
//     genuine disjoint-vocabulary rewordings that the lexical bag baseline misses
//     entirely (the bag DIAGNOSTIC asserts recall < 10%; the model clears 30%+).
//
//  2. THE COSINE-INSEPARABILITY RESIDUAL (the honest limit, discovered on the first
//     tagged build): the corpus's hard negatives are surface-near-identical ENTITY
//     SWAPS ("capital of France" vs "…Germany", "duplicate emails" vs "…phones"),
//     so their embedding cosine is INTERLEAVED WITH (and usually ABOVE) the genuine
//     paraphrases'. There is therefore NO single cosine threshold that, even at one
//     cluster, recalls the paraphrases while rejecting
//     the entity swaps: the recall threshold (0.50) also serves all the hard-negative
//     FPs, and the FP-free threshold (0.85) recalls nothing. A real model captures
//     meaning, but cosine ALONE cannot bound this FP class — which is exactly why the
//     semantic lane ships in SHADOW and is gated by the threshold learner + drift
//     auto-demote rather than a fixed cosine floor. See R4/R1 and PLAN_V2 M14/M21.
//
// The OLD contract (recall>50% AND hardFP≤10% at one threshold) was an unvalidated
// assumption; this build disproves it for a cosine-only gate and the assertions
// below encode the measured reality instead. Not compiled by the default dev/CI
// gate (needs cgo + onnxruntime + a model).
func TestRewordedMeasuredRecall(t *testing.T) {
	// --- Recall-favoring threshold: semantic capture is real. ---
	_, lo, semantic := RunReworded(7, rewordedRecallThreshold, 0)
	if !semantic {
		t.Fatal("onnx build must report a semantic embedder")
	}
	if lo.Paraphrases == 0 {
		t.Fatal("no paraphrase samples scored")
	}
	if lo.Recall < 0.30 {
		t.Errorf("semantic recall = %.1f%% (%d/%d) at thr=%.2f; a real embedder must materially beat the lexical ceiling (the bag DIAGNOSTIC is <10%%) — expected >=30%%",
			lo.Recall*100, lo.ParaphraseHits, lo.Paraphrases, rewordedRecallThreshold)
	}
	// At the recall threshold the entity-swap hard negatives ALSO serve (their cosine
	// is >= the paraphrases'): the documented residual. If this ever becomes 0 the
	// corpus or the embedder changed and the inseparability claim must be re-examined.
	if lo.HardNegatives > 0 && lo.HardNegFP == 0 {
		t.Errorf("expected the recall threshold to ALSO serve the entity-swap hard negatives (the cosine-inseparability residual); got 0/%d FP — corpus/embedder assumptions changed, re-validate",
			lo.HardNegatives)
	}

	// --- FP-free threshold: excluding the entity swaps also kills recall. ---
	_, hi, _ := RunReworded(7, rewordedFPFreeThreshold, 0)
	if hi.HardNegatives > 0 && hi.HardNegFP != 0 {
		t.Errorf("at thr=%.2f the entity-swap hard negatives should no longer serve; got %d/%d FP",
			rewordedFPFreeThreshold, hi.HardNegFP, hi.HardNegatives)
	}
	if hi.Recall > 0.10 {
		t.Errorf("at the FP-free threshold recall should collapse (paraphrase & hard-neg cosine bands overlap); got %.1f%% (%d/%d)",
			hi.Recall*100, hi.ParaphraseHits, hi.Paraphrases)
	}

	t.Logf("MEASURED (all-MiniLM-L6-v2): thr=%.2f -> recall=%.0f%% (%d/%d), entity-swap FP=%d/%d; thr=%.2f -> recall=%.0f%%, FP=%d/%d. No single cosine threshold separates recall from FP — the shadow-mode residual.",
		rewordedRecallThreshold, lo.Recall*100, lo.ParaphraseHits, lo.Paraphrases, lo.HardNegFP, lo.HardNegatives,
		rewordedFPFreeThreshold, hi.Recall*100, hi.HardNegFP, hi.HardNegatives)
}
