//go:build onnx

package bench

import "testing"

// TestRewordedMeasuredRecall is the MEASURED twin (onnx build) of
// TestBagFailsToRecall: a real semantic embedder MUST recall the
// disjoint-vocabulary paraphrases the bag baseline misses, while NOT false-hitting
// the shared-vocabulary hard negatives. Validate the exact thresholds on the first
// tagged build — MiniLM's paraphrase-cosine range may require tuning
// rewordedTestThreshold; the SHAPE of the assertion (recall high, hardFP low) is
// the contract. Not compiled by the default dev/CI gate (needs cgo + onnxruntime +
// a model). See R4/R1.
func TestRewordedMeasuredRecall(t *testing.T) {
	_, recall, semantic := RunReworded(7, rewordedTestThreshold, 0)
	if !semantic {
		t.Fatal("onnx build must report a semantic embedder")
	}
	if recall.Paraphrases == 0 {
		t.Fatal("no paraphrase samples scored")
	}
	if recall.Recall <= 0.5 {
		t.Errorf("semantic recall = %.1f%% (%d/%d); a real embedder must recall genuine rewordings (>50%%)",
			recall.Recall*100, recall.ParaphraseHits, recall.Paraphrases)
	}
	// Hard negatives (shared vocabulary, different meaning) must not be served: with
	// the negation/entity guard a real embedder distinguishes them. Allow a small
	// budget for borderline cases.
	if recall.HardNegatives > 0 && float64(recall.HardNegFP)/float64(recall.HardNegatives) > 0.10 {
		t.Errorf("hard-negative FP = %d/%d (> 10%% budget); the embedder is false-hitting near-duplicates",
			recall.HardNegFP, recall.HardNegatives)
	}
}
