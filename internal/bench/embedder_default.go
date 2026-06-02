//go:build !onnx

package bench

import "agentcache/internal/embed"

// benchEmbedderSemantic reports whether this build's bench embedder is a real
// semantic model. False in the default build: the synthetic surface/confusable
// workloads' lexical FP budgets (TestSemanticWorkload, TestThresholdSweepMonotone)
// apply to the bag baseline. The onnx build flips it to true so those bag-specific
// budgets are skipped — the embedder's true FP is MEASURED on the reworded gold
// corpus, not on the lexically-constructed synthetic workloads.
const benchEmbedderSemantic = false

// defaultBenchEmbedder (default build) returns the lexical bag-of-words baseline
// and reports semantic=false. With this embedder the reworded workload is a
// DIAGNOSTIC: it MUST fail to recall the disjoint-vocabulary paraphrases (the
// credibility test asserts recall < 0.10), proving the bench measures genuine
// meaning rather than token overlap. The real embedder lives in embedder_onnx.go
// behind //go:build onnx. See R4.
func defaultBenchEmbedder(dim int) (embed.Embedder, bool) {
	return embed.NewBag(dim), false
}
