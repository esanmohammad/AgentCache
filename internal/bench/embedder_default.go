//go:build !onnx

package bench

import "agentcache/internal/embed"

// defaultBenchEmbedder (default build) returns the lexical bag-of-words baseline
// and reports semantic=false. With this embedder the reworded workload is a
// DIAGNOSTIC: it MUST fail to recall the disjoint-vocabulary paraphrases (the
// credibility test asserts recall < 0.10), proving the bench measures genuine
// meaning rather than token overlap. The real embedder lives in embedder_onnx.go
// behind //go:build onnx. See R4.
func defaultBenchEmbedder(dim int) (embed.Embedder, bool) {
	return embed.NewBag(dim), false
}
