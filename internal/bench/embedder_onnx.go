//go:build onnx

package bench

import "agentcache/internal/embed"

// defaultBenchEmbedder (onnx build) returns the real ONNX MiniLM embedder and
// reports semantic=true, so the reworded workload is MEASURED: it must RECALL the
// disjoint-vocabulary paraphrases (recall well above 0) while NOT hitting the
// shared-vocabulary hard negatives. The model path/dim mirror the production
// defaults; validate the embed.New(onnx) API + model availability on the first
// tagged build (this file is not compiled by the default dev/CI gate). See R4/R1.
//
// dim is ignored: the ONNX backend reports its own true dimensionality
// (all-MiniLM-L6-v2 => 384); the caller sizes the index from emb.Dim().
func defaultBenchEmbedder(_ int) (embed.Embedder, bool) {
	emb, err := embed.New(embed.Config{
		Provider:  embed.KindONNX,
		Model:     "all-MiniLM-L6-v2",
		Path:      "./models/minilm.onnx",
		Dim:       384,
		Normalize: true,
	})
	if err != nil {
		// A misconfigured/unavailable model must fail loudly in the benchmark rather
		// than silently fall back to the bag baseline (which would mislabel a bag run
		// as MEASURED). Panic here is acceptable: the bench is a dev/CI tool, not the
		// serving binary.
		panic("bench: onnx embedder requested but unavailable: " + err.Error())
	}
	return emb, true
}
