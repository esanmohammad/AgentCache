//go:build onnx

package bench

import "agentcache/internal/embed"

// benchEmbedderSemantic is true in the onnx build: the bench embedder is a real
// semantic model, so the bag-baseline lexical FP budgets on the synthetic
// surface/confusable workloads do not apply (the confusable intents embed at
// cosine >0.99 — the entity-swap inseparability the reworded test documents). The
// embedder's true FP is MEASURED on the reworded gold corpus. See benchEmbedderSemantic
// in embedder_default.go for the default-build counterpart.
const benchEmbedderSemantic = true

// defaultBenchEmbedder (onnx build) returns the real ONNX MiniLM embedder and
// reports semantic=true, so the reworded workload is MEASURED. VALIDATED 2026-06-02
// (all-MiniLM-L6-v2): it recalls the disjoint-vocab paraphrases the bag baseline
// misses (~50% vs <10%) — but cosine alone CANNOT reject the surface-near-identical
// entity-swap hard negatives, whose cosine meets/exceeds the paraphrases'. The model
// at ./models/minilm.onnx (+ sibling vocab.txt) is provisioned out of band and
// gitignored; see TestRewordedMeasuredRecall for the measured contract. See R4/R1.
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
