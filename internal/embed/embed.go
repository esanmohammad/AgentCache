// Package embed defines the text-embedding abstraction used by the semantic
// cache path and provides implementations of it. See PLAN.md §10.
//
// The semantic path turns a request into a fixed-size float32 vector and looks
// up approximate nearest neighbours in a store.VectorIndex. Production will use
// an ONNX MiniLM model; until that lands, StubEmbedder (see stub.go) provides a
// deterministic, dependency-free embedding so the rest of the pipeline can be
// built and tested.
package embed

// Embedder turns text into a fixed-dimensional embedding vector.
//
// Implementations must be safe for concurrent use and deterministic: embedding
// the same text twice must return identical vectors, since callers may rely on
// embeddings as cache keys.
type Embedder interface {
	// Embed returns the embedding of text. The returned slice always has
	// length Dim().
	Embed(text string) ([]float32, error)

	// Dim returns the dimensionality of vectors produced by Embed.
	Dim() int
}
