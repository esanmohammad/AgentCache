// Package embed defines the text-embedding abstraction used by the semantic
// cache path and provides implementations of it. See PLAN.md §10 and PLAN_V2 M14.
//
// The semantic path turns a request into a fixed-size float32 vector and looks
// up approximate nearest neighbours in a store.VectorIndex. The default build
// ships the dependency-free BagEmbedder (feature hashing — lexical overlap, NOT
// meaning). A genuine sentence embedder is selectable via Config.Provider:
//   - "onnx": ONNX all-MiniLM-L6-v2, compiled only under -tags onnx (cgo +
//     onnxruntime shared lib + a model file). The non-tagged build returns a loud
//     error if onnx is selected, so a misconfiguration never silently degrades.
//   - "remote": an OpenAI-compatible POST /v1/embeddings HTTP backend (remote.go).
//     Pure-Go (net/http, no new dependency), so it works in the default build; it
//     is billable + network-bound, hence on-when-configured (never the default).
//
// Per the single-static-binary rule, the default `go build ./...` stays pure-Go
// and dependency-free; ONNX is an opt-in rebuild, and "remote" needs only config.
package embed

import (
	"fmt"
	"time"
)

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

// Kind identifies an embedder backend.
type Kind string

const (
	KindBag    Kind = "bag"    // dependency-free feature-hashing baseline (lexical, not semantic)
	KindONNX   Kind = "onnx"   // ONNX MiniLM, built only with -tags onnx
	KindRemote Kind = "remote" // OpenAI-compatible /v1/embeddings HTTP backend (pure-Go, on-when-configured)
)

// Described is an optional capability: it reports an embedder's backend Kind so
// callers (e.g. the startup safety guard) can recognise the lexical baseline
// behind the Embedder interface without a concrete type switch.
type Described interface {
	Kind() Kind
}

// Config selects and parameterises an embedder backend.
type Config struct {
	Provider  Kind          // "" or "bag" => baseline; "onnx" => MiniLM (needs -tags onnx); "remote" => HTTP backend
	Model     string        // model id; advisory for bag/onnx, sent as the request "model" by the remote backend
	Path      string        // path to the model file (onnx backend)
	Dim       int           // embedding dimensionality (bag default); onnx reports its true Dim(); REQUIRED for remote
	Endpoint  string        // remote backend: OpenAI-compatible /v1/embeddings URL (required for remote)
	APIKeyEnv string        // remote backend: env var holding the API key (never the key itself); empty => no auth header
	Timeout   time.Duration // remote backend: per-embed HTTP timeout (default 10s)
	Normalize bool          // advisory: the remote backend always L2-normalizes (the index requires unit vectors)
	// MaxInputChars caps the input the remote backend embeds, keeping the TAIL
	// when over the cap (0 = no cap). A small local embedder has a hard context
	// window (e.g. ~2k tokens for nomic-embed-text); an over-long input makes the
	// endpoint reject the whole call (HTTP 400), which blinds the lane. Capping
	// lets oversized prompts still embed. The tail is kept because a request's
	// DISTINGUISHING content (the latest turn / task) trails its shared boilerplate
	// (persona/system), so the tail discriminates better than the head. Note the
	// trade-off: truncation is lossy, so two requests sharing a tail can collide to
	// a high cosine — the exact-match (RawHash) path is the collision-proof
	// complement. Applied identically on Store and Lookup, so keys stay consistent.
	MaxInputChars int
}

// New constructs the configured embedder backend. It NEVER silently falls back
// to the bag baseline for a non-empty unknown/unbuilt provider — a misconfigured
// embedder fails loud so an operator cannot believe they enabled a real model
// while running the lexical baseline.
func New(c Config) (Embedder, error) {
	switch c.Provider {
	case "", KindBag:
		return NewBag(c.Dim), nil
	case KindONNX:
		return newONNX(c) // build-tag dispatched: real under -tags onnx, loud error otherwise
	case KindRemote:
		return newRemote(c) // pure-Go HTTP embeddings backend (on-when-configured)
	default:
		return nil, fmt.Errorf("embed: unknown provider %q (want bag|onnx|remote)", c.Provider)
	}
}

// L2Normalize scales v to unit L2 length in place (no-op for a zero vector). It
// is the shared normalizer so every backend satisfies store.Brute's
// cosine==dot-product assumption (vectors must be unit-norm).
func L2Normalize(v []float32) { normalize(v) }
