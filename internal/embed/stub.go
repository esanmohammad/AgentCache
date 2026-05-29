package embed

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
)

// StubEmbedder is a deterministic, hash-based Embedder used until the real ONNX
// MiniLM model lands. It expands the text into dim float32 components derived
// from a SHA-256-based stream and L2-normalizes the result, so vectors live on
// the unit hypersphere just like real sentence embeddings. It carries no
// semantic meaning, but it is stable, fast and dependency-free, which is enough
// to exercise the semantic cache path end to end.
type StubEmbedder struct {
	dim int
}

// compile-time assertion that StubEmbedder satisfies Embedder.
var _ Embedder = (*StubEmbedder)(nil)

// NewStub returns a StubEmbedder producing vectors of the given dimension. dim
// is clamped to a minimum of 1.
func NewStub(dim int) *StubEmbedder {
	if dim < 1 {
		dim = 1
	}
	return &StubEmbedder{dim: dim}
}

// Dim returns the dimensionality of vectors produced by Embed.
func (e *StubEmbedder) Dim() int { return e.dim }

// Embed deterministically hashes text into Dim() float32 values and
// L2-normalizes them to unit length.
//
// Each component is produced by hashing the text together with a 64-bit
// little-endian counter, giving an effectively independent pseudo-random stream
// per component. The raw uint64 from the digest is mapped to the range
// [-1, 1). The all-zero-norm case (degenerate, e.g. dim==1 yielding 0) is
// handled by emitting a fixed unit basis vector so the result is always
// well-defined and unit-norm.
func (e *StubEmbedder) Embed(text string) ([]float32, error) {
	vec := make([]float32, e.dim)
	b := []byte(text)

	var counter [8]byte
	var norm float64
	for i := 0; i < e.dim; i++ {
		binary.LittleEndian.PutUint64(counter[:], uint64(i))
		h := sha256.New()
		h.Write(counter[:])
		h.Write(b)
		sum := h.Sum(nil)

		// Map the first 8 bytes of the digest into [-1, 1).
		u := binary.LittleEndian.Uint64(sum[:8])
		f := float64(u)/float64(math.MaxUint64)*2 - 1

		vec[i] = float32(f)
		norm += f * f
	}

	norm = math.Sqrt(norm)
	if norm == 0 {
		// Degenerate input; return a canonical unit vector.
		vec[0] = 1
		return vec, nil
	}
	inv := float32(1 / norm)
	for i := range vec {
		vec[i] *= inv
	}
	return vec, nil
}
