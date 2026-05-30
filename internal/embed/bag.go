package embed

import (
	"hash/fnv"
	"math"
	"strings"
	"unicode"
)

// BagEmbedder is a dependency-free embedder using the hashing trick (feature
// hashing) over word tokens: each token is hashed to a dimension with a signed
// contribution, then the vector is L2-normalized. Unlike the pure-hash
// StubEmbedder, it produces a real similarity gradient — texts that share
// tokens have higher cosine similarity — which makes the semantic tier's
// confidence gating meaningfully testable without a heavyweight model.
//
// It is a baseline, NOT a semantic model: it captures lexical overlap, not
// meaning. The production embedder is ONNX all-MiniLM-L6-v2 behind the same
// Embedder interface (see doc.go for the spike verdict).
type BagEmbedder struct {
	dim int
}

// NewBag returns a BagEmbedder of the given dimensionality (default 384).
func NewBag(dim int) *BagEmbedder {
	if dim <= 0 {
		dim = 384
	}
	return &BagEmbedder{dim: dim}
}

// Dim returns the embedding dimensionality.
func (b *BagEmbedder) Dim() int { return b.dim }

// Kind reports the lexical-baseline backend (lets the startup guard recognise it
// behind the Embedder interface).
func (b *BagEmbedder) Kind() Kind { return KindBag }

// Embed hashes text's tokens into an L2-normalized vector. Empty/token-less
// text yields a zero vector (cosine 0 against everything).
func (b *BagEmbedder) Embed(text string) ([]float32, error) {
	vec := make([]float32, b.dim)
	for _, tok := range Tokenize(text) {
		idx := hash32(tok) % uint32(b.dim)
		// Independent sign hash keeps the feature mapping unbiased.
		if hash32("\x00sign\x00"+tok)&1 == 0 {
			vec[idx]++
		} else {
			vec[idx]--
		}
	}
	normalize(vec)
	return vec, nil
}

var _ Embedder = (*BagEmbedder)(nil)

func hash32(s string) uint32 {
	h := fnv.New32a()
	_, _ = h.Write([]byte(s))
	return h.Sum32()
}

// Tokenize lowercases text and splits it on any non-alphanumeric rune. It is
// the shared tokenizer for both the bag embedder and the BM25 lexical index, so
// the two operate on the same token stream.
func Tokenize(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
}

// normalize scales vec to unit L2 length in place (no-op for a zero vector).
func normalize(vec []float32) {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	if sum == 0 {
		return
	}
	inv := float32(1 / math.Sqrt(sum))
	for i := range vec {
		vec[i] *= inv
	}
}
