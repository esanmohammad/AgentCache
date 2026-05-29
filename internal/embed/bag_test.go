package embed

import (
	"math"
	"testing"
)

func cosine(a, b []float32) float64 {
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}

func mustEmbed(t *testing.T, e Embedder, s string) []float32 {
	t.Helper()
	v, err := e.Embed(s)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestBagEmbedder_SimilarityGradient(t *testing.T) {
	e := NewBag(384)

	a := mustEmbed(t, e, "what is the weather in Paris today")
	aDup := mustEmbed(t, e, "what is the weather in Paris today")
	overlap := mustEmbed(t, e, "what is the weather in Paris right now")
	unrelated := mustEmbed(t, e, "compile the quarterly financial report")

	// Identical text -> cosine ~1.
	if c := cosine(a, aDup); math.Abs(c-1) > 1e-5 {
		t.Fatalf("identical cosine = %v, want ~1", c)
	}
	// Overlapping text -> high; unrelated -> low; gradient must hold.
	cOverlap := cosine(a, overlap)
	cUnrelated := cosine(a, unrelated)
	if !(cOverlap > 0.5) {
		t.Fatalf("overlap cosine = %v, want > 0.5", cOverlap)
	}
	if !(cOverlap > cUnrelated) {
		t.Fatalf("expected overlap (%v) > unrelated (%v)", cOverlap, cUnrelated)
	}
	if cUnrelated > 0.3 {
		t.Fatalf("unrelated cosine = %v, want low (<0.3)", cUnrelated)
	}
}

func TestBagEmbedder_DeterministicAndNormalized(t *testing.T) {
	e := NewBag(256)
	if e.Dim() != 256 {
		t.Fatalf("Dim = %d, want 256", e.Dim())
	}
	v1 := mustEmbed(t, e, "hello world")
	v2 := mustEmbed(t, e, "hello world")
	for i := range v1 {
		if v1[i] != v2[i] {
			t.Fatalf("non-deterministic at %d: %v vs %v", i, v1[i], v2[i])
		}
	}
	if n := cosine(v1, v1); math.Abs(n-1) > 1e-5 {
		t.Fatalf("not unit norm: self-dot = %v", n)
	}
}

func TestBagEmbedder_EmptyIsZero(t *testing.T) {
	e := NewBag(64)
	v := mustEmbed(t, e, "   !!!   ")
	for _, x := range v {
		if x != 0 {
			t.Fatalf("token-less text must yield zero vector, got %v", x)
		}
	}
}
