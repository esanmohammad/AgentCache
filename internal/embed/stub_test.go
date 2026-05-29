package embed

import (
	"math"
	"testing"
)

const normTolerance = 1e-5

func l2Norm(vec []float32) float64 {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	return math.Sqrt(sum)
}

func vecEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestStubEmbedderDeterministic(t *testing.T) {
	e := NewStub(128)
	const text = "the quick brown fox jumps over the lazy dog"

	first, err := e.Embed(text)
	if err != nil {
		t.Fatalf("Embed returned error: %v", err)
	}
	second, err := e.Embed(text)
	if err != nil {
		t.Fatalf("Embed returned error: %v", err)
	}
	if !vecEqual(first, second) {
		t.Fatalf("embeddings for identical text differ:\n first=%v\nsecond=%v", first, second)
	}

	// A second embedder of the same dimension must agree as well.
	other, err := NewStub(128).Embed(text)
	if err != nil {
		t.Fatalf("Embed returned error: %v", err)
	}
	if !vecEqual(first, other) {
		t.Fatalf("embeddings from distinct embedders differ for identical text")
	}
}

func TestStubEmbedderDim(t *testing.T) {
	for _, dim := range []int{1, 8, 64, 384, 768} {
		e := NewStub(dim)
		if got := e.Dim(); got != dim {
			t.Errorf("Dim() = %d, want %d", got, dim)
		}
		vec, err := e.Embed("hello world")
		if err != nil {
			t.Fatalf("Embed returned error: %v", err)
		}
		if len(vec) != dim {
			t.Errorf("len(Embed()) = %d, want %d", len(vec), dim)
		}
	}
}

func TestNewStubClampsDim(t *testing.T) {
	for _, dim := range []int{0, -1, -100} {
		e := NewStub(dim)
		if e.Dim() != 1 {
			t.Errorf("NewStub(%d).Dim() = %d, want 1 (clamped)", dim, e.Dim())
		}
		vec, err := e.Embed("x")
		if err != nil {
			t.Fatalf("Embed returned error: %v", err)
		}
		if len(vec) != 1 {
			t.Errorf("len(Embed()) = %d, want 1", len(vec))
		}
		if n := l2Norm(vec); math.Abs(n-1) > normTolerance {
			t.Errorf("clamped vector not unit norm: got %v", n)
		}
	}
}

func TestStubEmbedderUnitNorm(t *testing.T) {
	e := NewStub(384)
	texts := []string{
		"",
		"a",
		"hello",
		"the quick brown fox",
		"a much longer sentence that should still produce a unit-norm vector regardless of length",
		"unicode: café résumé 日本語 🚀",
	}
	for _, text := range texts {
		vec, err := e.Embed(text)
		if err != nil {
			t.Fatalf("Embed(%q) returned error: %v", text, err)
		}
		if n := l2Norm(vec); math.Abs(n-1) > normTolerance {
			t.Errorf("Embed(%q) norm = %v, want 1 within %v", text, n, normTolerance)
		}
	}
}

func TestStubEmbedderDifferentTexts(t *testing.T) {
	e := NewStub(256)
	a, err := e.Embed("first text")
	if err != nil {
		t.Fatalf("Embed returned error: %v", err)
	}
	b, err := e.Embed("second text")
	if err != nil {
		t.Fatalf("Embed returned error: %v", err)
	}
	if vecEqual(a, b) {
		t.Fatalf("different texts produced identical vectors")
	}

	// Even a one-character difference must change the vector.
	c, err := e.Embed("first texu")
	if err != nil {
		t.Fatalf("Embed returned error: %v", err)
	}
	if vecEqual(a, c) {
		t.Fatalf("near-identical texts produced identical vectors")
	}
}

func TestStubEmbedderImplementsEmbedder(t *testing.T) {
	var _ Embedder = NewStub(16)
}
