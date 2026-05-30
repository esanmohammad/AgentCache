package embed

import "testing"

func TestNew_FactoryDispatch(t *testing.T) {
	// bag (and empty) -> the lexical baseline.
	for _, prov := range []Kind{"", KindBag} {
		e, err := New(Config{Provider: prov, Dim: 128})
		if err != nil {
			t.Fatalf("New(%q): %v", prov, err)
		}
		if _, ok := e.(*BagEmbedder); !ok {
			t.Errorf("New(%q) = %T, want *BagEmbedder", prov, e)
		}
		if e.Dim() != 128 {
			t.Errorf("New(%q).Dim() = %d, want 128", prov, e.Dim())
		}
		if d, ok := e.(Described); !ok || d.Kind() != KindBag {
			t.Errorf("New(%q) Kind() != bag", prov)
		}
	}

	// onnx without the build tag -> loud error (never a silent bag fallback).
	if _, err := New(Config{Provider: KindONNX, Path: "x.onnx"}); err == nil {
		t.Error("New(onnx) without -tags onnx: want an error, got nil")
	}

	// unknown provider -> error.
	if _, err := New(Config{Provider: "totally-bogus"}); err == nil {
		t.Error("New(unknown): want an error, got nil")
	}
}

func TestL2Normalize(t *testing.T) {
	v := []float32{3, 4} // norm 5
	L2Normalize(v)
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if d := sum - 1.0; d < -1e-6 || d > 1e-6 {
		t.Errorf("L2Normalize: |v|^2 = %v, want 1", sum)
	}
	// zero vector is a no-op (no NaN).
	z := []float32{0, 0}
	L2Normalize(z)
	if z[0] != 0 || z[1] != 0 {
		t.Errorf("L2Normalize(zero) = %v, want unchanged", z)
	}
}
