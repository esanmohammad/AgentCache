package store

import "testing"

func TestBrute_SearchRanksByCosine(t *testing.T) {
	idx := NewBrute(2)
	idx.Add("a", []float32{1, 0}, map[string]string{"k": "a"})
	idx.Add("b", []float32{0, 1}, nil)
	idx.Add("c", []float32{0.7071, 0.7071}, nil)

	hits := idx.Search([]float32{1, 0}, 3)
	if len(hits) != 3 {
		t.Fatalf("got %d hits, want 3", len(hits))
	}
	if hits[0].ID != "a" {
		t.Fatalf("nearest = %q, want a", hits[0].ID)
	}
	if hits[0].Score < hits[1].Score || hits[1].Score < hits[2].Score {
		t.Fatalf("hits not sorted by descending score: %+v", hits)
	}
	if hits[0].Meta["k"] != "a" {
		t.Fatalf("meta not returned: %+v", hits[0].Meta)
	}
}

func TestBrute_TopKLimit(t *testing.T) {
	idx := NewBrute(2)
	for _, id := range []string{"a", "b", "c", "d"} {
		idx.Add(id, []float32{1, 0}, nil)
	}
	if got := len(idx.Search([]float32{1, 0}, 2)); got != 2 {
		t.Fatalf("top-2 returned %d", got)
	}
}

func TestBrute_AddReplacesAndRemove(t *testing.T) {
	idx := NewBrute(2)
	idx.Add("x", []float32{1, 0}, nil)
	idx.Add("x", []float32{0, 1}, nil) // replace
	if idx.Len() != 1 {
		t.Fatalf("Len = %d, want 1 after replace", idx.Len())
	}
	if h := idx.Search([]float32{0, 1}, 1); len(h) != 1 || h[0].Score < 0.99 {
		t.Fatalf("replace did not take effect: %+v", h)
	}
	idx.Remove("x")
	if idx.Len() != 0 {
		t.Fatalf("Len = %d, want 0 after remove", idx.Len())
	}
	if h := idx.Search([]float32{0, 1}, 1); len(h) != 0 {
		t.Fatalf("search after remove returned %d", len(h))
	}
}

func TestBrute_DimMismatchIgnored(t *testing.T) {
	idx := NewBrute(3)
	idx.Add("bad", []float32{1, 0}, nil) // wrong dim
	if idx.Len() != 0 {
		t.Fatalf("mismatched-dim vector should be ignored, Len = %d", idx.Len())
	}
}
