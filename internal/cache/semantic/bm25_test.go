package semantic

import (
	"fmt"
	"testing"
)

func TestBM25_IDFFavorsRareTerm(t *testing.T) {
	m := NewBM25()
	for i := 0; i < 8; i++ {
		m.Add(fmt.Sprintf("common%d", i), []string{"deploy", "the", "app"})
	}
	m.Add("rare", []string{"deploy", "kubernetes", "cluster"})

	// "deploy" is in every doc (low IDF); "kubernetes" only in "rare" (high IDF).
	hits := m.Search([]string{"deploy", "kubernetes"}, 5)
	if len(hits) == 0 || hits[0].ID != "rare" {
		t.Fatalf("rare-term doc should rank first by IDF: %+v", hits)
	}
	// A query of only the common term should not single out "rare".
	if h := m.Search([]string{"deploy"}, 20); len(h) != 9 {
		t.Fatalf("all 9 docs contain 'deploy', got %d hits", len(h))
	}
}

func TestBM25_RemoveAndReplace(t *testing.T) {
	m := NewBM25()
	m.Add("a", []string{"x", "y"})
	m.Add("b", []string{"x"})
	if m.Len() != 2 {
		t.Fatalf("Len = %d, want 2", m.Len())
	}
	m.Add("a", []string{"z"}) // replace: y is gone
	if h := m.Search([]string{"y"}, 5); len(h) != 0 {
		t.Fatalf("'y' should be gone after replace, got %+v", h)
	}
	m.Remove("b")
	if m.Len() != 1 {
		t.Fatalf("Len = %d, want 1 after remove", m.Len())
	}
	if h := m.Search([]string{"x"}, 5); len(h) != 0 {
		t.Fatalf("'x' only existed in removed/replaced docs, got %+v", h)
	}
}

func TestBM25_EmptyAndK(t *testing.T) {
	m := NewBM25()
	if h := m.Search([]string{"x"}, 5); h != nil {
		t.Fatalf("empty index should return nil, got %+v", h)
	}
	m.Add("a", []string{"x"})
	if h := m.Search([]string{"x"}, 0); h != nil {
		t.Fatalf("k=0 should return nil")
	}
}
