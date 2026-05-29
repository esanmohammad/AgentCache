package semantic

import "testing"

func TestReranker_MonotonicAndBounded(t *testing.T) {
	r := DefaultReranker()
	base := Features{Cosine: 0.5, BM25: 0.5, LenRatio: 0.5, PrefixOverlap: 0.5, ToolSetMatch: 1, SameModel: 1}

	hiCos := base
	hiCos.Cosine = 0.95
	if r.Score(hiCos) <= r.Score(base) {
		t.Fatalf("score must increase with cosine")
	}

	hiBM := base
	hiBM.BM25 = 1.0
	if r.Score(hiBM) <= r.Score(base) {
		t.Fatalf("score must increase with BM25")
	}

	hiTool := base
	hiTool.ToolSetMatch = 1
	loTool := base
	loTool.ToolSetMatch = 0
	if r.Score(hiTool) <= r.Score(loTool) {
		t.Fatalf("score must increase with tool-set match")
	}

	if s := r.Score(base); s <= 0 || s >= 1 {
		t.Fatalf("score must be in (0,1), got %v", s)
	}
}
