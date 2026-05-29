package semantic

// Scored is an (id, score) pair; a higher score is a better match.
type Scored struct {
	ID    string
	Score float64
}

// Features are the per-candidate inputs to the reranker (PLAN.md §7.4 step 4).
// All fields are normalized to roughly [0,1] by the retrieval pipeline before
// scoring so the learned/default weights are comparable.
type Features struct {
	Cosine        float64 // embedding cosine similarity, clamped to [0,1]
	BM25          float64 // BM25 score normalized by the best in the candidate set
	LenRatio      float64 // min(qlen,dlen)/max(qlen,dlen)
	PrefixOverlap float64 // shared leading-token fraction
	ToolSetMatch  float64 // 1 if the two requests expose the same tool set, else 0
	SameModel     float64 // 1 if same model, else 0
}

// Reranker scores a candidate from its features; higher means more relevant.
type Reranker interface {
	Score(Features) float64
}
