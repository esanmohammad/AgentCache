package semantic

// defaultRRFConstant dampens the contribution of low-ranked items; 60 is the
// value from the original Reciprocal Rank Fusion paper.
const defaultRRFConstant = 60.0

// RRF fuses several ranked lists by Reciprocal Rank Fusion (PLAN.md §7.4 step 3):
// each document scores sum over lists of 1/(c + rank), where rank is 1-based
// position within that list. Only positions matter, not the lists' raw scores,
// which makes fusion robust to the different score scales of cosine and BM25.
// The result is ranked by fused score, highest first. c<=0 uses the default.
func RRF(c float64, lists ...[]Scored) []Scored {
	if c <= 0 {
		c = defaultRRFConstant
	}
	agg := make(map[string]float64)
	for _, list := range lists {
		for rank, s := range list {
			agg[s.ID] += 1.0 / (c + float64(rank+1))
		}
	}
	out := make([]Scored, 0, len(agg))
	for id, sc := range agg {
		out = append(out, Scored{ID: id, Score: sc})
	}
	sortScored(out)
	return out
}
