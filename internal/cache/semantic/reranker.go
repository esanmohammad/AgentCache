package semantic

import "math"

// FeatureReranker is a logistic model over the candidate Features (PLAN.md
// §7.4 step 4): score = sigmoid(W·features + Bias). It is deliberately a simple,
// inspectable linear-logistic form — the weights can later be fit by the
// threshold/shadow learner (M6) from divergence samples. No second ONNX model.
type FeatureReranker struct {
	W    Features
	Bias float64
}

// DefaultReranker returns hand-set weights: cosine dominates (it is the trusted
// semantic signal), BM25 contributes a meaningful lexical correction, and the
// structural features nudge ties. The negative bias keeps weak matches low.
func DefaultReranker() *FeatureReranker {
	return &FeatureReranker{
		W: Features{
			Cosine:        6.0,
			BM25:          3.0,
			LenRatio:      0.5,
			PrefixOverlap: 1.0,
			ToolSetMatch:  1.0,
			SameModel:     0.5,
		},
		Bias: -3.0,
	}
}

// Score returns sigmoid(W·f + Bias) in (0,1).
func (r *FeatureReranker) Score(f Features) float64 {
	z := r.W.Cosine*f.Cosine +
		r.W.BM25*f.BM25 +
		r.W.LenRatio*f.LenRatio +
		r.W.PrefixOverlap*f.PrefixOverlap +
		r.W.ToolSetMatch*f.ToolSetMatch +
		r.W.SameModel*f.SameModel +
		r.Bias
	return 1 / (1 + math.Exp(-z))
}

var _ Reranker = (*FeatureReranker)(nil)
