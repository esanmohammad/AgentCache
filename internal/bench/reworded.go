package bench

import (
	_ "embed"
	"encoding/json"
	"fmt"
)

// reworded.go builds the M21 credibility workload from a hand-labeled gold corpus
// (testdata/reworded.json). Unlike the synthetic surface workload — whose
// "paraphrases" are token-shuffles that embed at cosine ~1.0 on the bag baseline
// and so are exact dupes in disguise — these paraphrases use DISJOINT vocabulary,
// so only a genuine semantic embedder recalls them. On the bag baseline the
// workload is a DIAGNOSTIC: it MUST fail to recall (proving the bench measures
// meaning, not overlap). Under a real embedder (-tags onnx / a RemoteEmbedder) it
// is MEASURED. See R4.

//go:embed testdata/reworded.json
var rewordedJSON []byte

// rewordedCorpus is the on-disk gold structure.
type rewordedCorpus struct {
	Provenance string            `json:"_provenance"`
	Clusters   []rewordedCluster `json:"clusters"`
}

type rewordedCluster struct {
	Answer        string         `json:"answer"`
	Canonical     string         `json:"canonical"`
	Paraphrases   []string       `json:"paraphrases"`
	HardNegatives []hardNegative `json:"hard_negatives"`
}

type hardNegative struct {
	Query  string `json:"query"`
	Answer string `json:"answer"`
}

// LoadReworded parses the embedded gold corpus. It is exported so a test can
// assert on its shape (e.g. that paraphrases and hard negatives exist).
func LoadReworded() (rewordedCorpus, error) {
	var c rewordedCorpus
	if err := json.Unmarshal(rewordedJSON, &c); err != nil {
		return c, fmt.Errorf("bench: parse reworded.json: %w", err)
	}
	if len(c.Clusters) == 0 {
		return c, fmt.Errorf("bench: reworded.json has no clusters")
	}
	return c, nil
}

// GenReworded builds the credibility workload. Ordering is deliberate and
// SEED-INDEPENDENT for the canonical-first invariant: every cluster's canonical
// is emitted FIRST (so each misses and is stored in the corpus), THEN the
// paraphrases and hard negatives follow (shuffled by seed). A paraphrase shares
// its cluster's intent/answer, so a hit on it is correct RECALL; a hard negative
// has its OWN intent/answer, so a hit on it serves the wrong cluster's answer —
// a provable false positive.
//
// Intent layout: cluster c uses intent c; hard negatives use a disjoint high
// range (hardNegBase + running index) so a hard-negative hit can never be scored
// as correct.
func GenReworded(seed uint64) Workload {
	corpus, err := LoadReworded()
	if err != nil {
		// A corrupt embedded asset is a build/test error, surfaced as an empty,
		// clearly-named workload rather than a panic in the harness.
		return Workload{Name: "reworded (LOAD ERROR: " + err.Error() + ")", Answers: map[int]string{}}
	}
	const hardNegBase = 1000000
	w := Workload{
		Name:    fmt.Sprintf("reworded (%d clusters, disjoint-vocab paraphrases + shared-vocab hard negatives)", len(corpus.Clusters)),
		Answers: map[int]string{},
	}

	var canonicals, rest []Sample
	hn := hardNegBase
	for c, cl := range corpus.Clusters {
		w.Answers[c] = cl.Answer
		canonicals = append(canonicals, Sample{Body: chatBody(cl.Canonical), Intent: c, Kind: KindCanonical})
		for _, p := range cl.Paraphrases {
			rest = append(rest, Sample{Body: chatBody(p), Intent: c, Kind: KindParaphrase})
		}
		for _, neg := range cl.HardNegatives {
			w.Answers[hn] = neg.Answer
			rest = append(rest, Sample{Body: chatBody(neg.Query), Intent: hn, Kind: KindHardNegative})
			hn++
		}
	}
	// Shuffle only the non-canonical tail (canonicals must precede it so they
	// populate the corpus first). The shuffle is seeded for reproducibility.
	rng := newRNG(seed)
	rng.Shuffle(len(rest), func(i, j int) { rest[i], rest[j] = rest[j], rest[i] })
	w.Samples = append(canonicals, rest...)
	return w
}

// RewordedRecall folds a reworded run's outcomes into the two credibility numbers:
// paraphrase RECALL (fraction of paraphrase samples that hit AND served the
// correct cluster answer) and hard-negative FALSE POSITIVES (hard-negative
// samples that hit and served some other cluster's answer). The bag baseline must
// show recall < 0.10 (DIAGNOSTIC); a real embedder shows high recall with hardFP
// at or below budget (MEASURED).
type RewordedRecall struct {
	Paraphrases    int
	ParaphraseHits int     // hits that served the correct answer
	Recall         float64 // ParaphraseHits / Paraphrases
	HardNegatives  int
	HardNegFP      int // hard-negative hits that served a wrong answer
}

// ScoreReworded computes RewordedRecall from a workload's samples and outcomes.
func ScoreReworded(w Workload, out []Outcome) RewordedRecall {
	var r RewordedRecall
	for i, s := range w.Samples {
		if i >= len(out) {
			break
		}
		o := out[i]
		switch s.Kind {
		case KindParaphrase:
			r.Paraphrases++
			if o.Hit && o.Answer == w.Answers[s.Intent] {
				r.ParaphraseHits++
			}
		case KindHardNegative:
			r.HardNegatives++
			if o.Hit && o.Answer != w.Answers[s.Intent] {
				r.HardNegFP++
			}
		}
	}
	if r.Paraphrases > 0 {
		r.Recall = float64(r.ParaphraseHits) / float64(r.Paraphrases)
	}
	return r
}
