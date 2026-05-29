package shadow

import "sort"

// LearnThreshold derives the safest-but-widest similarity cutoff from a set of
// labelled (similarity, match) samples (PLAN.md §10 "Threshold learner").
//
// The control problem is a precision/coverage trade-off. A live cache lane only
// serves a candidate when its retrieval similarity is at or above some cutoff c;
// raising c serves fewer requests but each served answer is more likely correct,
// while lowering c covers more traffic at the cost of more false positives. We
// want the LOWEST cutoff (widest coverage) whose served set still clears a
// precision target with enough evidence behind it, so the route caches as much
// as it safely can.
//
// For a candidate cutoff c the qualifying ("would be served") set is
// {s : s.Similarity >= c}; n is its size and matchRate is the fraction of those
// samples whose Match is true. As c increases the qualifying set only shrinks,
// and both n and matchRate only change when c crosses an actual sample value —
// so scanning the DISTINCT similarities present in the data evaluates every
// cutoff that can possibly change the answer, and is both sufficient and exact.
// We return the smallest such c that satisfies n >= minSupport and
// matchRate >= target.
//
// Boundary behaviour, chosen so the caller fails safe:
//   - minSupport <= 0 is treated as 1: a cutoff must be backed by at least one
//     observation before we trust it.
//   - target <= 0 makes the precision test vacuously true, so we return the
//     lowest cutoff whose set merely has enough support — the widest coverage
//     that is still evidenced.
//   - If NOTHING qualifies (not even the strictest, smallest-set cutoff can
//     reach the target with support), we return (1.0, false). 1.0 is the
//     "trust nothing" sentinel: the caller keeps its configured threshold and
//     serves no hits on this route rather than risking a false positive.
//
// LearnThreshold is a pure function: it sorts a local copy of the candidate
// cutoffs, never mutates the input slice, reads no globals, and is therefore
// deterministic regardless of the order samples arrive in.
func LearnThreshold(samples []Sample, target float64, minSupport int) (threshold float64, ok bool) {
	if minSupport <= 0 {
		// A cutoff with zero support is an opinion with no evidence; require at
		// least one observation so we never "learn" from an empty set.
		minSupport = 1
	}
	if len(samples) == 0 {
		return 1.0, false
	}

	// Candidate cutoffs are the distinct similarity values present in the data,
	// scanned ascending so the FIRST candidate that qualifies is necessarily the
	// smallest (== widest coverage). De-duplicating keeps the result stable when
	// many samples share a similarity and avoids redundant set evaluations.
	cutoffs := distinctSimilarities(samples)

	for _, c := range cutoffs {
		// Count the qualifying set {>= c} and how many of those matched. We
		// recompute per cutoff rather than incrementally because clarity matters
		// more than micro-speed here and the candidate count is bounded by the
		// number of distinct similarities, which is small in practice.
		n := 0
		matched := 0
		for _, s := range samples {
			if s.Similarity >= c {
				n++
				if s.Match {
					matched++
				}
			}
		}
		if n < minSupport {
			// Too little evidence at this cutoff (and, since the set only shrinks
			// as c grows, at every stricter cutoff too) — keep looking only if a
			// LOWER cutoff could still help; but cutoffs are ascending, so a
			// later (higher) cutoff has an even smaller set. We still continue,
			// because support is monotonically non-increasing in c: once it dips
			// below minSupport it can only stay below, so no later candidate can
			// satisfy support either.
			break
		}
		// matchRate >= target, expressed without division so a zero-length set
		// (impossible here, n >= minSupport >= 1) could never divide by zero and
		// to avoid float rounding from a separate ratio: matched/n >= target.
		if float64(matched) >= target*float64(n) {
			return c, true
		}
		// target <= 0 makes the precision test above always succeed once support
		// is met, so the first sufficiently-supported (lowest) cutoff is returned
		// — exactly the documented target<=0 behaviour, with no special case.
	}

	// No candidate cleared precision with support. Fail safe: trust nothing.
	return 1.0, false
}

// distinctSimilarities returns the unique Similarity values of samples in
// ascending order. It allocates its own slice and map so the caller's input is
// never mutated, preserving LearnThreshold's purity and determinism.
func distinctSimilarities(samples []Sample) []float64 {
	seen := make(map[float64]struct{}, len(samples))
	out := make([]float64, 0, len(samples))
	for _, s := range samples {
		if _, dup := seen[s.Similarity]; dup {
			continue
		}
		seen[s.Similarity] = struct{}{}
		out = append(out, s.Similarity)
	}
	sort.Float64s(out)
	return out
}

// Learner is the per-route facade over LearnThreshold (PLAN.md §10). It binds
// the precision target and minimum support a deployment wants and reads each
// route's rolling shadow sample from the shared Recorder, so callers can ask
// "what threshold should this route use right now?" without reaching into the
// recorder or restating the policy.
//
// A Learner holds no mutable state of its own; all concurrency safety comes from
// the Recorder, which is safe for concurrent use. A Learner is therefore safe to
// share across goroutines.
type Learner struct {
	rec        *Recorder
	target     float64
	minSupport int
}

// NewLearner binds a Recorder to a precision target and minimum support. The
// policy is captured once here so every Threshold call applies the same bar; to
// change the bar, construct a new Learner. rec must be non-nil for Threshold to
// return useful results — it is the source of the labelled samples.
func NewLearner(rec *Recorder, target float64, minSupport int) *Learner {
	return &Learner{rec: rec, target: target, minSupport: minSupport}
}

// Threshold returns the learned cutoff for one route, computed from that route's
// current rolling shadow sample under the Learner's target and support policy.
// It is exactly LearnThreshold(rec.Samples(route), target, minSupport): the
// recorder supplies the evidence and LearnThreshold supplies the decision, so
// the fail-safe semantics (ok == false / threshold 1.0 when nothing qualifies)
// carry through unchanged.
func (l *Learner) Threshold(route Route) (float64, bool) {
	return LearnThreshold(l.rec.Samples(route), l.target, l.minSupport)
}
