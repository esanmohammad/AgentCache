package shadow

import (
	"math/rand"
	"reflect"
	"testing"

	"agentcache/internal/cache"
)

// thrRealizedRate recomputes, independently of the learner's internals, the
// match-rate over the set {s.Similarity >= threshold}. The acceptance criterion
// is only meaningful if we verify the learned cutoff against the data with a
// second, simple implementation rather than trusting the function under test.
func thrRealizedRate(samples []Sample, threshold float64) (rate float64, n int) {
	matched := 0
	for _, s := range samples {
		if s.Similarity >= threshold {
			n++
			if s.Match {
				matched++
			}
		}
	}
	if n == 0 {
		return 0, 0
	}
	return float64(matched) / float64(n), n
}

// thrStep builds a clean step-function dataset: every sample below the cliff is
// a mismatch and every sample at or above it is a match, with `each` samples at
// each distinct similarity point. This is the canonical shape a real route would
// produce once similarity actually predicts correctness, and it lets us assert
// the learner finds a cutoff at or below the cliff.
func thrStep(cliff float64, lows, highs []float64, each int) []Sample {
	out := make([]Sample, 0, (len(lows)+len(highs))*each)
	for _, sim := range lows {
		for i := 0; i < each; i++ {
			out = append(out, Sample{Similarity: sim, Match: sim >= cliff})
		}
	}
	for _, sim := range highs {
		for i := 0; i < each; i++ {
			out = append(out, Sample{Similarity: sim, Match: sim >= cliff})
		}
	}
	return out
}

// TestLearnThresholdMilestoneAcceptance is the M6 milestone AC: a step dataset
// with a clean cliff at 0.9 (everything below mismatches, everything at/above
// matches) and ample support on both sides must yield a learned threshold no
// higher than the cliff whose realized match-rate clears the 99.5% precision
// target — i.e. "learned threshold yields >99.5% match".
func TestLearnThresholdMilestoneAcceptance(t *testing.T) {
	t.Parallel()
	const (
		thrCliff   = 0.9
		thrTarget  = 0.995
		thrSupport = 50
	)
	thrLows := []float64{0.50, 0.70, 0.85, 0.89}
	thrHighs := []float64{0.90, 0.93, 0.97, 1.00}
	samples := thrStep(thrCliff, thrLows, thrHighs, 40) // 40 per point: plenty either side

	got, ok := LearnThreshold(samples, thrTarget, thrSupport)
	if !ok {
		t.Fatalf("expected a learnable threshold on a clean cliff dataset, got ok=false")
	}
	if got > thrCliff {
		t.Fatalf("threshold %v exceeds the cliff %v; should cover at least everything at/above the cliff", got, thrCliff)
	}
	rate, n := thrRealizedRate(samples, got)
	if n < thrSupport {
		t.Fatalf("realized support %d below minSupport %d", n, thrSupport)
	}
	if rate < thrTarget {
		t.Fatalf("realized match-rate %v below target %v at threshold %v (n=%d)", rate, thrTarget, got, n)
	}
}

// TestLearnThresholdMinSupportRejectsTinyTail ensures a small, perfectly-matching
// high-similarity tail (support below minSupport) is never selected: the learner
// must either fall to a lower cutoff that actually has support, or refuse. Here
// the only clean region is too small, and the lower region is contaminated, so
// the learner must refuse.
func TestLearnThresholdMinSupportRejectsTinyTail(t *testing.T) {
	t.Parallel()
	const thrSupport = 20
	var samples []Sample
	// A tiny perfect tail at 0.99: only 3 samples, below minSupport=20.
	for i := 0; i < 3; i++ {
		samples = append(samples, Sample{Similarity: 0.99, Match: true})
	}
	// A large but contaminated body in [0.80,0.95): mostly mismatches, so no
	// supported cutoff at or below the tail clears a high target.
	for i := 0; i < 100; i++ {
		samples = append(samples, Sample{Similarity: 0.80 + 0.0001*float64(i), Match: i%4 == 0})
	}

	got, ok := LearnThreshold(samples, 0.995, thrSupport)
	if ok {
		// If it did claim ok, it must NOT have picked the tiny tail's region,
		// and the realized rate must genuinely clear the target with support.
		if got >= 0.99 {
			t.Fatalf("learner picked the under-supported tail at %v despite minSupport=%d", got, thrSupport)
		}
		rate, n := thrRealizedRate(samples, got)
		if n < thrSupport || rate < 0.995 {
			t.Fatalf("claimed ok at %v but realized rate=%v n=%d violates target/support", got, rate, n)
		}
		return
	}
	// The expected outcome for this contaminated dataset: refuse, sentinel 1.0.
	if got != 1.0 {
		t.Fatalf("on no-qualify expected threshold 1.0, got %v", got)
	}
}

// TestLearnThresholdMinSupportPicksLowerQualifying covers the OTHER admissible
// minSupport outcome: a tiny clean tail is ignored but a lower, well-supported
// cutoff is still perfectly clean, so the learner should pick that lower cutoff
// rather than refusing.
func TestLearnThresholdMinSupportPicksLowerQualifying(t *testing.T) {
	t.Parallel()
	const thrSupport = 20
	var samples []Sample
	// Tiny clean tail at 0.99 (3 samples, under support on its own).
	for i := 0; i < 3; i++ {
		samples = append(samples, Sample{Similarity: 0.99, Match: true})
	}
	// A large clean region at 0.95 (50 samples, all matching): together with the
	// tail, the set {>=0.95} has 53 samples, all matches.
	for i := 0; i < 50; i++ {
		samples = append(samples, Sample{Similarity: 0.95, Match: true})
	}
	// Contaminated low region so cutoffs below 0.95 fail the target.
	for i := 0; i < 40; i++ {
		samples = append(samples, Sample{Similarity: 0.60, Match: i%2 == 0})
	}

	got, ok := LearnThreshold(samples, 0.995, thrSupport)
	if !ok {
		t.Fatalf("expected a supported lower cutoff to qualify, got ok=false")
	}
	if got != 0.95 {
		t.Fatalf("expected the lower well-supported clean cutoff 0.95, got %v", got)
	}
	rate, n := thrRealizedRate(samples, got)
	if n < thrSupport || rate < 0.995 {
		t.Fatalf("realized rate=%v n=%d at %v violates target/support", rate, n, got)
	}
}

// TestLearnThresholdNoQualify: when even the strictest cutoff (the single
// highest similarity, smallest set) cannot reach the target with support, the
// learner must return the fail-safe (1.0, false).
func TestLearnThresholdNoQualify(t *testing.T) {
	t.Parallel()
	var samples []Sample
	// Uniformly poor: ~50% match everywhere, so no cutoff clears 0.995.
	for i := 0; i < 60; i++ {
		samples = append(samples, Sample{Similarity: 0.50 + 0.001*float64(i), Match: i%2 == 0})
	}
	got, ok := LearnThreshold(samples, 0.995, 5)
	if ok {
		t.Fatalf("expected ok=false on uniformly poor data, got threshold %v", got)
	}
	if got != 1.0 {
		t.Fatalf("expected sentinel threshold 1.0 on no-qualify, got %v", got)
	}
}

// TestLearnThresholdTargetZeroPicksLowestSupported: with target<=0 every set
// trivially meets precision, so the learner returns the lowest cutoff that still
// has minSupport — i.e. maximal coverage gated only by evidence.
func TestLearnThresholdTargetZeroPicksLowestSupported(t *testing.T) {
	t.Parallel()
	const thrSupport = 10
	var samples []Sample
	// Distinct similarities 0.10 .. 0.50; with support 10, the lowest cutoff
	// whose {>= c} set has >=10 elements is the relevant boundary. All similarity
	// points have 5 samples each, 5 points -> 25 total. {>=0.10}=25, {>=0.20}=20,
	// {>=0.30}=15, {>=0.40}=10, {>=0.50}=5. So the lowest supported cutoff is
	// 0.10 (the full set, n=25 >= 10).
	points := []float64{0.10, 0.20, 0.30, 0.40, 0.50}
	for _, p := range points {
		for i := 0; i < 5; i++ {
			samples = append(samples, Sample{Similarity: p, Match: i == 0}) // mostly mismatch on purpose
		}
	}
	got, ok := LearnThreshold(samples, 0, thrSupport)
	if !ok {
		t.Fatalf("target<=0 with a supported full set should qualify, got ok=false")
	}
	if got != 0.10 {
		t.Fatalf("target<=0 should pick the lowest supported cutoff 0.10, got %v", got)
	}

	// And when even the full set lacks support, target<=0 must still refuse.
	tiny := []Sample{{Similarity: 0.3, Match: false}, {Similarity: 0.4, Match: true}}
	g2, ok2 := LearnThreshold(tiny, 0, 5)
	if ok2 || g2 != 1.0 {
		t.Fatalf("target<=0 with under-supported full set must return (1.0,false), got (%v,%v)", g2, ok2)
	}
}

// TestLearnThresholdOrderIndependence: the function is pure and deterministic,
// so any permutation of the same samples must yield identical output, and the
// input slice must never be mutated.
func TestLearnThresholdOrderIndependence(t *testing.T) {
	t.Parallel()
	base := thrStep(0.9, []float64{0.5, 0.7, 0.88}, []float64{0.9, 0.95, 1.0}, 15)

	// Snapshot to detect mutation of the caller's slice.
	thrSnapshot := make([]Sample, len(base))
	copy(thrSnapshot, base)

	wantThr, wantOK := LearnThreshold(base, 0.995, 10)

	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 20; trial++ {
		shuffled := make([]Sample, len(base))
		copy(shuffled, base)
		rng.Shuffle(len(shuffled), func(i, j int) { shuffled[i], shuffled[j] = shuffled[j], shuffled[i] })
		gotThr, gotOK := LearnThreshold(shuffled, 0.995, 10)
		if gotThr != wantThr || gotOK != wantOK {
			t.Fatalf("order dependence: trial %d gave (%v,%v), want (%v,%v)", trial, gotThr, gotOK, wantThr, wantOK)
		}
	}

	if !reflect.DeepEqual(base, thrSnapshot) {
		t.Fatalf("LearnThreshold mutated its input slice")
	}
}

// TestLearnThresholdMinSupportNormalized verifies minSupport<=0 is treated as 1:
// a single matching sample at some similarity is then enough to learn a cutoff.
func TestLearnThresholdMinSupportNormalized(t *testing.T) {
	t.Parallel()
	samples := []Sample{
		{Similarity: 0.3, Match: false},
		{Similarity: 0.95, Match: true},
	}
	// With minSupport normalized to 1 and target 0.995, the cutoff 0.95 isolates
	// the single matching sample (n=1, rate=1.0) and qualifies.
	got, ok := LearnThreshold(samples, 0.995, 0)
	if !ok || got != 0.95 {
		t.Fatalf("minSupport<=0 should behave as 1; expected (0.95,true), got (%v,%v)", got, ok)
	}
	// Negative support behaves identically.
	g2, ok2 := LearnThreshold(samples, 0.995, -7)
	if !ok2 || g2 != 0.95 {
		t.Fatalf("negative minSupport should behave as 1; expected (0.95,true), got (%v,%v)", g2, ok2)
	}
}

// TestLearnThresholdEmpty covers the degenerate empty-sample input: no evidence
// means the fail-safe sentinel.
func TestLearnThresholdEmpty(t *testing.T) {
	t.Parallel()
	got, ok := LearnThreshold(nil, 0.9, 1)
	if ok || got != 1.0 {
		t.Fatalf("empty samples must return (1.0,false), got (%v,%v)", got, ok)
	}
}

// TestLearnerThresholdDelegates checks the Learner facade forwards a route's
// recorded samples to LearnThreshold under the configured policy, producing the
// same answer as calling LearnThreshold on those samples directly.
func TestLearnerThresholdDelegates(t *testing.T) {
	t.Parallel()
	rec := NewRecorder(1000, nil)
	route := Route{Path: cache.PathSemantic, Provider: "anthropic", Model: "opus", Tenant: "t1"}

	feed := thrStep(0.9, []float64{0.5, 0.7, 0.88}, []float64{0.9, 0.95, 1.0}, 12)
	for _, s := range feed {
		rec.Add(Record{Route: route, Similarity: s.Similarity, Match: s.Match})
	}

	l := NewLearner(rec, 0.995, 10)
	gotThr, gotOK := l.Threshold(route)

	// The facade must equal LearnThreshold over exactly the recorder's snapshot.
	wantThr, wantOK := LearnThreshold(rec.Samples(route), 0.995, 10)
	if gotThr != wantThr || gotOK != wantOK {
		t.Fatalf("Learner.Threshold=(%v,%v) disagrees with LearnThreshold over samples=(%v,%v)", gotThr, gotOK, wantThr, wantOK)
	}
	if !gotOK || gotThr > 0.9 {
		t.Fatalf("expected a learned cutoff <= 0.9 from clean recorded data, got (%v,%v)", gotThr, gotOK)
	}

	// An unseen route has no samples, so the facade must fail safe.
	other := Route{Path: cache.PathTool, Provider: "openai-chat", Model: "x", Tenant: "t2"}
	oThr, oOK := l.Threshold(other)
	if oOK || oThr != 1.0 {
		t.Fatalf("unseen route should fail safe (1.0,false), got (%v,%v)", oThr, oOK)
	}
}
