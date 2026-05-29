package shadow

import (
	"testing"
	"time"

	"agentcache/internal/cache"
)

// ttlMin and ttlMax are the canonical TTL band reused across the table tests so
// the expectations below read against a single, obvious pair (1m..1h).
const (
	ttlMin = time.Minute
	ttlMax = time.Hour
)

// ttlApproxEqual reports whether got is within tol of want. We compare durations
// with a tolerance because the inverse-scaling math in ProjectTTL involves a
// float multiply/divide whose result is not bit-exact against a hand-computed
// expectation.
func ttlApproxEqual(got, want, tol time.Duration) bool {
	d := got - want
	if d < 0 {
		d = -d
	}
	return d <= tol
}

func TestProjectTTLBudgetBands(t *testing.T) {
	const budget = 0.02 // 2% projected false-positive budget.

	cases := []struct {
		name      string
		matchRate float64
		budget    float64
		// check is given the returned ttl and validates it; using a closure lets
		// each row express either an exact or an approximate expectation.
		check func(t *testing.T, got time.Duration)
	}{
		{
			name:      "perfect match yields ceiling",
			matchRate: 1,
			budget:    budget,
			check: func(t *testing.T, got time.Duration) {
				if got != ttlMax {
					t.Fatalf("matchRate==1: got %v, want max %v", got, ttlMax)
				}
			},
		},
		{
			name: "projectedFP exactly at budget yields ceiling",
			// projectedFP == budget at the boundary => full ceiling. Note that
			// 1-budget does not round-trip exactly: 1-0.02 yields projectedFP
			// 0.020000000000000018, a few ULPs above budget, so this row also
			// guards the boundary slack inside ProjectTTL: a strict <= comparison
			// here would (wrongly) fall into the scaling branch and shave a
			// nanosecond off the ceiling.
			matchRate: 1 - budget,
			budget:    budget,
			check: func(t *testing.T, got time.Duration) {
				if got != ttlMax {
					t.Fatalf("projectedFP==budget: got %v, want max %v", got, ttlMax)
				}
			},
		},
		{
			name: "projectedFP at twice budget yields about half ceiling",
			// projectedFP == 2*budget => ttl ~= max/2, and strictly inside the band.
			matchRate: 1 - 2*budget,
			budget:    budget,
			check: func(t *testing.T, got time.Duration) {
				wantHalf := ttlMax / 2
				// One second of tolerance is generous relative to a 30-minute
				// target yet tight enough to catch a wrong formula.
				if !ttlApproxEqual(got, wantHalf, time.Second) {
					t.Fatalf("projectedFP==2*budget: got %v, want ~%v", got, wantHalf)
				}
				if got <= ttlMin || got >= ttlMax {
					t.Fatalf("projectedFP==2*budget: got %v, want strictly within (%v,%v)", got, ttlMin, ttlMax)
				}
			},
		},
		{
			name:      "projectedFP near one yields a tiny TTL inside the band",
			matchRate: 0.001, // projectedFP ~= 0.999, far over a 2% budget.
			budget:    budget,
			check: func(t *testing.T, got time.Duration) {
				// With this band the inverse-scaled value (~hi*budget ≈ 72s) is
				// still above the floor, so it is not clamped; it must be tiny
				// relative to the ceiling yet remain a valid, positive, in-band
				// duration. This proves the scaling branch actually ran (rather
				// than a clamp masking a wrong formula).
				if got < ttlMin || got > ttlMax {
					t.Fatalf("projectedFP near 1: got %v, want within [%v,%v]", got, ttlMin, ttlMax)
				}
				if got > ttlMax/10 {
					t.Fatalf("projectedFP near 1: got %v, want a tiny fraction of max %v", got, ttlMax)
				}
			},
		},
		{
			name:      "zero budget collapses to floor",
			matchRate: 1, // even a perfect rate cannot lift a zero-tolerance route.
			budget:    0,
			check: func(t *testing.T, got time.Duration) {
				if got != ttlMin {
					t.Fatalf("budget<=0: got %v, want min %v", got, ttlMin)
				}
			},
		},
		{
			name:      "negative budget collapses to floor",
			matchRate: 1,
			budget:    -0.5,
			check: func(t *testing.T, got time.Duration) {
				if got != ttlMin {
					t.Fatalf("budget<0: got %v, want min %v", got, ttlMin)
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ProjectTTL(ttlMin, ttlMax, tc.matchRate, tc.budget)
			if got < 0 {
				t.Fatalf("ProjectTTL returned a negative duration %v", got)
			}
			tc.check(t, got)
		})
	}
}

// TestProjectTTLMonotoneInBand asserts the milestone's defining property
// (PLAN.md §10): TTL is longest when the route matches reliably and never grows
// as the projected false-positive rate rises. We sweep matchRate from 1 down to
// 0 and require (a) every result stays inside the band and (b) the sequence is
// monotonically non-increasing. A point-wise table can pass even with a sign
// flip or a non-monotone formula; this property test is what actually proves the
// "longer when reliable, shorter as FP climbs" contract.
func TestProjectTTLMonotoneInBand(t *testing.T) {
	const budget = 0.02
	const steps = 1000
	prev := time.Duration(-1)
	for i := 0; i <= steps; i++ {
		mr := 1.0 - float64(i)/float64(steps) // 1.0 -> 0.0
		got := ProjectTTL(ttlMin, ttlMax, mr, budget)
		if got < ttlMin || got > ttlMax {
			t.Fatalf("matchRate=%.4f: got %v out of band [%v,%v]", mr, got, ttlMin, ttlMax)
		}
		if prev >= 0 && got > prev {
			t.Fatalf("non-monotonic: matchRate=%.4f produced %v, larger than the previous (higher-matchRate) %v", mr, got, prev)
		}
		prev = got
	}
	// Sanity: the sweep must actually traverse a wide span of the band, not sit
	// pinned at one end, or the monotonicity check above would be vacuous. The
	// top end is the ceiling (perfect match); the bottom end is the smallest
	// value the over-budget scaling reaches here, hi*budget == 1h*0.02 == 72s
	// (still above the 1m floor, so it is the scaled value, not a clamp). We
	// require the top to strictly exceed the bottom so the monotone sequence is
	// proven to descend, not stay flat.
	hiEnd := ProjectTTL(ttlMin, ttlMax, 1.0, budget)
	if hiEnd != ttlMax {
		t.Fatalf("sweep top: got %v, want ceiling %v", hiEnd, ttlMax)
	}
	loEnd := ProjectTTL(ttlMin, ttlMax, 0.0, budget)
	wantLoEnd := time.Duration(float64(ttlMax) * budget) // 72s.
	if !ttlApproxEqual(loEnd, wantLoEnd, time.Second) {
		t.Fatalf("sweep bottom: got %v, want ~%v (hi*budget)", loEnd, wantLoEnd)
	}
	if loEnd >= hiEnd {
		t.Fatalf("sweep did not descend: bottom %v >= top %v", loEnd, hiEnd)
	}
}

// TestProjectTTLClampsToFloor verifies the floor clamp on the over-budget
// scaling branch: with a high floor relative to the budget the inverse-scaled
// value falls below the floor and must be lifted back up to it, never below.
func TestProjectTTLClampsToFloor(t *testing.T) {
	// hi*budget/projectedFP at projectedFP==1 is hi*budget = 1h*0.02 = 72s, which
	// is below this 5-minute floor, so the result must clamp to the floor.
	lo := 5 * time.Minute
	got := ProjectTTL(lo, ttlMax, 0.0, 0.02) // projectedFP == 1.
	if got != lo {
		t.Fatalf("expected clamp to floor %v, got %v", lo, got)
	}
}

// TestProjectTTLMisconfiguredBand verifies that swapping min and max (a likely
// config mistake) is corrected defensively: the result must still land within
// the band [min(min,max), max(min,max)] and must equal the larger value when the
// route is well within budget.
func TestProjectTTLMisconfiguredBand(t *testing.T) {
	// Note the inverted argument order: max passed as min and vice versa.
	got := ProjectTTL(ttlMax, ttlMin, 1.0, 0.02)
	if got < ttlMin || got > ttlMax {
		t.Fatalf("misconfigured band: got %v, want within [%v,%v]", got, ttlMin, ttlMax)
	}
	if got != ttlMax {
		t.Fatalf("misconfigured band with perfect match: got %v, want %v", got, ttlMax)
	}

	// Zero budget under an inverted band must still clamp to the true floor.
	gotFloor := ProjectTTL(ttlMax, ttlMin, 1.0, 0)
	if gotFloor != ttlMin {
		t.Fatalf("misconfigured band zero budget: got %v, want floor %v", gotFloor, ttlMin)
	}

	// Over-budget under an inverted band must still scale relative to the true
	// ceiling and land strictly inside the corrected band, proving the swap is
	// applied before (not after) the scaling math.
	gotMid := ProjectTTL(ttlMax, ttlMin, 1-2*0.02, 0.02)
	if !ttlApproxEqual(gotMid, ttlMax/2, time.Second) {
		t.Fatalf("misconfigured band over budget: got %v, want ~%v", gotMid, ttlMax/2)
	}
	if gotMid <= ttlMin || gotMid >= ttlMax {
		t.Fatalf("misconfigured band over budget: got %v, want strictly within (%v,%v)", gotMid, ttlMin, ttlMax)
	}
}

// ttlRoute is a fixed route used by the controller tests; its contents are
// irrelevant beyond being a stable, comparable map key for the Recorder.
var ttlRoute = Route{Path: cache.PathSemantic, Provider: "anthropic", Model: "opus-4-8", Tenant: "acme"}

// ttlAddSamples feeds the Recorder n records for ttlRoute, of which matches are
// matches and the rest misses. Similarity is set to 1 because the TTL logic only
// reads the match label, not the similarity.
func ttlAddSamples(rec *Recorder, matches, misses int) {
	for i := 0; i < matches; i++ {
		rec.Add(Record{Route: ttlRoute, Similarity: 1, Match: true})
	}
	for i := 0; i < misses; i++ {
		rec.Add(Record{Route: ttlRoute, Similarity: 1, Match: false})
	}
}

func TestTTLControllerInsufficientSupportReturnsBase(t *testing.T) {
	rec := NewRecorder(500, nil)
	c := NewTTLController(rec, ttlMin, ttlMax, 0.02, 10)

	base := 7 * time.Minute

	// No samples at all: must return base verbatim.
	if got := c.TTL(ttlRoute, base); got != base {
		t.Fatalf("no samples: got %v, want base %v", got, base)
	}

	// Below the support floor (9 < 10): still base, even though the rate would be
	// perfect and would otherwise lift the TTL to max.
	ttlAddSamples(rec, 9, 0)
	if got := c.TTL(ttlRoute, base); got != base {
		t.Fatalf("9 samples (<10): got %v, want base %v", got, base)
	}
}

func TestTTLControllerSufficientSupportProjects(t *testing.T) {
	rec := NewRecorder(500, nil)
	const budget = 0.02
	c := NewTTLController(rec, ttlMin, ttlMax, budget, 10)

	base := 7 * time.Minute

	// Exactly minSupport perfect matches: support is met and the perfect rate
	// must drive the TTL to the ceiling, ignoring base.
	ttlAddSamples(rec, 10, 0)
	rate, n := rec.MatchRate(ttlRoute)
	if n != 10 {
		t.Fatalf("setup: expected 10 samples, got %d", n)
	}
	got := c.TTL(ttlRoute, base)
	want := ProjectTTL(ttlMin, ttlMax, rate, budget)
	if got != want {
		t.Fatalf("support met: got %v, want ProjectTTL-consistent %v", got, want)
	}
	if got != ttlMax {
		t.Fatalf("support met with perfect rate: got %v, want max %v", got, ttlMax)
	}
}

func TestTTLControllerProjectsDegradedRate(t *testing.T) {
	rec := NewRecorder(500, nil)
	const budget = 0.05 // 5% budget.
	c := NewTTLController(rec, ttlMin, ttlMax, budget, 1)

	base := 7 * time.Minute

	// 90 matches / 100 => match-rate 0.9 => projectedFP 0.1 == 2*budget => the
	// controller must report ~max/2, consistent with ProjectTTL, and the result
	// must differ from base to prove the projection actually ran.
	ttlAddSamples(rec, 90, 10)
	rate, n := rec.MatchRate(ttlRoute)
	if n != 100 {
		t.Fatalf("setup: expected 100 samples, got %d", n)
	}
	got := c.TTL(ttlRoute, base)
	want := ProjectTTL(ttlMin, ttlMax, rate, budget)
	if got != want {
		t.Fatalf("degraded rate: got %v, want ProjectTTL-consistent %v", got, want)
	}
	if !ttlApproxEqual(got, ttlMax/2, time.Second) {
		t.Fatalf("degraded rate: got %v, want ~%v", got, ttlMax/2)
	}
	if got == base {
		t.Fatalf("degraded rate: controller returned base %v instead of projecting", base)
	}
}

// TestTTLControllerNonPositiveSupportTreatedAsOne checks that a misconfigured
// minSupport<=0 behaves as 1, so a single sample is enough to start projecting.
func TestTTLControllerNonPositiveSupportTreatedAsOne(t *testing.T) {
	rec := NewRecorder(500, nil)
	c := NewTTLController(rec, ttlMin, ttlMax, 0.02, 0)

	base := 7 * time.Minute
	if got := c.TTL(ttlRoute, base); got != base {
		t.Fatalf("zero samples with support<=0: got %v, want base %v", got, base)
	}

	ttlAddSamples(rec, 1, 0)
	if got := c.TTL(ttlRoute, base); got != ttlMax {
		t.Fatalf("one sample with support<=0: got %v, want max %v", got, ttlMax)
	}
}
