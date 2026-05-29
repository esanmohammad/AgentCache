package shadow

import "time"

// ProjectTTL sizes a cache time-to-live so that the projected false-positive
// exposure of serving cached answers on a route stays inside a budget (PLAN.md
// §10 "Adaptive TTL"). The intuition: every cached entry that lives for a TTL
// is a window during which a stale-or-wrong answer can be served. If the route
// matches the real upstream reliably (high match-rate) we can afford a long TTL;
// as the projected false-positive rate climbs we shorten the TTL so the
// *absolute* amount of bad-answer exposure (rate × time) stays roughly constant
// and under fpBudget.
//
// Parameters:
//   - min, max: the TTL band. We treat the smaller of the two as the floor and
//     the larger as the ceiling so a misconfigured min>max never produces a
//     nonsensical (inverted or negative) result.
//   - matchRate: the route's observed shadow match-rate in [0,1]; values outside
//     the range are tolerated because projectedFP is clamped below.
//   - fpBudget: the tolerable projected false-positive exposure, as a fraction.
//     fpBudget<=0 means zero tolerance and yields the shortest TTL.
//
// The returned duration is always within [min(min,max), max(min,max)] and is
// never negative.
func ProjectTTL(min, max time.Duration, matchRate, fpBudget float64) time.Duration {
	// Establish the band defensively so callers cannot invert the result by
	// swapping min and max in their config.
	lo, hi := min, max
	if lo > hi {
		lo, hi = hi, lo
	}

	// Projected false-positive rate is the complement of the match-rate, clamped
	// into [0,1]: a match-rate outside [0,1] (e.g. from a degenerate window)
	// must not push projectedFP negative or above 1.
	projectedFP := 1 - matchRate
	if projectedFP < 0 {
		projectedFP = 0
	}
	if projectedFP > 1 {
		projectedFP = 1
	}

	// Zero (or negative) tolerance: never extend beyond the floor.
	if fpBudget <= 0 {
		return lo
	}

	// Comfortably within budget (including the boundary equality): we can afford
	// the full ceiling TTL. We compare with a tiny relative slack because
	// projectedFP is computed as 1-matchRate and matchRate is itself a float
	// quotient (matches/n); at the exact boundary that arithmetic can land a
	// few ULPs above fpBudget (e.g. 1-0.02 yields projectedFP=0.020000000000000018,
	// which is strictly > 0.02) and would otherwise drop a should-be-ceiling route
	// into the scaling branch and shave a sub-second sliver off hi. The slack is
	// far smaller than any meaningful gap to 2×fpBudget, so it never spuriously
	// promotes an actually-over-budget route to the ceiling.
	if projectedFP <= fpBudget*(1+1e-9) {
		return hi
	}

	// Over budget: scale the ceiling down inversely with how far projectedFP has
	// overshot the budget, so that projectedFP×TTL ≈ fpBudget×hi stays constant.
	// projectedFP==fpBudget -> hi; 2×fpBudget -> hi/2; ->1 -> tiny (then clamped
	// up to the floor). projectedFP is strictly > fpBudget > 0 here, so the
	// division is well defined and positive.
	ttl := time.Duration(float64(hi) * fpBudget / projectedFP)
	if ttl < lo {
		ttl = lo
	}
	if ttl > hi {
		ttl = hi
	}
	return ttl
}

// TTLController derives a route's TTL from its live shadow match-rate so that
// the configured base TTL is only overridden once there is enough evidence to
// trust the rate. It reads the rolling match-rate from a Recorder and feeds it
// through ProjectTTL; until a route has accumulated at least minSupport samples
// it returns the caller's base TTL unchanged, because a TTL inferred from one or
// two observations would be noise, not signal.
//
// A TTLController holds no mutable state of its own and is safe for concurrent
// use as long as the underlying Recorder is (which it is per its contract).
type TTLController struct {
	rec        *Recorder
	min        time.Duration
	max        time.Duration
	fpBudget   float64
	minSupport int
}

// NewTTLController constructs a controller bound to rec. The min/max band,
// fpBudget and minSupport mirror the ProjectTTL parameters; minSupport is the
// number of samples a route must have before its measured match-rate is allowed
// to drive the TTL (a non-positive minSupport is treated as 1 at evaluation
// time, so a single sample suffices).
func NewTTLController(rec *Recorder, min, max time.Duration, fpBudget float64, minSupport int) *TTLController {
	return &TTLController{
		rec:        rec,
		min:        min,
		max:        max,
		fpBudget:   fpBudget,
		minSupport: minSupport,
	}
}

// TTL returns the TTL to use for route, falling back to base when the route has
// insufficient evidence. With at least minSupport samples it returns
// ProjectTTL(min, max, matchRate, fpBudget); otherwise it returns base
// untouched so a freshly-seen route keeps its configured default rather than
// being sized off a noisy early match-rate.
func (c *TTLController) TTL(route Route, base time.Duration) time.Duration {
	support := c.minSupport
	if support <= 0 {
		support = 1
	}
	rate, n := c.rec.MatchRate(route)
	if n < support {
		return base
	}
	return ProjectTTL(c.min, c.max, rate, c.fpBudget)
}
