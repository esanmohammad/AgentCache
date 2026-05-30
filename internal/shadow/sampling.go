package shadow

import (
	"sync"
	"time"

	"agentcache/internal/provider"
)

// CostEstimator estimates the USD a model call costs (M20). It is satisfied by
// *cost.Engine (SavedUSD reports the gross price of a call's token usage), so the
// shadow layer can bound the billable live-sampling spend without importing the
// cost package. <=0 from an unknown model is treated as free.
type CostEstimator interface {
	SavedUSD(model string, u provider.Usage) float64
}

// samplingGovernor caps the permanent live shadow sampling (the billable upstream
// re-calls that feed drift detection): a per-route token bucket bounds how often
// any one route is sampled, and a global rolling USD/min budget bounds total
// spend. Either limit <=0 is unlimited. The USD ceiling is SOFT: allow() checks
// the running spend plus the *estimated* cost before each sample, and the actual
// cost is recorded after the call, so a burst of concurrent samples can overshoot
// slightly — acceptable for a cost guardrail.
//
// Safe for concurrent use.
type samplingGovernor struct {
	mu     sync.Mutex
	now    func() time.Time
	window time.Duration // rolling USD window AND the route-bucket window (1 min)

	routePerMin  float64
	usdPerMin    float64
	routeBuckets map[Route]*sampleBucket

	spend    []spendEntry // (time, usd) entries within the last window, oldest first
	spendSum float64
}

type sampleBucket struct {
	tokens float64
	last   time.Time
}

type spendEntry struct {
	at  time.Time
	usd float64
}

// newSamplingGovernor builds a governor, or returns nil when both limits are
// unlimited (the caller treats nil as "no governor — probabilistic sampling
// only", preserving today's default behavior).
func newSamplingGovernor(routePerMin int, usdPerMin float64) *samplingGovernor {
	if routePerMin <= 0 && usdPerMin <= 0 {
		return nil
	}
	return &samplingGovernor{
		now:          time.Now,
		window:       time.Minute,
		routePerMin:  float64(routePerMin),
		usdPerMin:    usdPerMin,
		routeBuckets: make(map[Route]*sampleBucket),
	}
}

// allow reports whether a sample for route (estimated to cost estUSD) is within
// both the global USD/min budget and the per-route rate, consuming a route token
// when it is. The USD budget is checked first (the cheaper, global gate) so a
// route token is not spent on a sample the budget would reject.
func (g *samplingGovernor) allow(route Route, estUSD float64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	now := g.now()
	if g.usdPerMin > 0 {
		g.evict(now)
		if g.spendSum+estUSD > g.usdPerMin {
			return false
		}
	}
	if g.routePerMin > 0 {
		b := g.routeBuckets[route]
		if b == nil {
			// First sample for this route: a full bucket minus this token.
			g.routeBuckets[route] = &sampleBucket{tokens: g.routePerMin - 1, last: now}
			return true
		}
		rate := g.routePerMin / g.window.Seconds()
		b.tokens += now.Sub(b.last).Seconds() * rate
		if b.tokens > g.routePerMin {
			b.tokens = g.routePerMin
		}
		b.last = now
		if b.tokens < 1 {
			return false
		}
		b.tokens--
	}
	return true
}

// recordSpend records the ACTUAL USD a completed sample cost into the rolling
// window (called after the upstream re-fetch).
func (g *samplingGovernor) recordSpend(usd float64) {
	if usd <= 0 {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	now := g.now()
	g.evict(now)
	g.spend = append(g.spend, spendEntry{at: now, usd: usd})
	g.spendSum += usd
}

// evict drops spend entries older than the rolling window, keeping spendSum and
// the slice bounded. Entries are appended in time order, so the oldest are at the
// front. Caller holds g.mu.
func (g *samplingGovernor) evict(now time.Time) {
	cut := now.Add(-g.window)
	i := 0
	for i < len(g.spend) && g.spend[i].at.Before(cut) {
		g.spendSum -= g.spend[i].usd
		i++
	}
	if i > 0 {
		g.spend = g.spend[i:]
	}
	if g.spendSum < 0 {
		g.spendSum = 0 // guard float drift
	}
}
