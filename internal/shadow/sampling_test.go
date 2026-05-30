package shadow

import (
	"io"
	"log/slog"
	"testing"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

func semRoute(tenant string) Route {
	return Route{Path: cache.PathSemantic, Provider: "anthropic", Model: "claude-3", Tenant: tenant}
}

// TestGovernorNilWhenUnlimited: both limits <=0 => no governor (probabilistic
// sampling only, the pre-M20 default).
func TestGovernorNilWhenUnlimited(t *testing.T) {
	if g := newSamplingGovernor(0, 0); g != nil {
		t.Error("both limits 0 must yield a nil governor")
	}
	if g := newSamplingGovernor(5, 0); g == nil {
		t.Error("a route cap must yield a governor")
	}
	if g := newSamplingGovernor(0, 1.5); g == nil {
		t.Error("a USD cap must yield a governor")
	}
}

// TestGovernorRouteCapAndIsolation: the per-route token bucket caps samples per
// route, and routes (including different tenants) are independent.
func TestGovernorRouteCapAndIsolation(t *testing.T) {
	g := newSamplingGovernor(2, 0) // 2 samples/min/route, no USD cap
	now := time.Unix(1000, 0)
	g.now = func() time.Time { return now }

	a := semRoute("acme")
	if !g.allow(a, 0) || !g.allow(a, 0) {
		t.Fatal("first two samples for route A should be allowed")
	}
	if g.allow(a, 0) {
		t.Fatal("third sample for route A must be denied (route bucket empty)")
	}
	// A different tenant's route is independent (isolation).
	if !g.allow(semRoute("other"), 0) {
		t.Fatal("a different route/tenant must have its own sample budget")
	}
	// Half a window later, one token refilled (2/min => 1 per 30s).
	now = now.Add(30 * time.Second)
	if !g.allow(a, 0) {
		t.Fatal("a token should have refilled after half a window")
	}
	if g.allow(a, 0) {
		t.Fatal("only one token should have refilled")
	}
}

// TestGovernorUSDCeiling: the global rolling USD/min budget blocks a sample whose
// estimated cost would exceed it, and the budget frees as the window rolls.
func TestGovernorUSDCeiling(t *testing.T) {
	g := newSamplingGovernor(0, 1.0) // $1/min global, no route cap
	now := time.Unix(1000, 0)
	g.now = func() time.Time { return now }
	r := semRoute("acme")

	if !g.allow(r, 0.6) {
		t.Fatal("0.6 <= 1.0 budget, should allow")
	}
	g.recordSpend(0.6)
	if g.allow(r, 0.6) {
		t.Fatal("0.6 + recorded 0.6 = 1.2 > 1.0 budget, must deny")
	}
	// A cheap sample still fits under the remaining 0.4.
	if !g.allow(r, 0.3) {
		t.Fatal("0.6 + 0.3 = 0.9 <= 1.0, should allow")
	}
	g.recordSpend(0.3)
	// Roll the window forward: prior spend ages out, budget frees.
	now = now.Add(61 * time.Second)
	if !g.allow(r, 0.9) {
		t.Fatal("after the window rolls, the budget should free up")
	}
}

// TestEngineShouldSampleLiveGoverned: with LiveSampleRate=1 (dice always passes)
// and a route cap of 1, the engine samples once then declines, and the declined
// sample is reflected in the governor (deterministic, no metric introspection).
func TestEngineShouldSampleLiveGoverned(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	eng := NewEngine(Config{LiveSampleRate: 1, SampleRoutePerMin: 1}, cache.NewModes(nil), obs.NewMetrics(), log)
	r := semRoute("acme")
	if !eng.ShouldSampleLive(r, 0) {
		t.Fatal("first sample (dice=1, route token available) should be allowed")
	}
	if eng.ShouldSampleLive(r, 0) {
		t.Fatal("second sample must be governor-denied (route cap 1)")
	}
}

// TestEngineSampleCostAndSpend: SampleCostUSD uses the installed estimator;
// RecordSampleSpend feeds the governor's USD budget so the ceiling is enforced
// against actual recorded spend.
func TestEngineSampleCostAndSpend(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	eng := NewEngine(Config{LiveSampleRate: 1, SampleUSDPerMin: 1.0}, cache.NewModes(nil), obs.NewMetrics(), log)
	eng.SetSamplingCost(fakeCost{usd: 0.6})

	r := semRoute("acme")
	est := eng.SampleCostUSD("claude-3", provider.Usage{InputTokens: 10, OutputTokens: 5})
	if est != 0.6 {
		t.Fatalf("SampleCostUSD = %v, want 0.6", est)
	}
	if !eng.ShouldSampleLive(r, est) {
		t.Fatal("0.6 fits the $1 budget, should sample")
	}
	eng.RecordSampleSpend(est) // recorded 0.6
	if eng.ShouldSampleLive(r, est) {
		t.Fatal("0.6 + recorded 0.6 = 1.2 > $1 budget, must be governor-denied")
	}

	// No estimator => free samples (USD budget never blocks, route cap unset here).
	eng2 := NewEngine(Config{LiveSampleRate: 1, SampleUSDPerMin: 0.01}, cache.NewModes(nil), obs.NewMetrics(), log)
	if eng2.SampleCostUSD("m", provider.Usage{InputTokens: 99}) != 0 {
		t.Error("no estimator must price samples at 0")
	}
}

type fakeCost struct{ usd float64 }

func (f fakeCost) SavedUSD(string, provider.Usage) float64 { return f.usd }
