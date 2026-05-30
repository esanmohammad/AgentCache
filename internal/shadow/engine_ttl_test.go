package shadow

import (
	"io"
	"log/slog"
	"testing"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/obs"
)

func newTTLEngine() *Engine {
	cfg := Config{
		TargetMatchRate: 0.995,
		MinSupport:      10,
		FPBudget:        0.02,
		DriftBar:        0.98,
		LiveSampleRate:  0,
		Window:          500,
		TTLMin:          ttlMin,
		TTLMax:          ttlMax,
	}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	return NewEngine(cfg, modes, obs.NewMetrics(), slog.New(slog.NewTextHandler(io.Discard, nil)))
}

// TestEngineTTLForFailsSafeThenProjects proves the cache.TTLController adapter on
// Engine: it returns the base TTL until a route has enough shadow evidence
// (fail-safe), then projects from the live match-rate, agrees with SuggestTTL on
// the field-equivalent shadow.Route, and keeps tenants isolated.
func TestEngineTTLForFailsSafeThenProjects(t *testing.T) {
	e := newTTLEngine()
	base := 7 * time.Minute
	// Same fields as ttlRoute so the fed samples apply to this route.
	r := cache.Route{Path: cache.PathSemantic, Provider: "anthropic", Model: "opus-4-8", Tenant: "acme"}

	// Fail-safe: no samples -> base, never a shrunk/extended TTL.
	if got := e.TTLFor(r, base); got != base {
		t.Fatalf("no samples: TTLFor = %v, want base %v", got, base)
	}

	// 10 perfect matches: support met + perfect rate -> the ceiling.
	ttlAddSamples(e.rec, 10, 0)
	if got := e.TTLFor(r, base); got != ttlMax {
		t.Fatalf("perfect rate: TTLFor = %v, want max %v", got, ttlMax)
	}
	// The adapter must agree with SuggestTTL on the equivalent shadow.Route.
	if a, b := e.TTLFor(r, base), e.SuggestTTL(Route{Path: r.Path, Provider: r.Provider, Model: r.Model, Tenant: r.Tenant}, base); a != b {
		t.Fatalf("TTLFor=%v disagrees with SuggestTTL=%v", a, b)
	}

	// Isolation: a different tenant shares no samples -> base.
	other := cache.Route{Path: cache.PathSemantic, Provider: "anthropic", Model: "opus-4-8", Tenant: "other"}
	if got := e.TTLFor(other, base); got != base {
		t.Fatalf("other tenant: TTLFor = %v, want base %v (isolation)", got, base)
	}
}
