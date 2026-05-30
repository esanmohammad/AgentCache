package shadow

import (
	"io"
	"log/slog"
	"sync"
	"testing"

	"agentcache/internal/cache"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

type auditSpy struct {
	mu     sync.Mutex
	events []obs.AuditEvent
}

func (s *auditSpy) Write(e obs.AuditEvent) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, e)
}
func (s *auditSpy) all() []obs.AuditEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]obs.AuditEvent(nil), s.events...)
}

// TestEngineDriftDemoteAudited: when a live route drifts below the bar with
// enough support, the auto-demotion emits exactly one attributed ActionModeChange
// (actor "drift-detector", live->shadow) and the route is actually demoted.
func TestEngineDriftDemoteAudited(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	eng := NewEngine(Config{DriftBar: 0.98, MinSupport: 3, Window: 100}, modes, nil, log)
	spy := &auditSpy{}
	eng.SetAudit(obs.NewAuditLog(log, spy))

	route := Route{Path: cache.PathSemantic, Provider: "anthropic", Model: "claude-3", Tenant: "acme"}
	served := &provider.CanonicalResponse{Content: []provider.Block{{Kind: provider.BlockText, Text: "served answer"}}}
	real := &provider.CanonicalResponse{Content: []provider.Block{{Kind: provider.BlockText, Text: "totally different real answer"}}}

	// Feed enough mismatching live samples to cross MinSupport with match-rate 0.
	for i := 0; i < 6; i++ {
		eng.ObserveLiveSample(route, "h", served, 1.0, real, 0)
	}

	if got := modes.Mode(cache.PathSemantic, "anthropic", "acme"); got != cache.ModeShadow {
		t.Fatalf("route should be auto-demoted to shadow, got %q", got)
	}
	var demotions int
	for _, e := range spy.all() {
		if e.Action != obs.ActionModeChange {
			continue
		}
		demotions++
		if e.Actor != "drift-detector" {
			t.Errorf("actor = %q, want drift-detector", e.Actor)
		}
		if e.Before != string(cache.ModeLive) || e.After != string(cache.ModeShadow) {
			t.Errorf("transition = %q->%q, want live->shadow", e.Before, e.After)
		}
		if e.Tenant != "acme" {
			t.Errorf("tenant = %q, want acme", e.Tenant)
		}
	}
	if demotions != 1 {
		t.Errorf("got %d demotion audit events, want exactly 1", demotions)
	}
}
