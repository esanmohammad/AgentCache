package dashboard

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"agentcache/internal/cache"
	"agentcache/internal/obs"
)

type modeAuditSpy struct {
	mu     sync.Mutex
	events []obs.AuditEvent
}

func (s *modeAuditSpy) Write(e obs.AuditEvent) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, e)
}

// TestDashboardModeChangeAudited: a POST /api/modes records exactly one
// attributed ActionModeChange with the real before/after transition.
func TestDashboardModeChangeAudited(t *testing.T) {
	srv, _ := newTestServer(OpenAuthorizer)
	spy := &modeAuditSpy{}
	srv.SetAudit(obs.NewAuditLog(slog.New(slog.NewTextHandler(io.Discard, nil)), spy))

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// semantic starts shadow (per newTestServer); flip default to live.
	r, err := http.Post(ts.URL+"/api/modes", "application/json", strings.NewReader(`{"path":"semantic","mode":"live"}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = readAll(t, r)

	spy.mu.Lock()
	defer spy.mu.Unlock()
	var n int
	for _, e := range spy.events {
		if e.Action != obs.ActionModeChange {
			continue
		}
		n++
		if e.Path != "semantic" || e.Before != string(cache.ModeShadow) || e.After != string(cache.ModeLive) {
			t.Errorf("event = %+v, want semantic shadow->live", e)
		}
		if !strings.HasPrefix(e.Actor, "dashboard:") {
			t.Errorf("actor = %q, want dashboard: prefix", e.Actor)
		}
	}
	if n != 1 {
		t.Errorf("got %d ActionModeChange events, want 1", n)
	}
}
