package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agentcache/internal/cache"
)

func TestStats_RecordAndSnapshot(t *testing.T) {
	s := NewStats(3)
	s.Record(Event{Path: "tool", Provider: "openai-chat", Tenant: "t1", Decision: "miss"})
	s.Record(Event{Path: "tool", Provider: "openai-chat", Tenant: "t1", Decision: "hit", TokensSaved: 13, USDSaved: 0.5})
	s.Record(Event{Path: "tool", Provider: "openai-chat", Tenant: "t1", Decision: "hit", TokensSaved: 7, USDSaved: 0.25})

	snap := s.Snapshot()
	if snap.TotalHits != 2 || snap.TotalMisses != 1 {
		t.Fatalf("totals = %+v", snap)
	}
	if snap.TokensSaved != 20 || !floatEq(snap.USDSaved, 0.75) {
		t.Fatalf("savings = tokens %d usd %v", snap.TokensSaved, snap.USDSaved)
	}
	if !floatEq(snap.HitRate, 2.0/3.0) {
		t.Fatalf("hit rate = %v", snap.HitRate)
	}
	if len(snap.Routes) != 1 || snap.Routes[0].Hits != 2 || snap.Routes[0].Misses != 1 {
		t.Fatalf("routes = %+v", snap.Routes)
	}
	// Ring buffer is bounded and newest-first.
	if len(snap.Recent) != 3 || snap.Recent[0].Decision != "hit" {
		t.Fatalf("recent = %+v", snap.Recent)
	}
}

// TestStats_OtherDecisions: non hit/miss outcomes (passthrough, circuit_open, ...)
// land in the Other bucket and the recent ring (M10 review regression).
func TestStats_OtherDecisions(t *testing.T) {
	s := NewStats(5)
	s.Record(Event{Path: "tool", Provider: "openai-chat", Tenant: "t1", Decision: "passthrough"})
	s.Record(Event{Path: "tool", Provider: "openai-chat", Tenant: "t1", Decision: "circuit_open"})
	snap := s.Snapshot()
	if snap.TotalOther != 2 || snap.TotalHits != 0 || snap.TotalMisses != 0 {
		t.Fatalf("totals = %+v", snap)
	}
	if len(snap.Recent) != 2 || snap.Recent[0].Decision != "circuit_open" {
		t.Fatalf("recent = %+v", snap.Recent)
	}
}

func floatEq(a, b float64) bool { d := a - b; return d < 1e-9 && d > -1e-9 }

// newTestServer builds a dashboard over a fresh mode registry with the given
// authorizer and returns the server + registry.
func newTestServer(authz func(*http.Request) bool) (*Server, *cache.Modes) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{
		cache.PathTool:     cache.ModeLive,
		cache.PathSemantic: cache.ModeShadow,
	})
	return NewServer(NewStats(10), modes, authz), modes
}

func TestDashboard_ServesSPAAndStats(t *testing.T) {
	srv, _ := newTestServer(OpenAuthorizer)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// Index.
	r, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	body := readAll(t, r)
	if r.StatusCode != 200 || !strings.Contains(body, "AgentCache") {
		t.Fatalf("index: status=%d body[:40]=%q", r.StatusCode, body[:min(40, len(body))])
	}

	// Stats JSON.
	r2, _ := http.Get(ts.URL + "/api/stats")
	if r2.StatusCode != 200 || !strings.Contains(r2.Header.Get("Content-Type"), "application/json") {
		t.Fatalf("stats: status=%d ct=%q", r2.StatusCode, r2.Header.Get("Content-Type"))
	}
	_ = readAll(t, r2)
}

// TestDashboard_LiveModeToggle is the M10 acceptance criterion: the dashboard
// flips a route's mode live, and the change is visible in the shared registry
// (which the classifier reads per request).
func TestDashboard_LiveModeToggle(t *testing.T) {
	srv, modes := newTestServer(OpenAuthorizer)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	if modes.Default(cache.PathSemantic) != cache.ModeShadow {
		t.Fatalf("precondition: semantic should start shadow")
	}

	// Flip semantic default shadow -> live via the API.
	body := `{"path":"semantic","mode":"live"}`
	r, err := http.Post(ts.URL+"/api/modes", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if r.StatusCode != 200 {
		t.Fatalf("POST /api/modes: status=%d body=%s", r.StatusCode, readAll(t, r))
	}
	_ = readAll(t, r)

	// The shared registry now reflects it immediately — no restart.
	if got := modes.Default(cache.PathSemantic); got != cache.ModeLive {
		t.Fatalf("semantic default after toggle = %q, want live", got)
	}

	// A per-route override (provider+tenant) is also applied.
	body2 := `{"path":"tool","provider":"anthropic","tenant":"t9","mode":"off"}`
	r2, _ := http.Post(ts.URL+"/api/modes", "application/json", strings.NewReader(body2))
	_ = readAll(t, r2)
	if got := modes.Mode(cache.PathTool, "anthropic", "t9"); got != cache.ModeOff {
		t.Fatalf("tool override for t9 = %q, want off", got)
	}
	// Other tenants are unaffected (override isolation).
	if got := modes.Mode(cache.PathTool, "anthropic", "other"); got != cache.ModeLive {
		t.Fatalf("other tenant tool mode = %q, want live (default)", got)
	}

	// GET reflects the changes.
	rg, _ := http.Get(ts.URL + "/api/modes")
	var snap cache.Snapshot
	if err := json.Unmarshal([]byte(readAll(t, rg)), &snap); err != nil {
		t.Fatal(err)
	}
	if snap.Defaults[cache.PathSemantic] != cache.ModeLive {
		t.Fatalf("GET defaults = %+v", snap.Defaults)
	}

	// Invalid mode rejected.
	rb, _ := http.Post(ts.URL+"/api/modes", "application/json", strings.NewReader(`{"path":"tool","mode":"bogus"}`))
	if rb.StatusCode != http.StatusBadRequest {
		t.Fatalf("invalid mode: status=%d, want 400", rb.StatusCode)
	}
	_ = readAll(t, rb)

	// Unknown path rejected (so arbitrary strings cannot create junk overrides).
	rbp, _ := http.Post(ts.URL+"/api/modes", "application/json", strings.NewReader(`{"path":"bogus","mode":"live"}`))
	if rbp.StatusCode != http.StatusBadRequest {
		t.Fatalf("unknown path: status=%d, want 400", rbp.StatusCode)
	}
	_ = readAll(t, rbp)

	// Unset clears an override back to the path default.
	modes.Unset(cache.PathTool, "anthropic", "t9")
	if got := modes.Mode(cache.PathTool, "anthropic", "t9"); got != cache.ModeLive {
		t.Fatalf("after Unset, tool/t9 = %q, want live (default)", got)
	}
}

// TestDashboard_IndexSecurityHeaders: the SPA is served with no-store and
// no-referrer so a bootstrap ?token= cannot linger in caches or leak via Referer.
func TestDashboard_IndexSecurityHeaders(t *testing.T) {
	srv, _ := newTestServer(OpenAuthorizer)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	r, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	_ = readAll(t, r)
	if r.Header.Get("Cache-Control") != "no-store" {
		t.Fatalf("Cache-Control = %q, want no-store", r.Header.Get("Cache-Control"))
	}
	if r.Header.Get("Referrer-Policy") != "no-referrer" {
		t.Fatalf("Referrer-Policy = %q, want no-referrer", r.Header.Get("Referrer-Policy"))
	}
}

func TestDashboard_TokenAuthGate(t *testing.T) {
	srv, _ := newTestServer(TokenAuthorizer("s3cret"))
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// No token -> 401 on every route.
	for _, path := range []string{"/", "/api/stats", "/api/modes"} {
		r, _ := http.Get(ts.URL + path)
		_ = readAll(t, r)
		if r.StatusCode != http.StatusUnauthorized {
			t.Fatalf("%s without token: status=%d, want 401", path, r.StatusCode)
		}
	}

	// Correct token via query param -> 200.
	r, _ := http.Get(ts.URL + "/api/stats?token=s3cret")
	_ = readAll(t, r)
	if r.StatusCode != 200 {
		t.Fatalf("with token: status=%d, want 200", r.StatusCode)
	}

	// Correct token via Authorization header -> 200.
	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/stats", nil)
	req.Header.Set("Authorization", "Bearer s3cret")
	r2, _ := http.DefaultClient.Do(req)
	_ = readAll(t, r2)
	if r2.StatusCode != 200 {
		t.Fatalf("with bearer: status=%d, want 200", r2.StatusCode)
	}

	// Wrong token -> 401.
	r3, _ := http.Get(ts.URL + "/api/stats?token=wrong")
	_ = readAll(t, r3)
	if r3.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong token: status=%d, want 401", r3.StatusCode)
	}
}

func TestTokenAuthorizer_EmptyTokenFailsClosed(t *testing.T) {
	authz := TokenAuthorizer("")
	req, _ := http.NewRequest(http.MethodGet, "/api/stats?token=", nil)
	if authz(req) {
		t.Fatal("empty configured token must reject all requests (fail closed)")
	}
}

func readAll(t *testing.T, r *http.Response) string {
	t.Helper()
	defer r.Body.Close()
	b := make([]byte, 0, 1024)
	buf := make([]byte, 1024)
	for {
		n, err := r.Body.Read(buf)
		b = append(b, buf[:n]...)
		if err != nil {
			break
		}
	}
	return string(b)
}
