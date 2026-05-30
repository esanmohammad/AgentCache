package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// TestPassthroughQuota429AndIsolation: a passthrough deployment with a per-tenant
// budget returns 429 once a tenant exhausts it, and one tenant's exhaustion never
// throttles another (the tenant is the hash of the client's own key, so distinct
// keys are distinct quota buckets).
func TestPassthroughQuota429AndIsolation(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))
	// Coalesce semantics shouldn't matter; use a plain (non-tool) request so each
	// call is a miss that reaches the quota gate. Tool lane live for completeness.
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(newMemKV(), time.Minute)}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(modes), paths, coalesce.New(), obs.NewMetrics(), log, nil)

	lim := auth.NewQuotaLimiter(time.Minute)
	t.Cleanup(lim.Close)
	h.SetAuth(auth.PassthroughAuthWithQuota{PerMin: 2}, lim)

	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	post := func(cred string) int {
		// A distinct body per tenant so they don't share a tool-cache hit (each call
		// is a real request that hits the quota gate).
		body := `{"model":"gpt-4o","messages":[{"role":"user","content":"hi from ` + cred + `"}]}`
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+cred)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		_, _ = io.ReadAll(resp.Body)
		return resp.StatusCode
	}

	// Tenant A: budget 2 — two OK, third 429.
	if s := post("sk-A"); s != http.StatusOK {
		t.Fatalf("A request 1 = %d, want 200", s)
	}
	if s := post("sk-A"); s != http.StatusOK {
		t.Fatalf("A request 2 = %d, want 200", s)
	}
	if s := post("sk-A"); s != http.StatusTooManyRequests {
		t.Fatalf("A request 3 = %d, want 429 (budget exhausted)", s)
	}
	// Tenant B is unaffected by A's exhaustion (isolation).
	if s := post("sk-B"); s != http.StatusOK {
		t.Fatalf("B request 1 = %d, want 200 (A's exhaustion must not throttle B)", s)
	}
}

// TestNoQuotaWhenUnset: the default passthrough handler (no limiter) never 429s,
// proving the M20 default is unlimited / identical to pre-M20.
func TestNoQuotaWhenUnset(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(up.Close)
	h := newObsHandler(t, up.URL) // default passthrough, no limiter
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	for i := 0; i < 20; i++ {
		body := `{"model":"gpt-4o","messages":[{"role":"user","content":"x"}]}`
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer sk-x")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode == http.StatusTooManyRequests {
			t.Fatalf("request %d got 429 with no quota configured", i)
		}
	}
}
