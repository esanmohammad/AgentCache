package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/keying"
	"agentcache/internal/cache/prefix"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// A long, stable shared system preamble (>> the test's minPrefixBytes) so two
// requests that differ only in the user suffix still share a long common byte
// prefix the detector can confirm.
const prefixSharedSystem = "You are a meticulous assistant. Follow the policy carefully. " +
	"Always cite sources. Never speculate. Be concise and correct. "

func anthPrefixBody(user string) string {
	return `{"model":"claude-opus-4-8","max_tokens":100,"system":"` + prefixSharedSystem +
		`","messages":[{"role":"user","content":"` + user + `"}]}`
}

// prefixHarness builds a proxy with the prefix lane live in front of a fake
// Anthropic upstream that records every request body it receives. The serve lane
// is semantic-shadow with no registered path, so EVERY request reaches upstream —
// letting the test inspect the exact bytes sent for each call.
func prefixHarness(t *testing.T, det *prefix.Detector) (*httptest.Server, *[]string) {
	t.Helper()
	var mu sync.Mutex
	var bodies []string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, anthResp)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	anth := provider.NewAnthropic(up.URL)
	anth.SetCacheControlTTL("1h")
	reg.Register(anth)

	// No PathSemantic entry => p is nil => the request is forwarded uncached on
	// every call. Prefix mode is live so injection can fire.
	paths := map[cache.Name]cache.Path{}
	modes := map[cache.Name]cache.Mode{cache.PathPrefix: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	h.SetPrefixDetector(det)

	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv, &bodies
}

func postAnthPrefix(t *testing.T, url, apiKey, user string) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, url+"/v1/messages", strings.NewReader(anthPrefixBody(user)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", apiKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
}

// TestPrefixInjectionReachesUpstreamAfterConfirmation: a request reaching upstream
// before the prefix stabilizes carries NO cache_control; once the detector has
// confirmed the shared prefix, the next miss's upstream body carries it.
func TestPrefixInjectionReachesUpstreamAfterConfirmation(t *testing.T) {
	det := prefix.New(20, 2, 8) // minPrefixBytes=20, confirmations=2
	srv, bodies := prefixHarness(t, det)

	postAnthPrefix(t, srv.URL, "sk-tenantA", "first question") // observe #1: streak 1, not stable
	postAnthPrefix(t, srv.URL, "sk-tenantA", "second query")   // observe #2: streak 2, stable -> inject

	if len(*bodies) != 2 {
		t.Fatalf("upstream calls = %d, want 2", len(*bodies))
	}
	if strings.Contains((*bodies)[0], "cache_control") {
		t.Errorf("first (pre-confirmation) upstream body must NOT carry cache_control:\n%s", (*bodies)[0])
	}
	if !strings.Contains((*bodies)[1], "cache_control") {
		t.Errorf("post-confirmation upstream body must carry the injected cache_control:\n%s", (*bodies)[1])
	}
	if !strings.Contains((*bodies)[1], `"ttl":"1h"`) {
		t.Errorf("injected marker should carry the configured ttl:\n%s", (*bodies)[1])
	}
}

// TestPrefixDetectorTenantIsolation: tenant A confirming a boundary must NOT cause
// tenant B's request (same shared prefix, but B's own window has only one body) to
// be injected. The cardinal isolation invariant, at the prefix lane.
func TestPrefixDetectorTenantIsolation(t *testing.T) {
	det := prefix.New(20, 2, 8)
	srv, bodies := prefixHarness(t, det)

	// Tenant A confirms its boundary (two observes).
	postAnthPrefix(t, srv.URL, "sk-tenantA", "a1")
	postAnthPrefix(t, srv.URL, "sk-tenantA", "a2")
	// Tenant B's FIRST request shares the same prefix bytes but B's window has one
	// body -> not yet stable -> must not inject (A's confirmation is partitioned away).
	postAnthPrefix(t, srv.URL, "sk-tenantB", "b1")

	if len(*bodies) != 3 {
		t.Fatalf("upstream calls = %d, want 3", len(*bodies))
	}
	if strings.Contains((*bodies)[2], "cache_control") {
		t.Errorf("tenant B's first request must NOT be injected from tenant A's boundary:\n%s", (*bodies)[2])
	}
}

// TestPrefixInjectionDoesNotChangeKey is the load-bearing invariant: splicing a
// cache_control marker into the OUTBOUND body must leave the cache key (derived
// from req, not the outbound bytes) and req.Raw untouched, so two requests that
// differ only by an injected breakpoint still share a key and still coalesce.
func TestPrefixInjectionDoesNotChangeKey(t *testing.T) {
	ad := provider.NewAnthropic("")
	ad.SetCacheControlTTL("1h")
	body := []byte(anthPrefixBody("some user question"))
	req, err := ad.ParseRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	req.Tenant = "acme"

	exactBefore, _ := keying.ExactKey(req)
	rawBefore, _ := keying.RawHash(req)

	injected := ad.InjectPrefixCache(req, 40)
	if string(injected) == string(body) {
		t.Fatalf("expected injection to change the OUTBOUND body for a long prefix")
	}
	if !strings.Contains(string(injected), "cache_control") {
		t.Fatalf("injected body should carry cache_control:\n%s", injected)
	}
	// req.Raw and both keys must be unchanged after injection.
	if string(req.Raw) != string(body) {
		t.Errorf("InjectPrefixCache mutated req.Raw")
	}
	exactAfter, _ := keying.ExactKey(req)
	rawAfter, _ := keying.RawHash(req)
	if exactAfter != exactBefore {
		t.Errorf("ExactKey changed after injection: %q -> %q", exactBefore, exactAfter)
	}
	if rawAfter != rawBefore {
		t.Errorf("RawHash changed after injection: %q -> %q", rawBefore, rawAfter)
	}
}
