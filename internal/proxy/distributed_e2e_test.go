package proxy

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-chi/chi/v5"
	"github.com/redis/go-redis/v9"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// distInstance is one proxy instance over a shared Redis: its own ristretto L1
// over the shared L2, its own bus subscription for invalidations, and a tool
// lane keyed on that distributed KV.
type distInstance struct {
	srv *httptest.Server
	kv  *store.Distributed
}

func newMR(t *testing.T) *miniredis.Miniredis {
	t.Helper()
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatalf("miniredis: %v", err)
	}
	t.Cleanup(mr.Close)
	return mr
}

// newDistInstance builds a proxy instance whose tool lane is backed by a
// distributed KV (local L1 + shared Redis L2 + invalidation bus). authn may be
// nil to use the passthrough default.
func newDistInstance(t *testing.T, ctx context.Context, mrAddr string, up string, authn auth.Authenticator, quota *auth.QuotaLimiter) *distInstance {
	t.Helper()
	c := redis.NewClient(&redis.Options{Addr: mrAddr})
	t.Cleanup(func() { _ = c.Close() })
	l1, err := store.NewRistretto(1 << 24)
	if err != nil {
		t.Fatal(err)
	}
	dist := store.NewDistributed(l1, store.NewRedisFromClient(c), store.NewRedisBus(c))
	if err := dist.Listen(ctx); err != nil {
		t.Fatal(err)
	}

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up))
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(dist, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	if authn != nil {
		h.SetAuth(authn, quota)
	}
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return &distInstance{srv: srv, kv: dist}
}

func postDist(t *testing.T, inst *distInstance, body, proxyKey string) *http.Response {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, inst.srv.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+proxyKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// TestDistributedWriteOnAHitOnB is the M9 distributed AC: two instances backed by
// one Redis; a response written by instance A is served from cache by instance B
// without a second upstream call.
func TestDistributedWriteOnAHitOnB(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mr := newMR(t)

	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	a := newDistInstance(t, ctx, mr.Addr(), up.URL, nil, nil)
	b := newDistInstance(t, ctx, mr.Addr(), up.URL, nil, nil)

	// Miss on A: forwarded to upstream and stored in the shared L2.
	r1 := postDist(t, a, oaiChatReq, "sk-passthru")
	_ = readBody(t, r1)
	if r1.Header.Get("X-AgentCache") == "hit" {
		t.Fatal("first request to A unexpectedly a hit")
	}
	// Hit on B: served from the shared L2, no second upstream call.
	r2 := postDist(t, b, oaiChatReq, "sk-passthru")
	b2 := readBody(t, r2)
	if got := r2.Header.Get("X-AgentCache"); got != "hit" {
		t.Fatalf("request to B not a cross-instance hit (X-AgentCache=%q); body=%s", got, b2)
	}
	if !strings.Contains(b2, "openai-chat ok") {
		t.Fatalf("hit body wrong: %s", b2)
	}
	if n := atomic.LoadInt64(&calls); n != 1 {
		t.Fatalf("upstream calls = %d, want 1 (B served from shared cache)", n)
	}
}

// TestDistributedTenantIsolation: the same request body under two different
// tenants must never share a cache entry, even across instances on one Redis.
func TestDistributedTenantIsolation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mr := newMR(t)

	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	// Two minted keys -> two distinct tenants, both forwarding the same upstream
	// key. The key store is itself shared via Redis, so both instances resolve
	// either key.
	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = c.Close() })
	ks := auth.NewKeyStore(store.NewRedisFromClient(c))
	_ = ks.Put(ctx, "pxk-A", auth.Record{Tenant: "tenantA", UpstreamKey: "sk-up"})
	_ = ks.Put(ctx, "pxk-B", auth.Record{Tenant: "tenantB", UpstreamKey: "sk-up"})

	a := newDistInstance(t, ctx, mr.Addr(), up.URL, auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))
	b := newDistInstance(t, ctx, mr.Addr(), up.URL, auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))

	// tenantA stores via instance A.
	_ = readBody(t, postDist(t, a, oaiChatReq, "pxk-A"))
	// tenantB, same body, via instance B: MUST be a miss (different tenant key).
	rB := postDist(t, b, oaiChatReq, "pxk-B")
	bodyB := readBody(t, rB)
	if got := rB.Header.Get("X-AgentCache"); got == "hit" {
		t.Fatalf("cross-tenant cache hit! tenantB served tenantA's entry (X-AgentCache=%q)", got)
	}
	_ = bodyB
	if n := atomic.LoadInt64(&calls); n != 2 {
		t.Fatalf("upstream calls = %d, want 2 (no cross-tenant sharing)", n)
	}
	// Sanity: tenantA repeating its own request IS a hit (proves caching works).
	rA2 := postDist(t, a, oaiChatReq, "pxk-A")
	_ = readBody(t, rA2)
	if got := rA2.Header.Get("X-AgentCache"); got != "hit" {
		t.Fatalf("tenantA repeat not a hit (X-AgentCache=%q)", got)
	}
}

// TestProxyKeyQuotaEnforced: a tenant exceeding its per-window budget is rejected
// with 429. Quota is charged on every request (hits included), so it does not
// depend on cache behaviour.
func TestProxyKeyQuotaEnforced(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mr := newMR(t)
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = c.Close() })
	ks := auth.NewKeyStore(store.NewRedisFromClient(c))
	_ = ks.Put(ctx, "pxk-lim", auth.Record{Tenant: "limited", UpstreamKey: "sk-up", QuotaPerMin: 2})

	inst := newDistInstance(t, ctx, mr.Addr(), up.URL, auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))

	codes := []int{}
	for i := 0; i < 3; i++ {
		// Distinct bodies so cache hits don't matter; quota counts every request.
		body := strings.Replace(oaiChatReq, "Paris", "City"+string(rune('A'+i)), 1)
		resp := postDist(t, inst, body, "pxk-lim")
		_ = readBody(t, resp)
		codes = append(codes, resp.StatusCode)
	}
	if codes[0] != http.StatusOK || codes[1] != http.StatusOK {
		t.Fatalf("first two requests should be allowed, got %v", codes)
	}
	if codes[2] != http.StatusTooManyRequests {
		t.Fatalf("third request should be 429 (quota 2), got %d", codes[2])
	}
}

// TestProxyKeyUpstreamSubstitution: the proxy forwards the REAL upstream key, not
// the client-presented proxy key.
func TestProxyKeyUpstreamSubstitution(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mr := newMR(t)

	var sawAuth atomic.Value
	sawAuth.Store("")
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = c.Close() })
	ks := auth.NewKeyStore(store.NewRedisFromClient(c))
	_ = ks.Put(ctx, "pxk-secret", auth.Record{Tenant: "acme", UpstreamKey: "sk-REAL-upstream"})

	inst := newDistInstance(t, ctx, mr.Addr(), up.URL, auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))
	_ = readBody(t, postDist(t, inst, oaiChatReq, "pxk-secret"))

	if got := sawAuth.Load().(string); got != "Bearer sk-REAL-upstream" {
		t.Fatalf("upstream saw Authorization %q, want the substituted real key (proxy key must not leak upstream)", got)
	}
}

// TestProxyKeyMultiSlotNoLeak is the end-to-end regression for the M9 review's
// HIGH finding: when a client presents its proxy key in MORE THAN ONE slot
// (Gemini's x-goog-api-key header AND the ?key= query), the proxy must substitute
// the real upstream key into BOTH, leaking the proxy key in neither.
func TestProxyKeyMultiSlotNoLeak(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mr := newMR(t)

	var sawHeader, sawQuery atomic.Value
	sawHeader.Store("")
	sawQuery.Store("")
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawHeader.Store(r.Header.Get("x-goog-api-key"))
		sawQuery.Store(r.URL.Query().Get("key"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, gemResp)
	}))
	t.Cleanup(up.Close)

	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = c.Close() })
	ks := auth.NewKeyStore(store.NewRedisFromClient(c))
	_ = ks.Put(ctx, "pxk-secret", auth.Record{Tenant: "acme", UpstreamKey: "sk-REAL-up"})

	reg := provider.NewRegistry()
	reg.Register(provider.NewGemini(up.URL))
	l1, _ := store.NewRistretto(1 << 24)
	kv := store.NewTiered(l1, store.NewRedisFromClient(c))
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	h.SetAuth(auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	// Proxy key in BOTH the x-goog-api-key header and the ?key= query.
	url := srv.URL + "/v1beta/models/gemini-3-flash:generateContent?key=pxk-secret"
	req, _ := http.NewRequest(http.MethodPost, url, strings.NewReader(gemReq))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", "pxk-secret")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = readBody(t, resp)

	if got := sawHeader.Load().(string); got != "sk-REAL-up" {
		t.Fatalf("upstream x-goog-api-key = %q, want the real key (proxy key leaked in header)", got)
	}
	if got := sawQuery.Load().(string); got != "sk-REAL-up" {
		t.Fatalf("upstream ?key= = %q, want the real key (proxy key leaked in query)", got)
	}
}

// TestUnknownProxyKeyRejected: an unminted key is rejected before any upstream
// call.
func TestUnknownProxyKeyRejected(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mr := newMR(t)
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = c.Close() })
	ks := auth.NewKeyStore(store.NewRedisFromClient(c))
	inst := newDistInstance(t, ctx, mr.Addr(), up.URL, auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))

	resp := postDist(t, inst, oaiChatReq, "pxk-not-minted")
	_ = readBody(t, resp)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unknown proxy key: status = %d, want 401", resp.StatusCode)
	}
	if n := atomic.LoadInt64(&calls); n != 0 {
		t.Fatalf("upstream called %d times for an unknown key, want 0", n)
	}
}
