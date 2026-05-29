package proxy

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/classifier"
	"agentcache/internal/embed"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/shadow"
	"agentcache/internal/store"
)

// failingUpstream returns a server that always answers 503 with a retryable body
// and counts how many times it was actually hit.
func failingUpstream(t *testing.T) (*httptest.Server, *int64) {
	t.Helper()
	var n int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&n, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":{"type":"overloaded_error","message":"overloaded"}}`)
	}))
	t.Cleanup(up.Close)
	return up, &n
}

func failureHandler(t *testing.T, upURL string, fc *shadow.FailureCache, cb *shadow.CircuitBreaker) *httptest.Server {
	t.Helper()
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(upURL))
	kv := newMemKV()
	sem := semantic.New(embed.NewBag(384), func() store.VectorIndex { return store.NewBrute(384) }, kv, 0.9, time.Minute)
	paths := map[cache.Name]cache.Path{cache.PathSemantic: sem}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(modes), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	h.EnableFailureCache(fc, cb)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv
}

func postBody(t *testing.T, url, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	bearer(req)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// TestPattern6_RetryStormCollapsesToOneCall is the M7 P6 acceptance: a storm of
// identical retries against a failing upstream collapses to a SINGLE upstream
// call — the first takes the failure, the rest are served from the negative
// cache within the TTL window.
func TestPattern6_RetryStormCollapsesToOneCall(t *testing.T) {
	up, count := failingUpstream(t)
	fc := shadow.NewFailureCache(newMemKV(), 2*time.Second, false)
	cb := shadow.NewCircuitBreaker(50, time.Minute) // high threshold: isolate the negative-cache effect
	srv := failureHandler(t, up.URL, fc, cb)

	const body = `{"model":"gpt-4o","messages":[{"role":"user","content":"summarize the document"}]}`
	for i := 0; i < 10; i++ {
		r := postBody(t, srv.URL, body)
		b := readBody(t, r)
		if r.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("request %d: status=%d body=%s, want 503", i, r.StatusCode, b)
		}
	}
	if got := atomic.LoadInt64(count); got != 1 {
		t.Fatalf("upstream called %d times, want exactly 1 (retry storm must collapse)", got)
	}
}

// switchableUpstream answers 503 while *failing is nonzero, else 200, counting hits.
func switchableUpstream(t *testing.T, failing *int64) (*httptest.Server, *int64) {
	t.Helper()
	var n int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&n, 1)
		if atomic.LoadInt64(failing) != 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"type":"overloaded_error"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"x","object":"chat.completion","model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	t.Cleanup(up.Close)
	return up, &n
}

// TestPattern6_BreakerRecoversAfterUpstreamHeals proves the breaker does not wedge
// half-open: once the upstream heals, the post-cooldown probe reaches it (the
// negative cache is checked first, so the probe is never silently consumed),
// succeeds, and the breaker re-closes so traffic flows again.
func TestPattern6_BreakerRecoversAfterUpstreamHeals(t *testing.T) {
	var failing int64 = 1
	up, count := switchableUpstream(t, &failing)
	fc := shadow.NewFailureCache(newMemKV(), 10*time.Millisecond, false) // short TTL so distinct probes aren't masked
	const threshold = 3
	cb := shadow.NewCircuitBreaker(threshold, 100*time.Millisecond)
	srv := failureHandler(t, up.URL, fc, cb)

	body := func(i int) string {
		return fmt.Sprintf(`{"model":"gpt-4o","messages":[{"role":"user","content":"goal %d"}]}`, i)
	}

	// Trip the breaker with `threshold` distinct failing requests.
	for i := 0; i < threshold; i++ {
		_ = readBody(t, postBody(t, srv.URL, body(i)))
	}
	tripped := atomic.LoadInt64(count)
	if tripped != threshold {
		t.Fatalf("upstream calls before open = %d, want %d", tripped, threshold)
	}
	// Breaker now open: a further distinct request fast-fails without upstream.
	r := postBody(t, srv.URL, body(100))
	_ = readBody(t, r)
	if r.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("open-circuit status = %d, want 503", r.StatusCode)
	}
	if atomic.LoadInt64(count) != tripped {
		t.Fatalf("open breaker still hit upstream")
	}

	// Heal the upstream and wait out the cooldown.
	atomic.StoreInt64(&failing, 0)
	time.Sleep(150 * time.Millisecond)

	// Post-cooldown probe must reach the healed upstream, succeed, and close.
	rp := postBody(t, srv.URL, body(200))
	bp := readBody(t, rp)
	if rp.StatusCode != http.StatusOK {
		t.Fatalf("probe after heal: status=%d body=%s, want 200 (breaker wedged?)", rp.StatusCode, bp)
	}
	// Breaker closed: subsequent traffic flows normally.
	r2 := postBody(t, srv.URL, body(201))
	if b2 := readBody(t, r2); r2.StatusCode != http.StatusOK {
		t.Fatalf("post-recovery request: status=%d body=%s, want 200", r2.StatusCode, b2)
	}
}

// ttlKV is a store.KV that actually HONORS the TTL (unlike the test memKV, whose
// Set ignores it), so negative-cache expiry can be exercised end-to-end.
type ttlKV struct {
	mu sync.Mutex
	m  map[string]ttlEntry
}
type ttlEntry struct {
	val    []byte
	expiry time.Time // zero = never
}

func newTTLKV() *ttlKV { return &ttlKV{m: map[string]ttlEntry{}} }
func (k *ttlKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	e, ok := k.m[key]
	if !ok {
		return nil, false, nil
	}
	if !e.expiry.IsZero() && time.Now().After(e.expiry) {
		delete(k.m, key)
		return nil, false, nil
	}
	return e.val, true, nil
}
func (k *ttlKV) Set(_ context.Context, key string, val []byte, ttl time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	var exp time.Time
	if ttl > 0 {
		exp = time.Now().Add(ttl)
	}
	k.m[key] = ttlEntry{val: append([]byte(nil), val...), expiry: exp}
	return nil
}
func (k *ttlKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

// TestPattern6_NegativeCacheExpires proves the negative cache is time-bounded: a
// retry storm collapses to one call only WITHIN the TTL window; after the entry
// expires a fresh request reaches upstream again, so a recovered upstream is
// never permanently masked.
func TestPattern6_NegativeCacheExpires(t *testing.T) {
	up, count := failingUpstream(t)
	fc := shadow.NewFailureCache(newTTLKV(), 60*time.Millisecond, false)
	cb := shadow.NewCircuitBreaker(50, time.Minute) // high threshold: isolate the cache effect
	srv := failureHandler(t, up.URL, fc, cb)
	const body = `{"model":"gpt-4o","messages":[{"role":"user","content":"x"}]}`

	_ = readBody(t, postBody(t, srv.URL, body)) // miss -> upstream (1), cached
	_ = readBody(t, postBody(t, srv.URL, body)) // within TTL -> cached, no upstream
	if got := atomic.LoadInt64(count); got != 1 {
		t.Fatalf("within TTL: upstream calls = %d, want 1", got)
	}
	time.Sleep(90 * time.Millisecond) // let the entry expire
	_ = readBody(t, postBody(t, srv.URL, body))
	if got := atomic.LoadInt64(count); got != 2 {
		t.Fatalf("after TTL expiry: upstream calls = %d, want 2 (entry must self-heal)", got)
	}
}

// TestPattern6_NonRetryableProbeClosesBreaker locks the half-open fix from the
// other direction: when the post-cooldown probe gets a NON-retryable response
// (e.g. 400 — the upstream is reachable, it just rejected the request), the
// breaker must close (the upstream is healthy), not wedge. A wedged breaker would
// fast-fail the next request with 503 circuit_open instead of forwarding it.
func TestPattern6_NonRetryableProbeClosesBreaker(t *testing.T) {
	var mode int64 = 1 // 1 = 503 retryable, 2 = 400 non-retryable
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		if atomic.LoadInt64(&mode) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"type":"overloaded_error"}}`)
			return
		}
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":"invalid_request: bad field"}`)
	}))
	t.Cleanup(up.Close)

	fc := shadow.NewFailureCache(newMemKV(), 10*time.Millisecond, false)
	const threshold = 2
	cb := shadow.NewCircuitBreaker(threshold, 100*time.Millisecond)
	srv := failureHandler(t, up.URL, fc, cb)
	body := func(i int) string {
		return fmt.Sprintf(`{"model":"gpt-4o","messages":[{"role":"user","content":"goal %d"}]}`, i)
	}

	for i := 0; i < threshold; i++ { // trip open
		_ = readBody(t, postBody(t, srv.URL, body(i)))
	}
	opened := atomic.LoadInt64(&calls)
	// Confirm open (fast-fail, no upstream hit).
	r := postBody(t, srv.URL, body(50))
	_ = readBody(t, r)
	if r.StatusCode != http.StatusServiceUnavailable || atomic.LoadInt64(&calls) != opened {
		t.Fatalf("expected open-circuit fast-fail; status=%d calls=%d", r.StatusCode, atomic.LoadInt64(&calls))
	}

	atomic.StoreInt64(&mode, 2) // upstream now returns a non-retryable 400
	time.Sleep(150 * time.Millisecond)

	// Probe gets a 400 — non-retryable, upstream healthy -> breaker must close.
	rp := postBody(t, srv.URL, body(60))
	if rp.StatusCode != http.StatusBadRequest {
		t.Fatalf("probe status=%d, want 400 (passthrough)", rp.StatusCode)
	}
	_ = readBody(t, rp)
	beforeNext := atomic.LoadInt64(&calls)
	// Next request must reach upstream (breaker closed), not fast-fail.
	r2 := postBody(t, srv.URL, body(61))
	if r2.StatusCode != http.StatusBadRequest {
		t.Fatalf("post-probe status=%d, want 400 (breaker should be closed, not wedged)", r2.StatusCode)
	}
	_ = readBody(t, r2)
	if atomic.LoadInt64(&calls) <= beforeNext {
		t.Fatalf("breaker did not forward after a non-retryable probe (wedged)")
	}
}

// TestPattern6_BreakerCollapsesDistinctRequests proves the circuit breaker bounds
// upstream load even for DISTINCT failing requests (which the negative cache,
// keyed per-request, does not collapse): after the threshold of consecutive
// failures the breaker opens and the remaining requests fast-fail without
// touching upstream.
func TestPattern6_BreakerCollapsesDistinctRequests(t *testing.T) {
	up, count := failingUpstream(t)
	fc := shadow.NewFailureCache(newMemKV(), 2*time.Second, false)
	const threshold = 5
	cb := shadow.NewCircuitBreaker(threshold, time.Minute)
	srv := failureHandler(t, up.URL, fc, cb)

	for i := 0; i < 20; i++ {
		body := fmt.Sprintf(`{"model":"gpt-4o","messages":[{"role":"user","content":"distinct goal %d"}]}`, i)
		r := postBody(t, srv.URL, body)
		_ = readBody(t, r)
	}
	// At most `threshold` real calls reach upstream before the breaker opens; the
	// rest are fast-failed.
	if got := atomic.LoadInt64(count); got > threshold {
		t.Fatalf("upstream called %d times, want <= %d (breaker must cap load)", got, threshold)
	}
	if got := atomic.LoadInt64(count); got == 0 {
		t.Fatalf("upstream never called; setup wrong")
	}
}
