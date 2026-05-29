package shadow

import (
	"context"
	"sync"
	"testing"
	"time"
)

// p6KV is a minimal in-memory store.KV for failure-cache tests. It records the
// TTL of the last Set so jitter bounds can be asserted.
type p6KV struct {
	mu      sync.Mutex
	m       map[string][]byte
	lastTTL time.Duration
}

func newP6KV() *p6KV { return &p6KV{m: map[string][]byte{}} }
func (k *p6KV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}
func (k *p6KV) Set(_ context.Context, key string, val []byte, ttl time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.m[key] = append([]byte(nil), val...)
	k.lastTTL = ttl
	return nil
}
func (k *p6KV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

func TestIsRetryable(t *testing.T) {
	for _, s := range []int{0, 408, 425, 429, 502, 503, 504} {
		if !IsRetryable(s, nil) {
			t.Errorf("status %d should be retryable", s)
		}
	}
	for _, s := range []int{200, 201, 400, 401, 403, 404, 422, 500, 501} {
		if IsRetryable(s, nil) {
			t.Errorf("status %d should NOT be retryable on status alone", s)
		}
	}
	// Body signals on an ambiguous non-success status (e.g. Anthropic 529).
	if !IsRetryable(529, []byte(`{"error":{"type":"overloaded_error"}}`)) {
		t.Errorf("overloaded body should be retryable")
	}
	if !IsRetryable(529, []byte(`rate limit exceeded`)) {
		t.Errorf("rate limit body should be retryable")
	}
	// A success that merely mentions a retryable word is NOT retryable.
	if IsRetryable(200, []byte(`{"answer":"the rate_limit setting is 100"}`)) {
		t.Errorf("2xx must never be retryable regardless of body")
	}
	// A plain client error with an unrelated body is not retryable.
	if IsRetryable(400, []byte(`{"error":"invalid_request: missing field"}`)) {
		t.Errorf("400 with unrelated body should not be retryable")
	}
	// A deterministic 4xx whose body merely NAMES a retryable-looking field must
	// NOT be treated as transient (body fallback is gated to 0/5xx).
	if IsRetryable(400, []byte(`{"error":"unknown parameter: rate_limit"}`)) {
		t.Errorf("400 naming rate_limit must not be retryable (no 4xx body fallback)")
	}
	if IsRetryable(404, []byte(`server_error_codes field required`)) {
		t.Errorf("404 mentioning server_error must not be retryable")
	}
	// Transport failure (status 0) with a transient body IS retryable.
	if !IsRetryable(0, []byte(`connection reset; please try again`)) {
		t.Errorf("status 0 with transient body should be retryable")
	}
}

func TestCircuitBreaker_OpensAndProbes(t *testing.T) {
	cb := NewCircuitBreaker(3, 10*time.Second)
	now := time.Unix(0, 0)
	cb.now = func() time.Time { return now }
	const key = "t1|openai-chat"

	// Closed: allows; failures below threshold keep it closed.
	if !cb.Allow(key) {
		t.Fatal("closed breaker should allow")
	}
	cb.OnFailure(key)
	cb.OnFailure(key)
	if !cb.Allow(key) {
		t.Fatal("breaker should still be closed below threshold")
	}
	// Third failure trips it open.
	cb.OnFailure(key)
	if cb.Allow(key) {
		t.Fatal("breaker should be open after threshold failures")
	}
	// Still open before cooldown elapses.
	now = now.Add(9 * time.Second)
	if cb.Allow(key) {
		t.Fatal("breaker should remain open before cooldown")
	}
	// After cooldown: one half-open probe admitted, the rest withheld.
	now = now.Add(2 * time.Second)
	if !cb.Allow(key) {
		t.Fatal("breaker should admit a probe after cooldown")
	}
	if cb.Allow(key) {
		t.Fatal("only one half-open probe should be admitted")
	}
	// Probe fails -> re-open immediately.
	cb.OnFailure(key)
	if cb.Allow(key) {
		t.Fatal("failed probe should re-open the breaker")
	}
	// Cooldown again, probe succeeds -> closed.
	now = now.Add(10 * time.Second)
	if !cb.Allow(key) {
		t.Fatal("breaker should admit a probe after second cooldown")
	}
	cb.OnSuccess(key)
	if !cb.Allow(key) {
		t.Fatal("successful probe should close the breaker")
	}
}

func TestCircuitBreaker_KeysIndependent(t *testing.T) {
	cb := NewCircuitBreaker(1, time.Minute)
	cb.OnFailure("tenantA|openai-chat") // opens A only
	if cb.Allow("tenantA|openai-chat") {
		t.Fatal("tenant A breaker should be open")
	}
	if !cb.Allow("tenantB|openai-chat") {
		t.Fatal("tenant B breaker must be unaffected (isolation)")
	}
}

func TestFailureCache_PutGetAndJitter(t *testing.T) {
	ctx := context.Background()
	kv := newP6KV()
	key := FailureKey("t1", "openai-chat", "gpt-4o", "abc123")

	// Non-positive TTL is clamped to the default (never permanent).
	if cl := NewFailureCache(kv, 0, false); cl.ttl != defaultFailureTTL {
		t.Fatalf("ttl<=0 should clamp to default %v, got %v", defaultFailureTTL, cl.ttl)
	}

	// No jitter: exact TTL.
	fc := NewFailureCache(kv, 2*time.Second, false)
	if err := fc.Put(ctx, key, &FailureEntry{Status: 503, Body: []byte("busy"), CType: "text/plain"}); err != nil {
		t.Fatal(err)
	}
	if kv.lastTTL != 2*time.Second {
		t.Fatalf("no-jitter TTL = %v, want 2s", kv.lastTTL)
	}
	got, ok, err := fc.Get(ctx, key)
	if err != nil || !ok {
		t.Fatalf("expected hit: ok=%v err=%v", ok, err)
	}
	if got.Status != 503 || string(got.Body) != "busy" || got.CType != "text/plain" {
		t.Fatalf("round-trip mismatch: %+v", got)
	}

	// Jitter: TTL within [ttl, 1.5*ttl].
	fj := NewFailureCache(kv, 2*time.Second, true)
	for i := 0; i < 50; i++ {
		_ = fj.Put(ctx, key, &FailureEntry{Status: 503})
		if kv.lastTTL < 2*time.Second || kv.lastTTL > 3*time.Second {
			t.Fatalf("jittered TTL %v outside [2s,3s]", kv.lastTTL)
		}
	}

	// Corrupt entry -> miss, no error.
	_ = kv.Set(ctx, key, []byte("{not json"), time.Second)
	if _, ok, err := fc.Get(ctx, key); ok || err != nil {
		t.Fatalf("corrupt entry should be a clean miss: ok=%v err=%v", ok, err)
	}

	// Tenant scoping: a different tenant's key never collides.
	if FailureKey("t1", "openai-chat", "gpt-4o", "abc123") == FailureKey("t2", "openai-chat", "gpt-4o", "abc123") {
		t.Fatal("failure keys must be tenant-scoped")
	}
	// Model scoping: same tenant+provider+body but different model (the Gemini
	// URL-path-model case) must NOT collide, or a 429 for one model would mask
	// another model's traffic.
	if FailureKey("t1", "gemini", "gemini-3-flash", "samebody") == FailureKey("t1", "gemini", "gemini-3-pro", "samebody") {
		t.Fatal("failure keys must be model-scoped (Gemini model lives outside the body)")
	}
}
