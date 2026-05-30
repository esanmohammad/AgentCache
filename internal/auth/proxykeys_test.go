package auth

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"sync"
	"testing"
	"time"
)

// memKV is a synchronous in-memory store.KV for key-store tests.
type memKV struct {
	mu sync.Mutex
	m  map[string][]byte
}

func newMemKV() *memKV { return &memKV{m: map[string][]byte{}} }
func (k *memKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}
func (k *memKV) Set(_ context.Context, key string, val []byte, _ time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.m[key] = append([]byte(nil), val...)
	return nil
}
func (k *memKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

func TestKeyStore_PutGetDelete(t *testing.T) {
	ctx := context.Background()
	kv := newMemKV()
	ks := NewKeyStore(kv)

	rec := Record{Tenant: "acme", UpstreamKey: "sk-real-123", QuotaPerMin: 60}
	if err := ks.Put(ctx, "pxk-abc", rec); err != nil {
		t.Fatal(err)
	}
	got, ok, err := ks.Get(ctx, "pxk-abc")
	if err != nil || !ok {
		t.Fatalf("get: ok=%v err=%v", ok, err)
	}
	if got != rec {
		t.Fatalf("round-trip mismatch: got %+v want %+v", got, rec)
	}

	// The plaintext proxy key is never used as the backend key (only its digest).
	kv.mu.Lock()
	_, rawPresent := kv.m["pxk-abc"]
	kv.mu.Unlock()
	if rawPresent {
		t.Fatal("proxy key stored under its plaintext value; must be hashed")
	}

	// Unknown key -> clean miss.
	if _, ok, _ := ks.Get(ctx, "nope"); ok {
		t.Fatal("unknown key should miss")
	}
	// Delete revokes.
	if err := ks.Delete(ctx, "pxk-abc"); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := ks.Get(ctx, "pxk-abc"); ok {
		t.Fatal("deleted key should miss")
	}
}

func TestProxyKeyAuth_Resolve(t *testing.T) {
	ctx := context.Background()
	ks := NewKeyStore(newMemKV())
	_ = ks.Put(ctx, "pxk-acme", Record{Tenant: "acme", UpstreamKey: "sk-real", QuotaPerMin: 10})
	a := NewProxyKeyAuth(ks)

	// Known key in Authorization -> resolves to the record's tenant + upstream key.
	r, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	r.Header.Set("Authorization", "Bearer pxk-acme")
	id, err := a.Authenticate(r)
	if err != nil {
		t.Fatal(err)
	}
	if id.Tenant != "acme" || id.UpstreamKey != "sk-real" || id.QuotaPerMin != 10 {
		t.Fatalf("identity = %+v", id)
	}

	// No credential -> ErrNoCredentials.
	r2, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	if _, err := a.Authenticate(r2); !errors.Is(err, ErrNoCredentials) {
		t.Fatalf("missing cred: err = %v, want ErrNoCredentials", err)
	}

	// Unknown key -> ErrUnknownKey (so the proxy returns 401, not a tenant).
	r3, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	r3.Header.Set("Authorization", "Bearer not-a-minted-key")
	if _, err := a.Authenticate(r3); !errors.Is(err, ErrUnknownKey) {
		t.Fatalf("unknown key: err = %v, want ErrUnknownKey", err)
	}
}

func TestPassthroughAuth_DerivesTenantNoQuota(t *testing.T) {
	a := PassthroughAuth{}
	r, _ := http.NewRequest(http.MethodPost, "/v1/messages", nil)
	r.Header.Set("x-api-key", "sk-ant-xyz")
	id, err := a.Authenticate(r)
	if err != nil {
		t.Fatal(err)
	}
	if id.UpstreamKey != "sk-ant-xyz" {
		t.Fatalf("passthrough must forward the client key verbatim, got %q", id.UpstreamKey)
	}
	if id.Tenant != TenantFromKey("sk-ant-xyz") {
		t.Fatalf("tenant not derived from key: %q", id.Tenant)
	}
	if id.QuotaPerMin != 0 {
		t.Fatalf("passthrough must impose no quota, got %d", id.QuotaPerMin)
	}
}

func TestInjectCredential_RewritesTheClientsSlot(t *testing.T) {
	const up = "sk-UPSTREAM"

	// Authorization bearer slot.
	h := http.Header{}
	h.Set("Authorization", "Bearer pxk-client")
	if changed := InjectCredential(h, url.Values{}, up); changed {
		t.Fatal("Authorization rewrite should not report a query change")
	}
	if h.Get("Authorization") != "Bearer "+up {
		t.Fatalf("Authorization = %q", h.Get("Authorization"))
	}

	// x-api-key slot (Anthropic).
	h = http.Header{}
	h.Set("x-api-key", "pxk-client")
	InjectCredential(h, url.Values{}, up)
	if h.Get("x-api-key") != up {
		t.Fatalf("x-api-key = %q", h.Get("x-api-key"))
	}

	// x-goog-api-key slot (Gemini header).
	h = http.Header{}
	h.Set("x-goog-api-key", "pxk-client")
	InjectCredential(h, url.Values{}, up)
	if h.Get("x-goog-api-key") != up {
		t.Fatalf("x-goog-api-key = %q", h.Get("x-goog-api-key"))
	}

	// ?key= query slot (Gemini query) -> reports a query change.
	q := url.Values{}
	q.Set("key", "pxk-client")
	q.Set("alt", "sse")
	if changed := InjectCredential(http.Header{}, q, up); !changed {
		t.Fatal("query rewrite should report changed=true")
	}
	if q.Get("key") != up || q.Get("alt") != "sse" {
		t.Fatalf("query after inject: key=%q alt=%q", q.Get("key"), q.Get("alt"))
	}

	// No slot at all -> defaults to Authorization.
	h = http.Header{}
	InjectCredential(h, url.Values{}, up)
	if h.Get("Authorization") != "Bearer "+up {
		t.Fatalf("default slot: Authorization = %q", h.Get("Authorization"))
	}
}

// TestInjectCredential_RewritesEverySlot is the regression test for the M9
// review's HIGH finding: a client may present its credential in more than one
// slot, and rewriting only the first would forward the proxy key upstream in the
// others. Every populated slot must end up holding the upstream key; none may
// retain the client-presented value.
func TestInjectCredential_RewritesEverySlot(t *testing.T) {
	const client = "pxk-CLIENT"
	const up = "sk-UPSTREAM"

	// Two header slots populated at once: both must be rewritten.
	h := http.Header{}
	h.Set("Authorization", "Bearer "+client)
	h.Set("x-api-key", client)
	InjectCredential(h, url.Values{}, up)
	if h.Get("Authorization") != "Bearer "+up {
		t.Fatalf("Authorization not rewritten: %q", h.Get("Authorization"))
	}
	if h.Get("x-api-key") != up {
		t.Fatalf("second slot x-api-key still holds the client key: %q (PROXY KEY LEAK)", h.Get("x-api-key"))
	}

	// Gemini header + query slot at once: both must be rewritten, and the change
	// must be reported so the caller re-encodes the query.
	h = http.Header{}
	h.Set("x-goog-api-key", client)
	q := url.Values{}
	q.Set("key", client)
	if changed := InjectCredential(h, q, up); !changed {
		t.Fatal("query slot was present; changed must be true so the query is re-encoded")
	}
	if h.Get("x-goog-api-key") != up {
		t.Fatalf("x-goog-api-key not rewritten: %q", h.Get("x-goog-api-key"))
	}
	if q.Get("key") != up {
		t.Fatalf("?key= still holds the client key: %q (PROXY KEY LEAK)", q.Get("key"))
	}
}

// TestProxyKeyAuth_FailsClosedOnEmptyUpstream: a record with no upstream key must
// be rejected at mint time AND fail closed at authentication time, never allowing
// the client's proxy key to be forwarded upstream.
func TestProxyKeyAuth_FailsClosedOnEmptyUpstream(t *testing.T) {
	ctx := context.Background()
	kv := newMemKV()
	ks := NewKeyStore(kv)

	// Mint-time validation: Put rejects an empty upstream key.
	if err := ks.Put(ctx, "pxk-bad", Record{Tenant: "x"}); !errors.Is(err, ErrNoUpstreamKey) {
		t.Fatalf("Put with empty upstream key: err = %v, want ErrNoUpstreamKey", err)
	}

	// Defense in depth: even if such a record reaches the store by another path,
	// Authenticate fails closed. Write it directly, bypassing Put's validation.
	raw, _ := json.Marshal(Record{Tenant: "x", UpstreamKey: ""})
	_ = kv.Set(ctx, storeKey("pxk-bad"), raw, 0)
	r, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	r.Header.Set("Authorization", "Bearer pxk-bad")
	if _, err := NewProxyKeyAuth(ks).Authenticate(r); !errors.Is(err, ErrNoUpstreamKey) {
		t.Fatalf("Authenticate on empty-upstream record: err = %v, want ErrNoUpstreamKey (fail closed)", err)
	}
}

func TestQuotaLimiter_FixedWindow(t *testing.T) {
	q := NewQuotaLimiter(time.Minute)
	now := time.Unix(1000, 0)
	q.now = func() time.Time { return now }

	// limit<=0 -> unlimited.
	for i := 0; i < 100; i++ {
		if !q.Allow("t1", 0) {
			t.Fatal("limit 0 must be unlimited")
		}
	}

	// limit 3: first 3 allowed, 4th denied.
	for i := 0; i < 3; i++ {
		if !q.Allow("t2", 3) {
			t.Fatalf("request %d should be within quota", i)
		}
	}
	if q.Allow("t2", 3) {
		t.Fatal("4th request must exceed quota")
	}
	// Another tenant is independent.
	if !q.Allow("t3", 3) {
		t.Fatal("a different tenant must have its own budget")
	}
	// Window reset: advance past the window -> budget refreshes.
	now = now.Add(61 * time.Second)
	if !q.Allow("t2", 3) {
		t.Fatal("quota should reset after the window elapses")
	}
}

// TestKeyStore_RejectsColonTenant: a tenant containing the cache-key separator ':'
// is rejected at mint time, so it can never break the colon-joined tool-lane purge
// isolation (store.tenantOfKey). Regression for the M18 review finding.
func TestKeyStore_RejectsColonTenant(t *testing.T) {
	ctx := context.Background()
	ks := NewKeyStore(newMemKV())
	err := ks.Put(ctx, "pxk-1", Record{Tenant: "acme:evil", UpstreamKey: "sk-real"})
	if err == nil {
		t.Fatal("Put must reject a tenant containing ':'")
	}
	// A colon-free tenant is accepted.
	if err := ks.Put(ctx, "pxk-2", Record{Tenant: "acme", UpstreamKey: "sk-real"}); err != nil {
		t.Errorf("colon-free tenant must be accepted: %v", err)
	}
}
