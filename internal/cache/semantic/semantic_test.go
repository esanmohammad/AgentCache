package semantic

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/embed"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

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

// Scan makes memKV a store.Scanner so tests can exercise the real production purge
// path (store.KVPurger), which deletes the response bodies AND drops the in-memory
// vectors. Snapshots keys under lock, then visits them, so fn may Del without
// mutating the map mid-iteration.
func (k *memKV) Scan(_ context.Context, prefix string, fn func(key string) error) error {
	k.mu.Lock()
	keys := make([]string, 0, len(k.m))
	for key := range k.m {
		if len(key) >= len(prefix) && key[:len(prefix)] == prefix {
			keys = append(keys, key)
		}
	}
	k.mu.Unlock()
	for _, key := range keys {
		if err := fn(key); err != nil {
			return err
		}
	}
	return nil
}

func newPath(threshold float64) *Path {
	return New(embed.NewBag(384), func() store.VectorIndex { return store.NewBrute(384) }, newMemKV(), threshold, time.Minute)
}

// newPathKV builds a path over a caller-supplied kv so a test can also drive the kv
// (e.g. the production store.KVPurger) against the same store the path writes to.
func newPathKV(threshold float64, kv store.KV) *Path {
	return New(embed.NewBag(384), func() store.VectorIndex { return store.NewBrute(384) }, kv, threshold, time.Minute)
}

func req(tenant, model, text string) *provider.CanonicalRequest {
	return &provider.CanonicalRequest{
		Provider: provider.OpenAIChat,
		Model:    model,
		Tenant:   tenant,
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: text}}}},
		Raw:      []byte(fmt.Sprintf(`{"model":%q,"q":%q}`, model, text)),
	}
}

func resp(text string) *provider.CanonicalResponse {
	return &provider.CanonicalResponse{Model: "m", StopReason: "stop", Content: []provider.Block{{Kind: provider.BlockText, Text: text}}}
}

func TestSemantic_DuplicateHitsNearMissMisses(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	if p.Name() != cache.PathSemantic {
		t.Fatalf("Name = %q", p.Name())
	}

	stored := req("t1", "gpt-4o", "reset my password on the account portal")
	if err := p.Store(ctx, stored, resp("here is how to reset")); err != nil {
		t.Fatal(err)
	}

	// Duplicate query -> cosine 1.0 -> hit.
	got, hit, err := p.Lookup(ctx, req("t1", "gpt-4o", "reset my password on the account portal"))
	if err != nil || !hit {
		t.Fatalf("duplicate must hit: hit=%v err=%v", hit, err)
	}
	if got.Content[0].Text != "here is how to reset" {
		t.Fatalf("wrong response served: %+v", got.Content)
	}

	// Near-miss (only partial lexical overlap) -> below 0.9 -> miss.
	if _, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", "reset my email notification settings")); hit {
		t.Fatalf("near-miss must not hit at threshold 0.9")
	}

	// Unrelated -> miss.
	if _, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", "cancel the quarterly billing invoice")); hit {
		t.Fatalf("unrelated query must not hit")
	}
}

func TestSemantic_TenantIsolation(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	text := "summarize the onboarding document for new hires"
	if err := p.Store(ctx, req("tenantA", "gpt-4o", text), resp("A secret")); err != nil {
		t.Fatal(err)
	}
	// Same query, different tenant -> different namespace -> miss (no leak).
	if r, hit, _ := p.Lookup(ctx, req("tenantB", "gpt-4o", text)); hit {
		t.Fatalf("cross-tenant hit leaked: %+v", r)
	}
	// Same tenant still hits.
	if _, hit, _ := p.Lookup(ctx, req("tenantA", "gpt-4o", text)); !hit {
		t.Fatalf("same-tenant duplicate should hit")
	}
}

func TestSemantic_ModelIsolation(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	text := "translate this paragraph into French please"
	_ = p.Store(ctx, req("t1", "gpt-4o", text), resp("oui"))
	if _, hit, _ := p.Lookup(ctx, req("t1", "claude-opus-4-8", text)); hit {
		t.Fatalf("cross-model hit must not occur")
	}
}

func TestSemantic_ModelSeparatorNoCollision(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	text := "render the dashboard widget"
	// Two distinct models, one crafted to straddle the nsKey separator; they
	// must remain isolated (length-prefixed nsKey is injective).
	_ = p.Store(ctx, req("t1", "a|openai-chat|b", text), resp("model-A secret"))
	if r, hit, _ := p.Lookup(ctx, req("t1", "b", text)); hit {
		t.Fatalf("model separator collision leaked: %+v", r)
	}
	if _, hit, _ := p.Lookup(ctx, req("t1", "a|openai-chat|b", text)); !hit {
		t.Fatalf("same (tenant,provider,model) should still hit")
	}
}

func TestSemantic_ZeroQueryNeverHitsEvenAtZeroThreshold(t *testing.T) {
	ctx := context.Background()
	p := newPath(0) // pathological threshold
	_ = p.Store(ctx, req("t1", "gpt-4o", "some stored content here"), resp("arbitrary"))
	// A token-less query embeds to a zero vector (score 0); it must not serve
	// an arbitrary cached entry even though 0 >= threshold 0.
	if r, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", "!!! ??? ...")); hit {
		t.Fatalf("zero-similarity query served a false hit: %+v", r)
	}
}

func TestSemantic_EmptyNamespaceMisses(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	if _, hit, err := p.Lookup(ctx, req("t1", "gpt-4o", "anything at all")); err != nil || hit {
		t.Fatalf("lookup on empty index: hit=%v err=%v", hit, err)
	}
}

// TestSemantic_ConcurrentStoreLookupNoRace hammers Store and Lookup on the SAME
// namespace from many goroutines; run with -race it guards the per-corpus docs
// map against concurrent read/write.
func TestSemantic_ConcurrentStoreLookupNoRace(t *testing.T) {
	ctx := context.Background()
	p := NewHybrid(embed.NewBag(64), func() store.VectorIndex { return store.NewBrute(64) }, newMemKV(), 0.5, time.Minute, nil, 0)
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		i := i
		wg.Add(2)
		go func() {
			defer wg.Done()
			_ = p.Store(ctx, req("t1", "gpt-4o", fmt.Sprintf("query number %d about systems", i)), resp("r"))
		}()
		go func() {
			defer wg.Done()
			_, _, _ = p.Lookup(ctx, req("t1", "gpt-4o", fmt.Sprintf("query number %d about systems", i)))
		}()
	}
	wg.Wait()
}

// TestSemantic_RefuseLiveServeVetoesHitButShadowObserves is the M22.6 serve-time
// bag-baseline veto: with it on, Lookup NEVER serves a hit (even an exact one),
// but LookupScored (shadow) still finds the candidate so evidence accumulates.
func TestSemantic_RefuseLiveServeVetoesHitButShadowObserves(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	text := "how do I rotate my api credentials safely"
	if err := p.Store(ctx, req("t1", "gpt-4o", text), resp("rotate like so")); err != nil {
		t.Fatal(err)
	}
	// Sanity: without the veto an exact query hits.
	if _, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", text)); !hit {
		t.Fatal("precondition: exact query should hit without the veto")
	}

	p.SetRefuseLiveServe(true)
	if _, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", text)); hit {
		t.Errorf("refuseLiveServe must turn every Lookup into a miss")
	}
	// Shadow still observes the would-be candidate (so the lane keeps learning).
	if _, score, had, _ := p.LookupScored(ctx, req("t1", "gpt-4o", text)); !had || score <= 0 {
		t.Errorf("LookupScored must still find the candidate under the veto: had=%v score=%v", had, score)
	}
}

// TestSemantic_PurgeNamespacePrefix: dropping a tenant's namespace prefix removes
// its in-process vectors so a subsequent lookup misses, while another tenant's
// namespace is untouched (M18 purge).
func TestSemantic_PurgeNamespacePrefix(t *testing.T) {
	ctx := context.Background()
	// Drive the REAL admin purge (store.KVPurger), which both deletes the response
	// bodies (the exact-match path reads these directly from the KV) AND drops the
	// in-memory vectors (via the path's PurgeNamespacePrefix hook). Purging only the
	// in-memory vectors is NOT sufficient now that the exact-match fast path serves a
	// byte-identical repeat straight from the KV — so the test must model the full
	// production purge to assert the post-purge no-serve guarantee.
	kv := newMemKV()
	p := newPathKV(0.9, kv)
	purger := store.NewKVPurger(kv, p)
	text := "rotate my api credentials safely"
	if err := p.Store(ctx, req("acme", "gpt-4o", text), resp("ok")); err != nil {
		t.Fatal(err)
	}
	if err := p.Store(ctx, req("globex", "gpt-4o", text), resp("ok")); err != nil {
		t.Fatal(err)
	}
	if _, hit, _ := p.Lookup(ctx, req("acme", "gpt-4o", text)); !hit {
		t.Fatal("precondition: acme should hit before purge")
	}

	n, err := purger.PurgeTenant(ctx, "acme")
	if err != nil {
		t.Fatalf("purge acme: %v", err)
	}
	if n < 1 {
		t.Errorf("expected to purge >=1 acme body, got %d", n)
	}
	// Exact-match path must also miss after the purge: the body is gone from the KV
	// AND the vector is gone from memory.
	if _, hit, _ := p.Lookup(ctx, req("acme", "gpt-4o", text)); hit {
		t.Error("acme served from cache after its tenant was purged")
	}
	// globex is untouched (tenant isolation: the purge never crosses tenants).
	if _, hit, _ := p.Lookup(ctx, req("globex", "gpt-4o", text)); !hit {
		t.Error("globex wrongly purged (isolation)")
	}
}
