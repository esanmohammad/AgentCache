package semantic

import (
	"context"
	"sync"
	"testing"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/embed"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// ttlRecKV records the TTL passed to the most recent Set.
type ttlRecKV struct {
	mu      sync.Mutex
	lastTTL time.Duration
	m       map[string][]byte
}

func newTTLRecKV() *ttlRecKV { return &ttlRecKV{m: map[string][]byte{}} }

func (k *ttlRecKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}

func (k *ttlRecKV) Set(_ context.Context, key string, val []byte, ttl time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.lastTTL = ttl
	k.m[key] = val
	return nil
}

func (k *ttlRecKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

var _ store.KV = (*ttlRecKV)(nil)

// ttlRecDist records the TTL passed to Replicate.
type ttlRecDist struct {
	mu      sync.Mutex
	lastTTL time.Duration
	called  bool
}

func (d *ttlRecDist) Replicate(_ string, _ []float32, _ map[string]string, ttl time.Duration) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.lastTTL = ttl
	d.called = true
}

func (d *ttlRecDist) Hydrate(_ context.Context, _ string, _ func(string, []float32, map[string]string)) error {
	return nil
}

type ttlRecController struct {
	sentinel time.Duration
	gotRoute cache.Route
}

func (c *ttlRecController) TTLFor(route cache.Route, _ time.Duration) time.Duration {
	c.gotRoute = route
	return c.sentinel
}

func ttlSampleReq() *provider.CanonicalRequest {
	return &provider.CanonicalRequest{
		Provider: provider.Anthropic,
		Model:    "opus-4-8",
		Tenant:   "t1",
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: "capital of France?"}}},
		},
	}
}

// TestSemanticTTLControllerReachesBodyAndVector proves the per-route TTL reaches
// BOTH the body Set and the vector Replicate (the expire-together invariant), and
// that the controller sees a faithfully-mapped (PathSemantic + tenant) Route.
func TestSemanticTTLControllerReachesBodyAndVector(t *testing.T) {
	ctx := context.Background()
	dim := 64
	base := 30 * time.Minute
	req := ttlSampleReq()
	resp := &provider.CanonicalResponse{Model: req.Model}
	idx := func() store.VectorIndex { return store.NewBrute(dim) }

	// No controller: the static base TTL reaches both the body and the vector.
	kv1 := newTTLRecKV()
	d1 := &ttlRecDist{}
	p1 := New(embed.NewBag(dim), idx, kv1, 0, base)
	p1.SetDistributor(d1)
	if err := p1.Store(ctx, req, resp); err != nil {
		t.Fatalf("store (no controller): %v", err)
	}
	if kv1.lastTTL != base {
		t.Errorf("no-controller body ttl = %v, want base %v", kv1.lastTTL, base)
	}
	if !d1.called || d1.lastTTL != base {
		t.Errorf("no-controller vector ttl = %v (called=%v), want base %v", d1.lastTTL, d1.called, base)
	}

	// With a controller: its TTL reaches both, keeping body and vector aligned.
	kv2 := newTTLRecKV()
	d2 := &ttlRecDist{}
	p2 := New(embed.NewBag(dim), idx, kv2, 0, base)
	p2.SetDistributor(d2)
	ctl := &ttlRecController{sentinel: 90 * time.Second}
	p2.SetTTLController(ctl)
	if err := p2.Store(ctx, req, resp); err != nil {
		t.Fatalf("store (controller): %v", err)
	}
	if kv2.lastTTL != ctl.sentinel {
		t.Errorf("controller body ttl = %v, want sentinel %v", kv2.lastTTL, ctl.sentinel)
	}
	if d2.lastTTL != ctl.sentinel {
		t.Errorf("controller vector ttl = %v, want sentinel %v (body and vector must expire together)", d2.lastTTL, ctl.sentinel)
	}
	want := cache.Route{Path: cache.PathSemantic, Provider: string(req.Provider), Model: req.Model, Tenant: req.Tenant}
	if ctl.gotRoute != want {
		t.Errorf("controller saw route %+v, want %+v", ctl.gotRoute, want)
	}
}
