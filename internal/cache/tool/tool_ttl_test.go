package tool

import (
	"context"
	"sync"
	"testing"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// ttlKV records the TTL passed to the most recent Set.
type ttlKV struct {
	mu      sync.Mutex
	lastTTL time.Duration
	m       map[string][]byte
}

func newTTLKV() *ttlKV { return &ttlKV{m: map[string][]byte{}} }

func (k *ttlKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}

func (k *ttlKV) Set(_ context.Context, key string, val []byte, ttl time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.lastTTL = ttl
	k.m[key] = val
	return nil
}

func (k *ttlKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

var _ store.KV = (*ttlKV)(nil)

// fakeTTLController returns a fixed sentinel TTL and records the Route it saw.
type fakeTTLController struct {
	sentinel time.Duration
	gotRoute cache.Route
}

func (f *fakeTTLController) TTLFor(route cache.Route, _ time.Duration) time.Duration {
	f.gotRoute = route
	return f.sentinel
}

// TestToolTTLController proves the configured base TTL reaches KV.Set when no
// controller is wired, and that a wired controller's value reaches Set with a
// faithfully-mapped (PathTool + provider/model/tenant) Route.
func TestToolTTLController(t *testing.T) {
	ctx := context.Background()
	req := sampleReq()
	resp := &provider.CanonicalResponse{Model: req.Model}
	base := 5 * time.Minute

	// No controller: the static base TTL reaches Set.
	kv1 := newTTLKV()
	p1 := New(kv1, base)
	if err := p1.Store(ctx, req, resp); err != nil {
		t.Fatalf("store (no controller): %v", err)
	}
	if kv1.lastTTL != base {
		t.Errorf("no-controller ttl = %v, want base %v", kv1.lastTTL, base)
	}

	// With a controller: its TTL reaches Set and the Route is faithfully mapped.
	kv2 := newTTLKV()
	p2 := New(kv2, base)
	ctl := &fakeTTLController{sentinel: 42 * time.Second}
	p2.SetTTLController(ctl)
	if err := p2.Store(ctx, req, resp); err != nil {
		t.Fatalf("store (controller): %v", err)
	}
	if kv2.lastTTL != ctl.sentinel {
		t.Errorf("controller ttl = %v, want sentinel %v", kv2.lastTTL, ctl.sentinel)
	}
	want := cache.Route{Path: cache.PathTool, Provider: string(req.Provider), Model: req.Model, Tenant: req.Tenant}
	if ctl.gotRoute != want {
		t.Errorf("controller saw route %+v, want %+v", ctl.gotRoute, want)
	}
}
