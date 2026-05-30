package controlplane

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"

	"agentcache/internal/cache"
	"agentcache/internal/store"
)

func testLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// fakeKV is an in-memory store.KV; setErr forces Set to fail (best-effort test).
type fakeKV struct {
	mu     sync.Mutex
	m      map[string][]byte
	setErr error
}

func newFakeKV() *fakeKV { return &fakeKV{m: map[string][]byte{}} }
func (k *fakeKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}
func (k *fakeKV) Set(_ context.Context, key string, val []byte, _ time.Duration) error {
	if k.setErr != nil {
		return k.setErr
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	k.m[key] = append([]byte(nil), val...)
	return nil
}
func (k *fakeKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

// fakeBus fans Publish out to every Subscribe handler synchronously, simulating
// pub/sub loopback (the publisher also receives its own message).
type fakeBus struct {
	mu       sync.Mutex
	handlers []func(string)
	pubs     []string
}

func (b *fakeBus) Publish(_ context.Context, _, message string) error {
	b.mu.Lock()
	b.pubs = append(b.pubs, message)
	hs := append([]func(string){}, b.handlers...)
	b.mu.Unlock()
	for _, h := range hs {
		h(message)
	}
	return nil
}
func (b *fakeBus) Subscribe(_ context.Context, _ string, handler func(string)) error {
	b.mu.Lock()
	b.handlers = append(b.handlers, handler)
	b.mu.Unlock()
	return nil
}
func (b *fakeBus) Close() error { return nil }
func (b *fakeBus) pubCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.pubs)
}

// TestApplyPersistsAndBroadcasts: a local mutation through a control-plane-backed
// registry persists the full snapshot (Load round-trips it) and broadcasts the
// single delta.
func TestApplyPersistsAndBroadcasts(t *testing.T) {
	kv, bus := newFakeKV(), &fakeBus{}
	m := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive})
	cp := New(kv, bus, m, testLog())
	m.SetControlPlane(cp)

	m.Set(cache.PathTool, "anthropic", "acme", cache.ModeShadow)

	// Persisted: a fresh registry hydrated from the same kv sees the override.
	if _, ok, _ := kv.Get(context.Background(), stateKey); !ok {
		t.Fatal("Apply did not persist the snapshot")
	}
	events, err := cp.Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if !hasOverride(events, cache.PathTool, "anthropic", "acme", cache.ModeShadow) {
		t.Errorf("persisted events missing the override: %+v", events)
	}
	// Broadcast: exactly one delta published.
	if n := bus.pubCount(); n != 1 {
		t.Errorf("published %d deltas, want 1", n)
	}
}

func TestLoadMissingAndVersion(t *testing.T) {
	kv := newFakeKV()
	cp := New(kv, nil, cache.NewModes(nil), testLog())

	// Missing key -> (nil, nil): a fresh deployment, not an error.
	if events, err := cp.Load(); err != nil || events != nil {
		t.Fatalf("Load on empty store = (%v, %v), want (nil, nil)", events, err)
	}
	// Corrupt/garbage blob -> decode error (caller falls back to defaults).
	_ = kv.Set(context.Background(), stateKey, []byte("not json"), 0)
	if _, err := cp.Load(); err == nil {
		t.Fatal("Load should error on a corrupt blob")
	}
}

// TestListenAppliesRemoteNoLoop: node A's change reaches node B via the bus and is
// applied locally on B, and the received delta does NOT echo back (no loop).
func TestListenAppliesRemoteNoLoop(t *testing.T) {
	kv, bus := newFakeKV(), &fakeBus{}
	mA := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive})
	cpA := New(kv, bus, mA, testLog())
	mA.SetControlPlane(cpA)

	mB := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive})
	cpB := New(kv, bus, mB, testLog())
	mB.SetControlPlane(cpB)
	if err := cpB.Listen(context.Background()); err != nil {
		t.Fatal(err)
	}

	mA.Set(cache.PathTool, "anthropic", "acme", cache.ModeShadow)

	if got := mB.Mode(cache.PathTool, "anthropic", "acme"); got != cache.ModeShadow {
		t.Errorf("peer B did not receive the delta: got %q, want shadow", got)
	}
	// Isolation: an untouched tenant on B keeps its default.
	if got := mB.Mode(cache.PathTool, "anthropic", "other"); got != cache.ModeLive {
		t.Errorf("peer B isolation breach: other-tenant = %q, want live", got)
	}
	// No loop: only A's single publish exists; B applied via ApplyRemote (no
	// re-publish). (B has no control plane that broadcasts on remote apply.)
	if n := bus.pubCount(); n != 1 {
		t.Errorf("bus saw %d publishes, want 1 (received delta must not echo)", n)
	}
}

// TestApplyBestEffortOnKVError: a persist failure must not panic or block; the
// in-memory mutation still stands.
func TestApplyBestEffortOnKVError(t *testing.T) {
	kv := newFakeKV()
	kv.setErr = errors.New("backend down")
	m := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive})
	cp := New(kv, nil, m, testLog())
	m.SetControlPlane(cp)

	m.Set(cache.PathTool, "anthropic", "acme", cache.ModeShadow) // must not panic
	if got := m.Mode(cache.PathTool, "anthropic", "acme"); got != cache.ModeShadow {
		t.Errorf("in-memory change lost on persist failure: %q", got)
	}
}

// TestClusterE2EMiniredis exercises the real RedisBus + Redis KV over miniredis:
// a demotion on node A propagates to node B (no loop, isolation preserved), and a
// freshly-started node C recovers the same state by hydrating the shared store.
func TestClusterE2EMiniredis(t *testing.T) {
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatalf("miniredis: %v", err)
	}
	t.Cleanup(mr.Close)
	client := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = client.Close() })
	kv := store.NewRedisFromClient(client) // shared durable store

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	defaults := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive}

	mA := cache.NewModes(defaults)
	cpA := New(kv, store.NewRedisBus(client), mA, testLog())
	mA.SetControlPlane(cpA)

	mB := cache.NewModes(defaults)
	busB := store.NewRedisBus(client)
	cpB := New(kv, busB, mB, testLog())
	mB.SetControlPlane(cpB)
	if err := cpB.Listen(ctx); err != nil {
		t.Fatal(err)
	}

	// A demotes acme's tool route -> persisted to shared redis + broadcast.
	mA.Set(cache.PathTool, "anthropic", "acme", cache.ModeShadow)

	eventually(t, "delta propagates to peer B", func() bool {
		return mB.Mode(cache.PathTool, "anthropic", "acme") == cache.ModeShadow
	})
	// Isolation across the cluster: B's other tenant keeps the live default.
	if got := mB.Mode(cache.PathTool, "anthropic", "other"); got != cache.ModeLive {
		t.Errorf("cluster isolation breach on B: other = %q, want live", got)
	}

	// Node C starts fresh and recovers the state by hydrating the shared store.
	mC := cache.NewModes(defaults)
	cpC := New(kv, store.NewRedisBus(client), mC, testLog())
	mC.SetControlPlane(cpC)
	if err := mC.Hydrate(); err != nil {
		t.Fatalf("C hydrate: %v", err)
	}
	if got := mC.Mode(cache.PathTool, "anthropic", "acme"); got != cache.ModeShadow {
		t.Errorf("restarted node C did not recover the demotion: %q, want shadow", got)
	}
	if got := mC.Mode(cache.PathTool, "anthropic", "other"); got != cache.ModeLive {
		t.Errorf("node C isolation: other = %q, want live", got)
	}
}

func hasOverride(events []cache.ModeEvent, path cache.Name, provider, tenant string, mode cache.Mode) bool {
	for _, e := range events {
		if e.Op == cache.OpSet && e.Path == path && e.Provider == provider && e.Tenant == tenant && e.Mode == mode {
			return true
		}
	}
	return false
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("condition never held: %s", what)
}
