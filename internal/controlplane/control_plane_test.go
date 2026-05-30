package controlplane

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"strings"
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

// Scan makes fakeKV a store.Scanner so the per-route Load (M24) can enumerate the
// control-plane keys. Keys are snapshotted under the lock and fn is called outside
// it (so fn may call back into Get/Del), per the Scanner contract.
func (k *fakeKV) Scan(_ context.Context, prefix string, fn func(key string) error) error {
	k.mu.Lock()
	var keys []string
	for key := range k.m {
		if strings.HasPrefix(key, prefix) {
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

// noScanKV is a store.KV that is deliberately NOT a Scanner, to assert Load fails
// loud (so Hydrate falls back to config defaults) rather than silently losing
// state. It embeds *fakeKV (so Get/Set/Del promote) and shadows Scan with a
// non-matching signature, so it does not satisfy store.Scanner.
type noScanKV struct{ *fakeKV }

func (noScanKV) Scan() {}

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
// registry persists the changed route under its own per-route key (Load round-trips
// it) and broadcasts the single delta. The persisted event carries a nonzero
// version (M24).
func TestApplyPersistsAndBroadcasts(t *testing.T) {
	kv, bus := newFakeKV(), &fakeBus{}
	m := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive})
	cp := New(kv, bus, m, testLog())
	m.SetControlPlane(cp)

	m.Set(cache.PathTool, "anthropic", "acme", cache.ModeShadow)

	// Persisted under the route's own key (not a whole-registry snapshot).
	routeKey := routeStateKey(cache.ModeEvent{Op: cache.OpSet, Path: cache.PathTool, Provider: "anthropic", Tenant: "acme"})
	if _, ok, _ := kv.Get(context.Background(), routeKey); !ok {
		t.Fatalf("Apply did not persist the route under %q", routeKey)
	}
	events, err := cp.Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if !hasOverride(events, cache.PathTool, "anthropic", "acme", cache.ModeShadow) {
		t.Errorf("persisted events missing the override: %+v", events)
	}
	for _, e := range events {
		if e.Op == cache.OpSet && e.Ver == 0 {
			t.Errorf("persisted event carries no version: %+v", e)
		}
	}
	// Broadcast: exactly one delta published.
	if n := bus.pubCount(); n != 1 {
		t.Errorf("published %d deltas, want 1", n)
	}
}

// TestLoadMissingCorruptAndNoScan: an empty store hydrates to nothing; a corrupt
// per-route value is skipped (one bad key must not lose every other override); a
// non-Scanner durable tier fails loud so Hydrate falls back to config defaults.
func TestLoadMissingCorruptAndNoScan(t *testing.T) {
	kv := newFakeKV()
	cp := New(kv, nil, cache.NewModes(nil), testLog())

	// Missing keys -> (nil, nil): a fresh deployment, not an error.
	if events, err := cp.Load(); err != nil || events != nil {
		t.Fatalf("Load on empty store = (%v, %v), want (nil, nil)", events, err)
	}

	// One good route + one corrupt value under the route prefix: Load returns the
	// good event and SKIPS the corrupt one (logged), never erroring out wholesale.
	good := routeStateKey(cache.ModeEvent{Op: cache.OpSet, Path: cache.PathTool, Provider: "p", Tenant: "good"})
	_ = kv.Set(context.Background(), good, []byte("00000000000000000001:\n{\"op\":\"set\",\"path\":\"tool\",\"provider\":\"p\",\"tenant\":\"good\",\"mode\":\"shadow\",\"ver\":1}"), 0)
	_ = kv.Set(context.Background(), routeKeyPrefix+"garbage", []byte("no-newline-no-header"), 0)
	events, err := cp.Load()
	if err != nil {
		t.Fatalf("Load with one corrupt key should not error: %v", err)
	}
	if !hasOverride(events, cache.PathTool, "p", "good", cache.ModeShadow) {
		t.Errorf("corrupt sibling key dropped the good override: %+v", events)
	}

	// A durable tier that cannot Scan must fail loud (caller falls back to defaults).
	cpNoScan := New(noScanKV{newFakeKV()}, nil, cache.NewModes(nil), testLog())
	if _, err := cpNoScan.Load(); err == nil {
		t.Fatal("Load on a non-Scanner KV should error so Hydrate can fall back")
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

// TestDurableConvergenceAcrossNodes (M24) is the durable half of consensus-lite on
// a shared Redis tier. Two nodes persist concurrently:
//   - each writes its OWN route — and a freshly-hydrated node C sees BOTH, proving
//     the M17 bug is gone (per-route keys: no node's write drops another's route).
//   - both write ONE shared route with different values — the durable winner is the
//     greater (Ver, Origin), so C recovers the converged value, not whoever's blind
//     write landed last.
func TestDurableConvergenceAcrossNodes(t *testing.T) {
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatalf("miniredis: %v", err)
	}
	t.Cleanup(mr.Close)
	client := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = client.Close() })
	kv := store.NewRedisFromClient(client) // shared durable store (a VersionedKV)

	defaults := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeOff, cache.PathSemantic: cache.ModeOff}

	mA := cache.NewModes(defaults)
	mA.SetNodeID("nodeA")
	mA.SetControlPlane(New(kv, nil, mA, testLog()))

	mB := cache.NewModes(defaults)
	mB.SetNodeID("nodeB")
	mB.SetControlPlane(New(kv, nil, mB, testLog()))

	// Each node writes its own distinct route...
	mA.Set(cache.PathTool, "anthropic", "acme", cache.ModeShadow)
	mB.Set(cache.PathTool, "anthropic", "bravo", cache.ModeLive)
	// ...and both write ONE shared route with conflicting values. Both reach version
	// 2 locally (their second mutation); origin "nodeB" > "nodeA" breaks the tie, so
	// nodeB's value (live) must be the durable winner regardless of write order.
	mA.Set(cache.PathSemantic, "g", "shared", cache.ModeShadow)
	mB.Set(cache.PathSemantic, "g", "shared", cache.ModeLive)

	// Node C starts fresh and hydrates from the shared store.
	mC := cache.NewModes(defaults)
	cpC := New(kv, nil, mC, testLog())
	mC.SetControlPlane(cpC)
	if err := mC.Hydrate(); err != nil {
		t.Fatalf("C hydrate: %v", err)
	}

	if got := mC.Mode(cache.PathTool, "anthropic", "acme"); got != cache.ModeShadow {
		t.Errorf("node A's route lost: acme = %q, want shadow (per-route keys must not drop it)", got)
	}
	if got := mC.Mode(cache.PathTool, "anthropic", "bravo"); got != cache.ModeLive {
		t.Errorf("node B's route lost: bravo = %q, want live (A's writes must not overwrite B's route)", got)
	}
	if got := mC.Mode(cache.PathSemantic, "g", "shared"); got != cache.ModeLive {
		t.Errorf("shared route did not converge to the greater version: %q, want live (nodeB wins the tie)", got)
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
