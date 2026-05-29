package store

import (
	"context"
	"sync"
	"testing"
	"time"
)

// fakeKV is a synchronous in-memory KV used as the per-instance L1 in distributed
// tests (unlike ristretto, its Del takes effect immediately, so invalidation
// propagation can be asserted without races against an async eviction buffer).
type fakeKV struct {
	mu sync.Mutex
	m  map[string][]byte
}

func newFakeKV() *fakeKV { return &fakeKV{m: map[string][]byte{}} }
func (k *fakeKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}
func (k *fakeKV) Set(_ context.Context, key string, val []byte, _ time.Duration) error {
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

// eventually polls cond until it is true or the deadline passes.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("condition never held: %s", what)
}

func TestRedisBus_PubSub(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, c := newMiniRedis(t)
	bus := NewRedisBus(c)
	t.Cleanup(func() { _ = bus.Close() })

	var mu sync.Mutex
	var got []string
	if err := bus.Subscribe(ctx, "ch", func(m string) {
		mu.Lock()
		got = append(got, m)
		mu.Unlock()
	}); err != nil {
		t.Fatal(err)
	}
	if err := bus.Publish(ctx, "ch", "hello"); err != nil {
		t.Fatal(err)
	}
	eventually(t, "subscriber receives published message", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(got) == 1 && got[0] == "hello"
	})
}

// TestDistributed_WriteOnAHitOnB is the core M9 distributed AC for the exact
// (shared-L2) lane: a value written by one instance is served by another.
// Invalidation then propagates: a delete on A drops B's stale L1 copy.
func TestDistributed_WriteOnAHitOnB(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, c := newMiniRedis(t)
	shared := NewRedisFromClient(c) // the shared L2 both instances point at

	a := NewDistributed(newFakeKV(), shared, NewRedisBus(c))
	b := NewDistributed(newFakeKV(), shared, NewRedisBus(c))
	if err := b.Listen(ctx); err != nil { // B consumes invalidations from A
		t.Fatal(err)
	}

	// Write on A -> visible on B via the shared L2.
	if err := a.Set(ctx, "k", []byte("v1"), time.Minute); err != nil {
		t.Fatal(err)
	}
	if v, ok, _ := b.Get(ctx, "k"); !ok || string(v) != "v1" {
		t.Fatalf("write on A not visible on B: ok=%v v=%q", ok, v)
	}
	// Populate B's local L1 so there is a stale copy to invalidate.
	if err := b.Set(ctx, "k", []byte("v1"), time.Minute); err != nil {
		t.Fatal(err)
	}

	// Delete on A -> B's L1 copy is evicted via the invalidation broadcast, and
	// the shared L2 entry is gone, so B now misses.
	if err := a.Del(ctx, "k"); err != nil {
		t.Fatal(err)
	}
	eventually(t, "invalidation propagates to B", func() bool {
		_, ok, _ := b.Get(ctx, "k")
		return !ok
	})
}

func TestRedisVectorReplicator_ReplicateHydratePush(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, c := newMiniRedis(t)
	bus := NewRedisBus(c)
	t.Cleanup(func() { _ = bus.Close() })
	repl := NewRedisVectorReplicator(c, bus)

	// A push subscriber (as the semantic lane would wire via Inject).
	var mu sync.Mutex
	pushed := map[string][]float32{}
	if err := repl.Listen(ctx, func(id string, vec []float32, _ map[string]string) {
		mu.Lock()
		pushed[id] = vec
		mu.Unlock()
	}); err != nil {
		t.Fatal(err)
	}

	id := "5:t_abc8:openai-c5:gpt4o0:#deadbeef"
	vec := []float32{0.1, 0.2, 0.3}
	meta := map[string]string{"tenant": "t_abc", "model": "gpt4o"}
	repl.Replicate(id, vec, meta, time.Minute) // asynchronous

	// Hydrate the namespace on a "peer": the vector is loaded back. Replicate is
	// async, so poll until the persisted vector is visible.
	ns := nsOfID(id)
	eventually(t, "hydrate returns the replicated vector", func() bool {
		loaded := map[string][]float32{}
		if err := repl.Hydrate(ctx, ns, func(gid string, gvec []float32, _ map[string]string) {
			loaded[gid] = gvec
		}); err != nil {
			return false
		}
		return len(loaded[id]) == 3 && loaded[id][0] == 0.1
	})

	// The push broadcast reaches the subscriber too.
	eventually(t, "vec.add push delivered", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(pushed[id]) == 3
	})
}

func TestNsOfID(t *testing.T) {
	// hash has no '#', so the last '#' is the ns/hash separator even when the ns
	// itself contains '#'.
	cases := map[string]string{
		"ns#hash":      "ns",
		"a#b#hash":     "a#b",
		"nohashsuffix": "nohashsuffix",
	}
	for id, want := range cases {
		if got := nsOfID(id); got != want {
			t.Errorf("nsOfID(%q) = %q, want %q", id, got, want)
		}
	}
}
