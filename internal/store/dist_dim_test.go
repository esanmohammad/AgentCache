package store

import (
	"context"
	"encoding/json"
	"sync"
	"testing"
	"time"
)

// TestHydrateRefusesForeignEmbedder (M22.9): a namespace stamped by a peer running
// a DIFFERENT embedder identity is refused on hydration (error + nothing added),
// so incompatible vectors never corrupt the local index — fail toward empty.
func TestHydrateRefusesForeignEmbedder(t *testing.T) {
	ctx := context.Background()
	mr, c := newMiniRedis(t)
	_ = mr
	bus := NewRedisBus(c)

	// Producer: an "onnx:384" peer writes a vector into namespace "ns".
	producer := NewRedisVectorReplicator(c, bus)
	producer.SetEmbedderIdentity("onnx:384", 384)
	producer.Replicate("ns#h1", make([]float32, 384), nil, time.Hour)
	// Replicate is async; wait until the namespace set + identity are present.
	waitFor(t, func() bool {
		return c.SCard(ctx, vecNSKey("ns")).Val() == 1 && c.Get(ctx, vecMetaKey("ns")).Val() == "onnx:384"
	})

	// Consumer: a "bag:256" peer must REFUSE to hydrate the onnx-written namespace.
	consumer := NewRedisVectorReplicator(c, bus)
	consumer.SetEmbedderIdentity("bag:256", 256)
	var added int
	err := consumer.Hydrate(ctx, "ns", func(string, []float32, map[string]string) { added++ })
	if err == nil {
		t.Error("hydrate must REFUSE a namespace written by a different embedder")
	}
	if added != 0 {
		t.Errorf("refused hydrate must add 0 vectors, added %d", added)
	}
}

// TestHydrateMatchingEmbedderSucceeds: a peer with the SAME identity hydrates
// normally.
func TestHydrateMatchingEmbedderSucceeds(t *testing.T) {
	ctx := context.Background()
	_, c := newMiniRedis(t)
	bus := NewRedisBus(c)
	producer := NewRedisVectorReplicator(c, bus)
	producer.SetEmbedderIdentity("onnx:384", 384)
	producer.Replicate("ns#h1", make([]float32, 384), nil, time.Hour)
	waitFor(t, func() bool { return c.SCard(ctx, vecNSKey("ns")).Val() == 1 })

	consumer := NewRedisVectorReplicator(c, bus)
	consumer.SetEmbedderIdentity("onnx:384", 384)
	var added int
	if err := consumer.Hydrate(ctx, "ns", func(string, []float32, map[string]string) { added++ }); err != nil {
		t.Fatalf("matching-identity hydrate should succeed: %v", err)
	}
	if added != 1 {
		t.Errorf("added %d vectors, want 1", added)
	}
}

// TestHydrateSkipsWrongDimVector (M22.9, belt-and-suspenders): even within a
// matching namespace, a stored vector whose length differs from the expected dim
// is skipped rather than added.
func TestHydrateSkipsWrongDimVector(t *testing.T) {
	ctx := context.Background()
	_, c := newMiniRedis(t)
	bus := NewRedisBus(c)

	// Hand-store a wrong-dim (8) vector + namespace membership + a matching identity.
	blob, _ := json.Marshal(vecBlob{Vec: make([]float32, 8)})
	if err := c.Set(ctx, vecKey("ns#bad"), blob, 0).Err(); err != nil {
		t.Fatal(err)
	}
	c.SAdd(ctx, vecNSKey("ns"), "ns#bad")
	c.Set(ctx, vecMetaKey("ns"), "onnx:384", 0)

	consumer := NewRedisVectorReplicator(c, bus)
	consumer.SetEmbedderIdentity("onnx:384", 384)
	var added int
	if err := consumer.Hydrate(ctx, "ns", func(string, []float32, map[string]string) { added++ }); err != nil {
		t.Fatal(err)
	}
	if added != 0 {
		t.Errorf("a wrong-dimension vector must be skipped, added %d", added)
	}
}

// TestForeignNamespace (M22.9 review fix): the shared guard used by BOTH Hydrate
// and Listen — definitively-foreign only when a local identity is configured AND
// the namespace carries a different stamp; allow (fail-open) otherwise.
func TestForeignNamespace(t *testing.T) {
	ctx := context.Background()
	_, c := newMiniRedis(t)
	r := NewRedisVectorReplicator(c, NewRedisBus(c))

	// No local identity configured => never foreign (default-off, pre-M22.9).
	c.Set(ctx, vecMetaKey("ns"), "onnx:384", 0)
	if r.foreignNamespace(ctx, "ns") {
		t.Error("unconfigured identity must never refuse")
	}
	r.SetEmbedderIdentity("local:384", 384)
	if !r.foreignNamespace(ctx, "ns") {
		t.Error("a different stamp must be flagged foreign")
	}
	c.Set(ctx, vecMetaKey("ns"), "local:384", 0)
	if r.foreignNamespace(ctx, "ns") {
		t.Error("a matching stamp must be allowed")
	}
	if r.foreignNamespace(ctx, "unstamped") { // no stamp => allow (fail-open)
		t.Error("an unstamped namespace must be allowed")
	}
}

// TestListenRefusesForeignNamespace (M22.9 review fix): the broadcast/Listen path
// — not just Hydrate — refuses a same-dim/different-model vector. Determinism: a
// "local"-stamped message is published AFTER the "foreign" one; the single
// subscriber processes in order, so once the local vector injects, the foreign
// one has already been processed (and dropped).
func TestListenRefusesForeignNamespace(t *testing.T) {
	ctx := context.Background()
	_, c := newMiniRedis(t)
	bus := NewRedisBus(c)

	put := func(id, identity string) {
		blob, _ := json.Marshal(vecBlob{Vec: make([]float32, 384)})
		if err := c.Set(ctx, vecKey(id), blob, 0).Err(); err != nil {
			t.Fatal(err)
		}
		c.Set(ctx, vecMetaKey(nsOfID(id)), identity, 0)
	}
	put("foreign#h1", "other-model:384") // same dim, different model
	put("local#h1", "local:384")

	consumer := NewRedisVectorReplicator(c, bus)
	consumer.SetEmbedderIdentity("local:384", 384)

	var mu sync.Mutex
	got := map[string]bool{}
	if err := consumer.Listen(ctx, func(id string, _ []float32, _ map[string]string) {
		mu.Lock()
		got[id] = true
		mu.Unlock()
	}); err != nil {
		t.Fatal(err)
	}
	// Publish foreign FIRST, then local (in-order delivery to one subscriber).
	if err := bus.Publish(ctx, vecChannel, "foreign#h1"); err != nil {
		t.Fatal(err)
	}
	if err := bus.Publish(ctx, vecChannel, "local#h1"); err != nil {
		t.Fatal(err)
	}
	waitFor(t, func() bool { mu.Lock(); defer mu.Unlock(); return got["local#h1"] })
	mu.Lock()
	defer mu.Unlock()
	if got["foreign#h1"] {
		t.Error("Listen injected a same-dim foreign-model vector; the identity guard must drop it on the broadcast path")
	}
}

// waitFor polls cond for up to ~2s (Replicate is asynchronous).
func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	for i := 0; i < 200; i++ {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("condition not met within timeout")
}
