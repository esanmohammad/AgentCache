package store

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/redis/go-redis/v9"
)

// This file implements the opt-in distributed tier (PLAN.md §8): a shared Redis
// L2 plus a pub/sub bus that keeps each instance's in-process state coherent.
// Two coordination channels are used:
//
//   - agentcache.invalidate — a deleted cache key, so every instance can drop its
//     stale L1 copy (the shared L2 entry is already gone).
//   - agentcache.vec        — a newly stored vector id, so every instance can
//     hydrate it into the right in-process namespace index.
//
// The single-binary default never constructs any of these; it stays on
// bbolt + in-process indexes with no Redis dependency.

// Channel names for the coordination bus.
const (
	invalidateChannel = "agentcache.invalidate"
	vecChannel        = "agentcache.vec"
)

// ModesChannel is the bus channel the durable control plane (M17,
// internal/controlplane) uses to broadcast per-route mode deltas across a
// cluster. It is exported because the controlplane package lives outside store.
const ModesChannel = "agentcache.modes"

// Bus is a minimal publish/subscribe abstraction over a message broker. It is
// implemented by RedisBus and is the only broker surface the rest of the system
// depends on, so an in-memory fake can stand in for tests that do not need a
// real Redis.
type Bus interface {
	// Publish sends message on channel. It is best-effort from the caller's
	// perspective: a publish failure must not fail the originating cache write.
	Publish(ctx context.Context, channel, message string) error
	// Subscribe registers handler for every message on channel and returns once
	// the subscription is established. handler runs on a dedicated goroutine, one
	// message at a time. The subscription lives until ctx is cancelled or Close is
	// called.
	Subscribe(ctx context.Context, channel string, handler func(message string)) error
	// Close tears down all subscriptions created through this bus.
	Close() error
}

// RedisBus is a Bus backed by Redis pub/sub (go-redis v9).
type RedisBus struct {
	c    *redis.Client
	mu   sync.Mutex
	subs []*redis.PubSub
}

// NewRedisBus builds a bus over the given client. The client is shared with the
// KV and vector replicator so a distributed instance keeps a single Redis
// connection pool.
func NewRedisBus(c *redis.Client) *RedisBus { return &RedisBus{c: c} }

// Publish sends message on channel.
func (b *RedisBus) Publish(ctx context.Context, channel, message string) error {
	if err := b.c.Publish(ctx, channel, message).Err(); err != nil {
		return fmt.Errorf("store: bus publish %q: %w", channel, err)
	}
	return nil
}

// Subscribe establishes the subscription synchronously (so the caller knows it
// is live before returning) and then pumps messages to handler on a goroutine.
func (b *RedisBus) Subscribe(ctx context.Context, channel string, handler func(string)) error {
	ps := b.c.Subscribe(ctx, channel)
	// Receive the subscription confirmation so a subsequent Publish from any
	// instance is guaranteed to be delivered (no lost-wakeup race in tests).
	if _, err := ps.Receive(ctx); err != nil {
		_ = ps.Close()
		return fmt.Errorf("store: bus subscribe %q: %w", channel, err)
	}
	b.mu.Lock()
	b.subs = append(b.subs, ps)
	b.mu.Unlock()

	ch := ps.Channel()
	go func() {
		for msg := range ch {
			handler(msg.Payload)
		}
	}()
	// Tear the subscription down when the caller's context is cancelled.
	go func() {
		<-ctx.Done()
		_ = ps.Close()
	}()
	return nil
}

// Close tears down every subscription opened through this bus.
func (b *RedisBus) Close() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	var firstErr error
	for _, ps := range b.subs {
		if err := ps.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	b.subs = nil
	return firstErr
}

// Distributed is a two-tier KV (in-process L1 over a shared Redis L2) that keeps
// each instance's L1 coherent: when any instance deletes a key it broadcasts the
// deletion so the others evict their stale L1 copy. Reads check L1 then L2;
// writes populate both. Because a cache key is a pure function of the canonical
// request, two instances writing the same key write identical bytes, so only
// deletions (eviction/invalidation) need to propagate — Sets do not.
type Distributed struct {
	tiered *Tiered
	l1     KV
	bus    Bus
	// invalidateOnOverwrite, when true, broadcasts an invalidation when a Set
	// rewrites an existing key with DIFFERENT bytes, so peers drop their now-stale
	// L1 copy. Off by default: cache keys are content-deterministic, so the only
	// at-risk case is a deliberate same-key content change (e.g. a future TTL
	// refresh that also rewrites the body). See SetInvalidateOnOverwrite.
	invalidateOnOverwrite bool
}

var (
	_ KV      = (*Distributed)(nil)
	_ Scanner = (*Distributed)(nil)
)

// NewDistributed composes a local L1 over a shared (Redis) L2 with a coordination
// bus. Call Listen to begin consuming remote invalidations.
func NewDistributed(l1, sharedL2 KV, bus Bus) *Distributed {
	return &Distributed{tiered: NewTiered(l1, sharedL2), l1: l1, bus: bus}
}

// SetInvalidateOnOverwrite toggles the opt-in same-key overwrite broadcast (M15).
// Wiring-time only. Default off keeps Sets non-broadcasting (the documented
// content-deterministic-key behavior) and leaves existing distributed tests
// unchanged.
func (d *Distributed) SetInvalidateOnOverwrite(on bool) { d.invalidateOnOverwrite = on }

// Get returns the value from L1, falling back to the shared L2.
func (d *Distributed) Get(ctx context.Context, key string) ([]byte, bool, error) {
	return d.tiered.Get(ctx, key)
}

// Set writes through to the shared L2 and the local L1. When
// invalidateOnOverwrite is on and the key already held DIFFERENT bytes, it
// broadcasts an invalidation after the write so peers re-fetch the new value from
// L2 instead of serving a stale L1 copy.
func (d *Distributed) Set(ctx context.Context, key string, val []byte, ttl time.Duration) error {
	var changed bool
	if d.invalidateOnOverwrite {
		if old, ok, gerr := d.tiered.Get(ctx, key); gerr == nil && ok && !bytes.Equal(old, val) {
			changed = true
		}
	}
	if err := d.tiered.Set(ctx, key, val, ttl); err != nil {
		return err
	}
	if changed {
		// Best-effort: peers drop their stale L1 and re-read the new bytes from L2.
		// The writer's own L1 is already refreshed by the Set above; receiving its
		// own broadcast just re-deletes-then-refetches, which is harmless.
		_ = d.bus.Publish(ctx, invalidateChannel, key)
	}
	return nil
}

// Del removes key from both tiers and broadcasts the deletion so every other
// instance evicts its stale L1 copy. The shared L2 deletion is authoritative;
// the broadcast only needs to reach the peers' L1.
func (d *Distributed) Del(ctx context.Context, key string) error {
	err := d.tiered.Del(ctx, key)
	// Best-effort: a failed broadcast must not fail the deletion itself.
	_ = d.bus.Publish(ctx, invalidateChannel, key)
	return err
}

// Scan enumerates keys from the shared L2 (via the tiered store), so a purge sees
// the authoritative cluster-wide key set. The per-key Del that follows broadcasts
// an invalidation, so a tenant purge on one instance evicts the others' L1 too.
func (d *Distributed) Scan(ctx context.Context, prefix string, fn func(key string) error) error {
	return d.tiered.Scan(ctx, prefix, fn)
}

// Listen begins consuming remote invalidations: when a peer deletes a key, drop
// it from this instance's L1 (the shared L2 copy is already gone). Receiving our
// own broadcast is harmless — the L1 delete is idempotent.
func (d *Distributed) Listen(ctx context.Context) error {
	return d.bus.Subscribe(ctx, invalidateChannel, func(key string) {
		_ = d.l1.Del(context.Background(), key)
	})
}

// ---- distributed vector replication (semantic lane, PLAN.md §8) ----

// vecBlob is the persisted form of one indexed vector.
type vecBlob struct {
	Vec  []float32         `json:"vec"`
	Meta map[string]string `json:"meta,omitempty"`
}

func vecKey(id string) string   { return "vec:" + id }
func vecNSKey(ns string) string { return "vecns:" + ns }

// nsOfID recovers the namespace from a semantic vector id of the form
// "{ns}#{hash}". The hash is a hex digest (no '#'), so the LAST '#' is always the
// ns/hash separator even when the namespace itself contains '#'.
func nsOfID(id string) string {
	if i := strings.LastIndexByte(id, '#'); i >= 0 {
		return id[:i]
	}
	return id
}

// RedisVectorReplicator shares the semantic lane's per-namespace vector index
// across instances. On a local store it persists the vector to Redis (under a
// per-namespace set) and broadcasts its id; peers hydrate a namespace's vectors
// on demand (Hydrate) and apply individual pushed vectors (via Listen). Its
// method set matches the semantic package's Distributor interface, wired in main.
//
// Replication is best-effort: a Redis or bus failure degrades a distributed
// instance to local-only behaviour for that entry rather than failing the cache
// write. The response bodies themselves live in the shared L2, so a hydrated
// vector always resolves to a retrievable response.
type RedisVectorReplicator struct {
	c   *redis.Client
	bus Bus
	// embedderID + expectedDim guard cross-instance hydration (M22.9). A peer
	// running a DIFFERENT embedder (different dim, or same dim but a different
	// model) produces vectors whose cosine against this instance's query vectors is
	// meaningless — silently corrupting retrieval. embedderID (e.g. "onnx:384") is
	// persisted per namespace on Replicate and checked on Hydrate: a namespace whose
	// stored identity differs is REFUSED (hydrated empty — fail toward an empty
	// namespace, never corrupt). expectedDim is a per-vector belt-and-suspenders
	// check (skip any wrong-length vector). Both empty/0 = no guard (single-embedder
	// deployments, byte-identical to pre-M22.9).
	embedderID  string
	expectedDim int
}

// SetEmbedderIdentity installs the local embedder's identity (a stable string such
// as "onnx:384") and expected vector dimensionality for the cross-instance
// hydration guard (M22.9). Wiring-time only.
func (r *RedisVectorReplicator) SetEmbedderIdentity(id string, dim int) {
	r.embedderID = id
	r.expectedDim = dim
}

// vecMetaKey holds a namespace's embedder identity, so a peer can detect a
// mismatched embedder before hydrating that namespace's vectors.
func vecMetaKey(ns string) string { return "vecid:" + ns }

// dimOK reports whether a vector is safe to add given the per-vector dim guard.
func (r *RedisVectorReplicator) dimOK(vec []float32) bool {
	return r.expectedDim <= 0 || len(vec) == r.expectedDim
}

// foreignNamespace reports whether ns was DEFINITIVELY written by a different
// embedder than the local one (M22.9). It guards BOTH the bulk Hydrate path and
// the per-vector Listen broadcast path, so a same-dim/different-model peer cannot
// slip a vector into an already-materialized namespace via a broadcast (the
// Hydrate-only guard would miss that). Returns false — i.e. allow — when no local
// identity is configured, the namespace carries no stamp, or the lookup errs
// (fail-open: a transient Redis blip must not silently drop replication; the
// per-vector dimOK check still applies). The Get is bounded so it never stalls.
func (r *RedisVectorReplicator) foreignNamespace(ctx context.Context, ns string) bool {
	if r.embedderID == "" {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, replicationBudget)
	defer cancel()
	got, err := r.c.Get(ctx, vecMetaKey(ns)).Result()
	return err == nil && got != "" && got != r.embedderID
}

// replicationBudget bounds each Redis operation on the replication/hydration
// path so a slow or partitioned Redis degrades to local-only behaviour within a
// short, predictable window rather than stalling for the client's full timeout.
const replicationBudget = 2 * time.Second

// NewRedisVectorReplicator builds a replicator over a shared client and bus.
func NewRedisVectorReplicator(c *redis.Client, bus Bus) *RedisVectorReplicator {
	return &RedisVectorReplicator{c: c, bus: bus}
}

// Replicate persists a locally-stored vector and broadcasts its id to peers. It
// runs ASYNCHRONOUSLY on its own bounded context so it never adds latency to (or
// blocks) the request path; a backend error simply means peers fall back to
// hydrating on demand. The vector and its namespace-set membership are given the
// same TTL as the response body (ttl) so they expire together and do not leak —
// ttl<=0 stores them without expiry, matching the body.
func (r *RedisVectorReplicator) Replicate(id string, vec []float32, meta map[string]string, ttl time.Duration) {
	blob, err := json.Marshal(vecBlob{Vec: vec, Meta: meta})
	if err != nil {
		return
	}
	ns := nsOfID(id)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), replicationBudget)
		defer cancel()
		pipe := r.c.Pipeline()
		pipe.Set(ctx, vecKey(id), blob, ttl)
		pipe.SAdd(ctx, vecNSKey(ns), id)
		// Stamp the namespace with this instance's embedder identity (M22.9) so a
		// peer with a different embedder refuses to hydrate it. All correctly-
		// configured peers share one identity, so this is idempotent.
		if r.embedderID != "" {
			pipe.Set(ctx, vecMetaKey(ns), r.embedderID, ttl)
		}
		if ttl > 0 {
			// Bound the membership set's lifetime to the freshest entry written to
			// it; each new write refreshes it, and stale members are pruned on
			// Hydrate. Without this the set would grow unbounded as bodies expire.
			pipe.Expire(ctx, vecNSKey(ns), ttl)
		}
		if _, err := pipe.Exec(ctx); err != nil {
			return
		}
		_ = r.bus.Publish(ctx, vecChannel, id)
	}()
}

// Hydrate loads every persisted vector for ns and feeds it to add. It is bounded
// by ctx (further capped by replicationBudget) and returns an error if the
// namespace could not be loaded, so the caller can retry rather than treat a
// transient failure as "namespace is empty". A set member whose vector body has
// expired is pruned from the set (best-effort) and skipped — not treated as an
// error — so expired entries self-heal out of the shared state.
func (r *RedisVectorReplicator) Hydrate(ctx context.Context, ns string, add func(id string, vec []float32, meta map[string]string)) error {
	ctx, cancel := context.WithTimeout(ctx, replicationBudget)
	defer cancel()
	// Embedder-identity guard (M22.9): if the namespace was written by a different
	// embedder, its vectors are incompatible with this instance's query vectors, so
	// REFUSE the whole namespace (hydrate empty) rather than corrupt retrieval. A
	// missing/identical identity, or no local identity configured, hydrates normally.
	if r.foreignNamespace(ctx, ns) {
		return fmt.Errorf("store: hydrate %q refused: namespace written by a different embedder than local %q (incompatible vectors)", ns, r.embedderID)
	}
	ids, err := r.c.SMembers(ctx, vecNSKey(ns)).Result()
	if err != nil {
		return fmt.Errorf("store: hydrate smembers %q: %w", ns, err)
	}
	for _, id := range ids {
		b, gerr := r.c.Get(ctx, vecKey(id)).Bytes()
		if errors.Is(gerr, redis.Nil) {
			// The vector's body expired: drop the dangling set member and move on.
			_ = r.c.SRem(ctx, vecNSKey(ns), id).Err()
			continue
		}
		if gerr != nil {
			return fmt.Errorf("store: hydrate get %q: %w", id, gerr)
		}
		var vb vecBlob
		if json.Unmarshal(b, &vb) != nil {
			continue
		}
		if !r.dimOK(vb.Vec) {
			continue // wrong-dimension vector (M22.9): skip rather than corrupt the index
		}
		add(id, vb.Vec, vb.Meta)
	}
	return nil
}

// Listen consumes pushed vector ids and applies each to inject (typically the
// semantic lane's Inject method), keeping already-hydrated namespaces fresh as
// peers store new vectors.
func (r *RedisVectorReplicator) Listen(ctx context.Context, inject func(id string, vec []float32, meta map[string]string)) error {
	return r.bus.Subscribe(ctx, vecChannel, func(id string) {
		b, err := r.c.Get(context.Background(), vecKey(id)).Bytes()
		if err != nil {
			return
		}
		var vb vecBlob
		if json.Unmarshal(b, &vb) != nil {
			return
		}
		if !r.dimOK(vb.Vec) {
			return // wrong-dimension vector (M22.9): skip rather than corrupt the index
		}
		// Mirror Hydrate's identity guard on the broadcast path (M22.9): refuse a
		// vector from a namespace stamped by a different embedder, so a
		// same-dim/different-model peer cannot slip a vector into an
		// already-materialized namespace.
		if r.foreignNamespace(context.Background(), nsOfID(id)) {
			return
		}
		inject(id, vb.Vec, vb.Meta)
	})
}
