package semantic

import (
	"context"
	"encoding/json"
	"sync"
	"testing"
	"time"

	"agentcache/internal/embed"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// fakeDist is an in-memory Distributor standing in for the Redis-backed
// replicator: Replicate records a vector globally; Hydrate replays the vectors
// whose id belongs to the requested namespace. It lets two semantic.Path
// instances share a "cluster" without a real Redis.
type fakeDist struct {
	mu      sync.Mutex
	entries map[string]distEntry
}

type distEntry struct {
	vec  []float32
	meta map[string]string
}

func newFakeDist() *fakeDist { return &fakeDist{entries: map[string]distEntry{}} }

func (d *fakeDist) Replicate(id string, vec []float32, meta map[string]string, _ time.Duration) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.entries[id] = distEntry{append([]float32(nil), vec...), meta}
}

func (d *fakeDist) Hydrate(_ context.Context, ns string, add func(id string, vec []float32, meta map[string]string)) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	for id, e := range d.entries {
		if nsOfID(id) == ns {
			add(id, e.vec, e.meta)
		}
	}
	return nil
}

func distReq(text string) *provider.CanonicalRequest {
	return &provider.CanonicalRequest{
		Provider: provider.OpenAIChat,
		Model:    "gpt-4o",
		Tenant:   "t1",
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: text}}}},
		Raw:      []byte(`{"q":"` + text + `"}`),
	}
}

// TestDistributedSemanticWriteOnAHitOnB proves the semantic lane's distributed
// path: a response stored on instance A becomes searchable on instance B, which
// has never written to that namespace — B hydrates it from the shared
// Distributor on the first lookup. The response body itself lives in the shared
// KV, so the hydrated vector resolves to a retrievable answer.
func TestDistributedSemanticWriteOnAHitOnB(t *testing.T) {
	ctx := context.Background()
	kv := newMemKV() // shared response store (stands in for the shared L2)
	dist := newFakeDist()

	mkPath := func() *Path {
		p := New(embed.NewBag(64), func() store.VectorIndex { return store.NewBrute(64) }, kv, 0.9, time.Minute)
		p.SetDistributor(dist)
		return p
	}
	a := mkPath()
	b := mkPath()

	req := distReq("what is the capital of france")
	resp := &provider.CanonicalResponse{
		Model:   "gpt-4o",
		Content: []provider.Block{{Kind: provider.BlockText, Text: "Paris"}},
		Raw:     []byte(`{"answer":"Paris"}`),
	}
	if err := a.Store(ctx, req, resp); err != nil {
		t.Fatal(err)
	}

	// B has its own (empty) corpora; the lookup must hydrate the namespace from
	// the shared store and then serve the cached response.
	got, hit, err := b.Lookup(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if !hit {
		t.Fatal("instance B did not hydrate + hit instance A's stored response")
	}
	if string(got.Raw) != `{"answer":"Paris"}` {
		t.Fatalf("hydrated response wrong: %s", got.Raw)
	}

	// A namespace that nothing was stored under stays a clean miss (hydration of
	// an empty namespace must not fabricate a hit).
	if _, hit, _ := b.Lookup(ctx, distReq("a totally different unrelated question about cooking")); hit {
		t.Fatal("unrelated query hydrated/served a false hit")
	}
}

// TestDistributedSemanticInjectPush verifies the push path: a peer's newly
// stored vector, applied via Inject to an already-materialized namespace, becomes
// searchable without a re-hydrate.
func TestDistributedSemanticInjectPush(t *testing.T) {
	ctx := context.Background()
	kv := newMemKV()
	dist := newFakeDist()
	p := New(embed.NewBag(64), func() store.VectorIndex { return store.NewBrute(64) }, kv, 0.9, time.Minute)
	p.SetDistributor(dist)

	// Materialize the namespace locally by storing one entry.
	seed := distReq("seed query for this namespace")
	_ = p.Store(ctx, seed, &provider.CanonicalResponse{Raw: []byte(`{"a":1}`)})

	// A peer stores a different entry in the SAME namespace (same tenant/model/
	// toolset). Simulate the peer's persisted body landing in the shared KV, then
	// push the vector to this instance via Inject.
	peer := distReq("a freshly pushed peer query")
	peerVec, _ := embed.NewBag(64).Embed(queryText(peer))
	peerID := nsKey(peer) + "#peerhash"
	peerBody, _ := json.Marshal(&provider.CanonicalResponse{Raw: []byte(`{"a":2}`)})
	_ = kv.Set(ctx, valueKey(peerID), peerBody, time.Minute)
	p.Inject(peerID, peerVec, map[string]string{"tenant": "t1"})

	// Looking up the peer's query now resolves to the pushed entry.
	got, hit, err := p.Lookup(ctx, peer)
	if err != nil {
		t.Fatal(err)
	}
	if !hit || string(got.Raw) != `{"a":2}` {
		t.Fatalf("pushed vector not searchable: hit=%v body=%s", hit, got.Raw)
	}
}
