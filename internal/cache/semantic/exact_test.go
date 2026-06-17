package semantic

import (
	"context"
	"errors"
	"testing"
	"time"

	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// failEmbedder always fails — modelling a remote embedder that rejects an
// over-long prompt (HTTP 400 "input length exceeds the context length") or is
// unreachable. It lets us prove the exact-match path caches and serves with no
// working embedder at all.
type failEmbedder struct{ dim int }

func (f failEmbedder) Embed(string) ([]float32, error) { return nil, errors.New("embed unavailable") }
func (f failEmbedder) Dim() int                        { return f.dim }

// TestExactMatch_ServesWithoutEmbedder is the regression for the Anvil finding: a
// prompt too large for the embedder's context window made every semantic store
// 400 and the lane cached nothing. The exact-match fast path must (a) let Store
// persist the body despite the embed failure, (b) serve a byte-identical repeat
// with no embed call, and (c) preserve tenant isolation + not false-hit a
// different request.
func TestExactMatch_ServesWithoutEmbedder(t *testing.T) {
	ctx := context.Background()
	kv := newMemKV()
	p := New(failEmbedder{dim: 384}, func() store.VectorIndex { return store.NewBrute(384) }, kv, 0.95, time.Minute)

	big := "a giant agent prompt the embedder cannot ingest"

	// Store SUCCEEDS despite the embed failure — the exact body is persisted.
	if err := p.Store(ctx, req("acme", "gpt-4o", big), resp("ANSWER")); err != nil {
		t.Fatalf("Store must succeed (exact body) even when embed fails: %v", err)
	}

	// Byte-identical repeat HITS via the exact path, no embed needed.
	r, hit, err := p.Lookup(ctx, req("acme", "gpt-4o", big))
	if err != nil || !hit || r == nil {
		t.Fatalf("exact repeat must hit without an embedder: hit=%v err=%v", hit, err)
	}
	if got := answerText(r); got != "ANSWER" {
		t.Fatalf("exact hit returned wrong body: %q", got)
	}

	// A DIFFERENT request must miss cleanly — no false hit, no propagated error
	// (the namespace has no corpus since embedding never succeeded).
	if _, hit, err := p.Lookup(ctx, req("acme", "gpt-4o", "an unrelated question")); hit || err != nil {
		t.Errorf("different request must miss cleanly: hit=%v err=%v", hit, err)
	}

	// Tenant isolation: another tenant's byte-identical text must NOT resolve to
	// acme's cached body (different nsKey => different exact key).
	if _, hit, _ := p.Lookup(ctx, req("globex", "gpt-4o", big)); hit {
		t.Error("exact-match path leaked across tenants")
	}
}

// TestExactMatch_RespectsThreshold proves the exact path honors the serve gate:
// when the (learned) threshold exceeds 1.0, even a byte-identical repeat is
// withheld — exactly as the vector path would withhold its cosine-1.0 candidate.
func TestExactMatch_RespectsThreshold(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	text := "deterministic prompt"
	if err := p.Store(ctx, req("t1", "gpt-4o", text), resp("X")); err != nil {
		t.Fatal(err)
	}
	// Baseline: identical repeat hits under the static threshold.
	if _, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", text)); !hit {
		t.Fatal("identical repeat should hit at static threshold 0.9")
	}
	// Learned threshold above any achievable cosine => even the exact repeat is
	// withheld (the route is effectively unservable).
	p.SetThresholdFunc(func(*provider.CanonicalRequest) (float64, bool) { return 1.5, true })
	if _, hit, _ := p.Lookup(ctx, req("t1", "gpt-4o", text)); hit {
		t.Error("exact repeat served despite a learned threshold above 1.0")
	}
}
