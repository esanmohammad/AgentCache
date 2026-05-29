package semantic

import (
	"context"
	"fmt"
	"testing"
	"time"

	"agentcache/internal/embed"
	"agentcache/internal/store"
)

// TestHybrid_BeatsCosineOnlyPrecisionAt1 is the M5 acceptance test: hybrid
// retrieval picks the relevant document where cosine-only is fooled by lexical
// overlap on a common, low-information term.
//
// Setup: "data" appears in many documents (low IDF); the rare term "zorblax"
// appears only in the relevant doc (high IDF). The distractor is pure repeated
// "data", which a bag-of-words embedding scores as the closest match — but BM25
// downweights the common term and rewards the rare one, and the reranker (which
// sees the BM25 signal) recovers the relevant doc.
func TestHybrid_BeatsCosineOnlyPrecisionAt1(t *testing.T) {
	ctx := context.Background()
	const dim = 384

	fillers := []string{
		"data pipeline ingest", "data lake storage", "data warehouse query",
		"data catalog schema", "data stream buffer", "data export batch",
		"data import job", "data backup restore",
	}
	const relevant = "zorblax report"   // shares the rare discriminating term
	const distractor = "data data data" // high lexical overlap on the common term
	const query = "zorblax data"

	build := func(p *Path) {
		for i, f := range fillers {
			if err := p.Store(ctx, req("t1", "gpt-4o", f), resp(fmt.Sprintf("filler-%d", i))); err != nil {
				t.Fatal(err)
			}
		}
		if err := p.Store(ctx, req("t1", "gpt-4o", relevant), resp("RELEVANT")); err != nil {
			t.Fatal(err)
		}
		if err := p.Store(ctx, req("t1", "gpt-4o", distractor), resp("DISTRACTOR")); err != nil {
			t.Fatal(err)
		}
	}
	factory := func() store.VectorIndex { return store.NewBrute(dim) }

	// Threshold 0 so the gate never blocks; we are measuring *selection*.
	cosineOnly := New(embed.NewBag(dim), factory, newMemKV(), 0, time.Minute)
	build(cosineOnly)
	gotC, hitC, err := cosineOnly.Lookup(ctx, req("t1", "gpt-4o", query))
	if err != nil || !hitC {
		t.Fatalf("cosine-only lookup: hit=%v err=%v", hitC, err)
	}

	hybrid := NewHybrid(embed.NewBag(dim), factory, newMemKV(), 0, time.Minute, nil, 0)
	build(hybrid)
	gotH, hitH, err := hybrid.Lookup(ctx, req("t1", "gpt-4o", query))
	if err != nil || !hitH {
		t.Fatalf("hybrid lookup: hit=%v err=%v", hitH, err)
	}

	// The whole point: hybrid selects the relevant doc; cosine-only does not.
	if gotH.Content[0].Text != "RELEVANT" {
		t.Fatalf("hybrid precision@1 failed: selected %q, want RELEVANT", gotH.Content[0].Text)
	}
	if gotC.Content[0].Text == "RELEVANT" {
		t.Fatalf("cosine-only unexpectedly selected RELEVANT; the fixture no longer demonstrates the gap")
	}
	t.Logf("cosine-only selected %q; hybrid selected %q", gotC.Content[0].Text, gotH.Content[0].Text)
}
