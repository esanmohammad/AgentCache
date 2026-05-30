package semantic

import (
	"context"
	"testing"
	"time"

	"agentcache/internal/embed"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

func TestNegationMismatch(t *testing.T) {
	tok := embed.Tokenize
	tests := []struct {
		name         string
		a, b         string
		wantMismatch bool
	}{
		{"identical polarity", "please approve the transfer", "kindly approve the transfer", false},
		{"approve vs deny", "please approve the transfer", "please deny the transfer", true},
		{"not inserted", "is aspirin safe to take", "is aspirin not safe to take", true},
		{"safe vs unsafe", "the bridge is safe", "the bridge is unsafe", true},
		{"no polarity tokens either side", "weather in paris", "weather in london", false},
		{"both negated", "do not delete the row", "please do not delete the row", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := negationMismatch(tok(tt.a), tok(tt.b)); got != tt.wantMismatch {
				t.Errorf("negationMismatch(%q,%q) = %v, want %v", tt.a, tt.b, got, tt.wantMismatch)
			}
		})
	}
}

func negReq(text string) *provider.CanonicalRequest {
	return &provider.CanonicalRequest{
		Provider: provider.Anthropic,
		Model:    "opus-4-8",
		Tenant:   "t1",
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: text}}},
		},
	}
}

// TestNegationGuardVetoesInvertedServe proves the serve-path veto: with the guard
// ON, a lexically-near but polarity-inverted query does NOT get served the cached
// (opposite) answer; with the guard OFF, the bag embedder would serve it (the FP
// the guard exists to prevent). Threshold 0 means "serve any positive cosine".
func TestNegationGuardVetoesInvertedServe(t *testing.T) {
	ctx := context.Background()
	dim := 64
	idx := func() store.VectorIndex { return store.NewBrute(dim) }

	stored := negReq("please approve the wire transfer for the acme account")
	resp := &provider.CanonicalResponse{Model: "opus-4-8", Raw: []byte(`{"answer":"approved"}`)}
	inverted := negReq("please deny the wire transfer for the acme account")

	// Guard OFF: the inverted query is served the "approved" answer (a false hit).
	off := NewHybrid(embed.NewBag(dim), idx, newMemKV(), 0, time.Minute, nil, 0)
	if err := off.Store(ctx, stored, resp); err != nil {
		t.Fatal(err)
	}
	if _, hit, err := off.Lookup(ctx, inverted); err != nil || !hit {
		t.Fatalf("guard OFF: hit=%v err=%v; expected the bag embedder to (wrongly) serve the inverted query", hit, err)
	}

	// Guard ON: the same inverted query is vetoed -> clean miss (forward upstream).
	on := NewHybrid(embed.NewBag(dim), idx, newMemKV(), 0, time.Minute, nil, 0)
	on.SetNegationGuard(true)
	if err := on.Store(ctx, stored, resp); err != nil {
		t.Fatal(err)
	}
	if _, hit, err := on.Lookup(ctx, inverted); err != nil || hit {
		t.Fatalf("guard ON: hit=%v err=%v; expected a veto (miss) on the inverted query", hit, err)
	}
	// Sanity: a non-inverted paraphrase still hits with the guard on.
	same := negReq("kindly approve the wire transfer for the acme account")
	if _, hit, err := on.Lookup(ctx, same); err != nil || !hit {
		t.Fatalf("guard ON: same-polarity paraphrase hit=%v err=%v; want a hit", hit, err)
	}
}
