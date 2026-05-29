// Package semantic implements the Tier-3 confidence-gated cache (PLAN.md §7.4).
//
// A request is reduced to its query text, embedded, and matched against an
// approximate-nearest-neighbour index scoped to the request's
// (tenant, provider, model). A stored response is served only when the best
// match's cosine similarity is at or above a per-route threshold; below it the
// lane reports a clean miss. Scoping by tenant+provider+model is structural:
// each namespace has its own index, so a lookup can never even see — let alone
// return — another tenant's or model's entry.
//
// This milestone (M4) ships embedding + ANN + confidence gating. Hybrid
// retrieval (BM25 + RRF + reranker) is M5.
package semantic

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/cache/keying"
	"agentcache/internal/embed"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

const defaultTopK = 10

// Path is the semantic cache lane. It implements cache.Path.
type Path struct {
	emb       embed.Embedder
	newIndex  func() store.VectorIndex
	kv        store.KV
	threshold float64
	ttl       time.Duration
	topK      int

	mu      sync.Mutex
	indexes map[string]store.VectorIndex // per (tenant|provider|model)
}

// New builds a semantic path. emb produces query embeddings; newIndex builds a
// fresh per-namespace vector index; kv stores the cached responses; threshold
// is the minimum cosine similarity to serve a hit; ttl bounds stored responses.
func New(emb embed.Embedder, newIndex func() store.VectorIndex, kv store.KV, threshold float64, ttl time.Duration) *Path {
	return &Path{
		emb:       emb,
		newIndex:  newIndex,
		kv:        kv,
		threshold: threshold,
		ttl:       ttl,
		topK:      defaultTopK,
		indexes:   make(map[string]store.VectorIndex),
	}
}

// Name reports the cache path identity.
func (p *Path) Name() cache.Name { return cache.PathSemantic }

var _ cache.Path = (*Path)(nil)

// Lookup embeds req's query text and returns the stored response for the
// nearest neighbour whose similarity meets the threshold; otherwise a miss.
func (p *Path) Lookup(ctx context.Context, req *provider.CanonicalRequest) (*provider.CanonicalResponse, bool, error) {
	idx := p.index(nsKey(req), false)
	if idx == nil {
		return nil, false, nil
	}
	vec, err := p.emb.Embed(queryText(req))
	if err != nil {
		return nil, false, fmt.Errorf("semantic: embed: %w", err)
	}
	hits := idx.Search(vec, p.topK)
	// Score <= 0 (a zero-norm/empty query, or an orthogonal/opposite match) is
	// never a real hit, regardless of how low the threshold is configured.
	if len(hits) == 0 || hits[0].Score <= 0 || float64(hits[0].Score) < p.threshold {
		return nil, false, nil
	}
	raw, ok, err := p.kv.Get(ctx, valueKey(hits[0].ID))
	if err != nil {
		return nil, false, fmt.Errorf("semantic: get %q: %w", hits[0].ID, err)
	}
	if !ok {
		return nil, false, nil // index/store skew: treat as miss
	}
	var resp provider.CanonicalResponse
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, false, fmt.Errorf("semantic: unmarshal %q: %w", hits[0].ID, err)
	}
	return &resp, true, nil
}

// Store embeds req's query text, indexes it under the request's namespace, and
// persists resp for future lookups.
func (p *Path) Store(ctx context.Context, req *provider.CanonicalRequest, resp *provider.CanonicalResponse) error {
	vec, err := p.emb.Embed(queryText(req))
	if err != nil {
		return fmt.Errorf("semantic: embed: %w", err)
	}
	ns := nsKey(req)
	hash, err := keying.RawHash(req)
	if err != nil {
		return fmt.Errorf("semantic: hash: %w", err)
	}
	id := ns + "#" + hash
	b, err := json.Marshal(resp)
	if err != nil {
		return fmt.Errorf("semantic: marshal: %w", err)
	}
	if err := p.kv.Set(ctx, valueKey(id), b, p.ttl); err != nil {
		return fmt.Errorf("semantic: set %q: %w", id, err)
	}
	p.index(ns, true).Add(id, vec, map[string]string{
		"tenant": req.Tenant, "provider": string(req.Provider), "model": req.Model,
	})
	return nil
}

// index returns the vector index for ns, optionally creating it.
func (p *Path) index(ns string, create bool) store.VectorIndex {
	p.mu.Lock()
	defer p.mu.Unlock()
	idx := p.indexes[ns]
	if idx == nil && create {
		idx = p.newIndex()
		p.indexes[ns] = idx
	}
	return idx
}

// nsKey isolates the vector space per tenant, provider and model. It uses a
// length-prefixed encoding so the join is injective regardless of which bytes
// appear in the (client-controlled, unsanitized) model — no value can straddle
// a separator to collide two distinct (tenant, provider, model) triples. This
// is the cardinal isolation property; it must hold by construction, not by
// accident of the current enum/tenant shapes.
func nsKey(req *provider.CanonicalRequest) string {
	return fmt.Sprintf("%d:%s%d:%s%d:%s",
		len(req.Tenant), req.Tenant,
		len(req.Provider), req.Provider,
		len(req.Model), req.Model)
}

func valueKey(id string) string { return "sem:" + id }

// queryText reduces a request to the text used for semantic matching: all text
// blocks from the system prompt and messages, plus tool-result content, joined
// in order. The embedder handles lowercasing and tokenization.
func queryText(req *provider.CanonicalRequest) string {
	var sb strings.Builder
	writeBlocks := func(blocks []provider.Block) {
		for _, b := range blocks {
			switch b.Kind {
			case provider.BlockText:
				sb.WriteString(b.Text)
				sb.WriteByte(' ')
			case provider.BlockToolResult:
				sb.WriteString(b.Content)
				sb.WriteByte(' ')
			case provider.BlockToolUse:
				// Include the tool call so two requests that differ only in the
				// invoked tool or its arguments are distinguishable (symmetric
				// with tool_result, which is also included).
				sb.WriteString(b.ToolName)
				sb.WriteByte(' ')
				sb.Write(b.Input)
				sb.WriteByte(' ')
			}
		}
	}
	writeBlocks(req.System)
	for _, m := range req.Messages {
		writeBlocks(m.Content)
	}
	return sb.String()
}
