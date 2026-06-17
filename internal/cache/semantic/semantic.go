// Package semantic implements the Tier-3 confidence-gated cache (PLAN.md §7.4).
//
// A request is reduced to its query text and matched against a per-namespace
// corpus scoped to the request's (tenant, provider, model). Scoping is
// structural — each namespace has its own indexes, so a lookup can never even
// see, let alone return, another tenant's or model's entry.
//
// Two retrieval modes share the same gate:
//   - cosine-only (M4): embed the query, take the nearest neighbour by cosine.
//   - hybrid (M5): combine the embedding neighbours with BM25 lexical neighbours
//     via Reciprocal Rank Fusion, then rerank the fused candidates with a
//     feature model to pick the best one.
//
// In both modes a response is served only when the selected candidate's cosine
// similarity meets the per-route threshold (cosine is the trusted, calibrated
// confidence signal); hybrid changes which candidate is selected, never the
// safety floor.
package semantic

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/singleflight"

	"agentcache/internal/cache"
	"agentcache/internal/cache/keying"
	"agentcache/internal/embed"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

const defaultTopK = 10

// docMeta holds the per-document signals the hybrid reranker needs.
type docMeta struct {
	tokens  []string
	toolSet []string
}

// corpus is one namespace's retrieval state. vec and bm25 are individually
// concurrency-safe; mu guards the docs map (read in selectBest, written in
// Store) against concurrent request goroutines.
type corpus struct {
	vec  store.VectorIndex
	bm25 *BM25 // nil in cosine-only mode
	mu   sync.RWMutex
	docs map[string]*docMeta // populated in hybrid mode; guarded by mu
}

// Path is the semantic cache lane. It implements cache.Path.
type Path struct {
	emb       embed.Embedder
	newIndex  func() store.VectorIndex
	kv        store.KV
	threshold float64
	ttl       time.Duration
	topK      int

	hybrid   bool
	reranker Reranker
	rrfC     float64

	// thresholdFn, when set, supplies a per-request serve threshold that
	// overrides the static threshold (Pattern 5 "gated by learned threshold",
	// PLAN.md §10). It returns ok=false when no learned threshold is available
	// yet, in which case the static threshold is used. Read-only after wiring.
	thresholdFn ThresholdFunc

	// dist, when set (distributed mode, PLAN.md §8), replicates locally-stored
	// vectors to the shared store and hydrates a namespace's vectors from it the
	// first time this instance looks the namespace up. nil = single-binary mode
	// (purely in-process indexes). Read-only after wiring.
	dist Distributor

	// ttlCtl, when set, derives a per-route store TTL from the configured base TTL
	// (M12 adaptive TTL). nil = static ttl. Read-only after wiring.
	ttlCtl cache.TTLController

	// negationGuard, when true, vetoes a serve whose candidate disagrees with the
	// query on a negation/antonym token (M14 safety veto). Serve-path only — it
	// never affects LookupScored (shadow). Read-only after wiring.
	negationGuard bool

	// serveVerifier, when set, is a second-stage content-aware gate (PLAN_V2 Tier-0
	// #1): on a would-be live hit that cleared the cosine threshold it judges whether
	// the cached answer actually applies, and VETOES (forwards) on a no/error. It is
	// what lets the lane serve live SAFELY despite cosine being unable to separate
	// entity-swap near-duplicates. Serve-path only (never affects LookupScored /
	// shadow, so shadow keeps measuring raw cosine and the judge cost is bounded to
	// live hits). Read-only after wiring.
	serveVerifier ServeVerifier

	// refuseLiveServe, when true, makes Lookup NEVER serve a hit regardless of the
	// route mode — the serve-TIME enforcement of the bag-baseline safety invariant
	// (M22.6). Set when the embedder is the lexical bag baseline and allow_bag_live
	// is off, so that a mode flip from ANY source (config, dashboard, or a hydrated/
	// broadcast control-plane override — M17) can never re-enable unsafe live serving
	// on the baseline. The boot-time mode demotion (enforceEmbedderSafety) is a UX
	// signal; this is the guarantee. LookupScored (shadow) is unaffected, so the lane
	// keeps accumulating evidence. Read-only after wiring.
	refuseLiveServe bool

	mu      sync.Mutex
	corpora map[string]*corpus

	// hydration de-dups and gates first-touch namespace hydration in distributed
	// mode. hydGroup coalesces concurrent first lookups of a cold namespace into a
	// single Redis fan (no thundering herd) and makes the others WAIT for it (no
	// false miss on a half-populated corpus); hydrated records the namespaces that
	// hydrated SUCCESSFULLY, so a transient backend error simply retries on the
	// next lookup rather than permanently blinding the instance.
	hydGroup singleflight.Group
	hydMu    sync.Mutex
	hydrated map[string]bool
}

// Distributor shares the per-namespace vector index across proxy instances
// (PLAN.md §8). It is implemented by store.RedisVectorReplicator and wired in
// only for distributed deployments; the single-binary build leaves it nil.
//
// Response bodies are stored in the shared L2, so a hydrated vector always
// resolves to a retrievable response. Replication is best-effort by contract: an
// implementation must not block a cache operation indefinitely on a backend
// error, and Replicate must not block the request path at all.
type Distributor interface {
	// Replicate persists a vector stored locally and makes it discoverable by
	// peers, with the same TTL as the response body so the two expire together.
	// It must not block the caller (the implementation runs it asynchronously).
	// id is the semantic value id ("{ns}#{hash}").
	Replicate(id string, vec []float32, meta map[string]string, ttl time.Duration)
	// Hydrate feeds every vector persisted for ns to add, so a namespace written
	// on one instance becomes searchable on another. It is bounded by ctx and
	// returns an error if the namespace could not be fully loaded, so the caller
	// can retry on a later lookup rather than caching a partial/empty corpus.
	Hydrate(ctx context.Context, ns string, add func(id string, vec []float32, meta map[string]string)) error
}

// SetDistributor installs the distributed vector replicator (Distributor). Like
// SetThresholdFunc it must be called during wiring, before the path serves
// traffic; it is not safe to change concurrently with Lookup/Store.
func (p *Path) SetDistributor(d Distributor) { p.dist = d }

// ThresholdFunc returns a per-request serve threshold and whether one applies.
type ThresholdFunc func(req *provider.CanonicalRequest) (float64, bool)

// SetThresholdFunc installs a learned-threshold provider (Pattern 5). It must be
// called during wiring, before the path serves traffic; it is not safe to change
// concurrently with Lookup.
func (p *Path) SetThresholdFunc(fn ThresholdFunc) { p.thresholdFn = fn }

// SetTTLController installs an adaptive-TTL controller (M12). Like the other
// wiring setters it must be called before the path serves traffic (read-only
// afterwards). When unset the lane stores with the static configured TTL.
func (p *Path) SetTTLController(c cache.TTLController) { p.ttlCtl = c }

// SetNegationGuard enables the default-off negation/antonym serve veto (M14). It
// only ever turns a hit into a miss (fail toward forwarding). Wiring-time only.
func (p *Path) SetNegationGuard(on bool) { p.negationGuard = on }

// SetServeVerifier installs the second-stage serve verifier (PLAN_V2 Tier-0 #1). It
// only ever turns a live hit into a miss (fail toward forwarding), so it can prevent
// a false positive but never cause one. Wiring-time only (read-only afterwards).
func (p *Path) SetServeVerifier(v ServeVerifier) { p.serveVerifier = v }

// SetRefuseLiveServe enforces the bag-baseline serve veto (M22.6): when on, Lookup
// returns a miss for every request, so the semantic lane can be promoted to live in
// the mode registry yet still never SERVE on the lexical baseline. It is the durable
// counterpart to the boot-time demotion — immune to a mode flip from config, the
// dashboard, or a hydrated/broadcast control-plane override. Shadow (LookupScored)
// still observes. Wiring-time only.
func (p *Path) SetRefuseLiveServe(on bool) { p.refuseLiveServe = on }

// CanServeLive reports whether the lane would actually serve a live hit — false when
// the bag-baseline serve veto (SetRefuseLiveServe) is on, so the lane refuses every
// live serve regardless of mode. The auto-promotion controller consults it as the
// authoritative promotability guard: it must never flip a route to live that this same
// lane would then refuse to serve. It reads the wiring-time flag, so it is the SAME
// authority the serve path (Lookup) enforces, not a parallel copy.
func (p *Path) CanServeLive() bool { return !p.refuseLiveServe }

// effectiveTTL returns the per-route TTL for req, falling back to the static
// configured TTL when no controller is wired (the default).
func (p *Path) effectiveTTL(req *provider.CanonicalRequest) time.Duration {
	if p.ttlCtl == nil {
		return p.ttl
	}
	return p.ttlCtl.TTLFor(cache.Route{
		Path: cache.PathSemantic, Provider: string(req.Provider), Model: req.Model, Tenant: req.Tenant,
	}, p.ttl)
}

// serveThreshold resolves the effective serve threshold for req: the learned
// threshold when available, else the configured static threshold.
func (p *Path) serveThreshold(req *provider.CanonicalRequest) float64 {
	if p.thresholdFn != nil {
		if t, ok := p.thresholdFn(req); ok {
			return t
		}
	}
	return p.threshold
}

// New builds a cosine-only semantic path (M4). emb produces query embeddings;
// newIndex builds a fresh per-namespace vector index; kv stores cached
// responses; threshold is the minimum cosine similarity to serve; ttl bounds
// stored responses.
func New(emb embed.Embedder, newIndex func() store.VectorIndex, kv store.KV, threshold float64, ttl time.Duration) *Path {
	return &Path{
		emb: emb, newIndex: newIndex, kv: kv,
		threshold: threshold, ttl: ttl, topK: defaultTopK,
		corpora:  make(map[string]*corpus),
		hydrated: make(map[string]bool),
	}
}

// NewHybrid builds a hybrid semantic path (M5): cosine + BM25 fused by RRF and
// reranked. The cosine threshold still gates serving. A nil reranker uses
// DefaultReranker; rrfC<=0 uses the default RRF constant.
func NewHybrid(emb embed.Embedder, newIndex func() store.VectorIndex, kv store.KV, threshold float64, ttl time.Duration, reranker Reranker, rrfC float64) *Path {
	if reranker == nil {
		reranker = DefaultReranker()
	}
	p := New(emb, newIndex, kv, threshold, ttl)
	p.hybrid = true
	p.reranker = reranker
	p.rrfC = rrfC
	return p
}

// Name reports the cache path identity.
func (p *Path) Name() cache.Name { return cache.PathSemantic }

var _ cache.Path = (*Path)(nil)
var _ cache.Scored = (*Path)(nil)

// Lookup selects the best candidate for req (cosine-only or hybrid) and returns
// the stored response when its cosine similarity meets the threshold.
func (p *Path) Lookup(ctx context.Context, req *provider.CanonicalRequest) (*provider.CanonicalResponse, bool, error) {
	// Serve-time bag-baseline veto (M22.6): never serve a live hit on the lexical
	// baseline, whatever the route mode says. Shadow still observes via LookupScored.
	if p.refuseLiveServe {
		return nil, false, nil
	}
	// Exact-match fast path: serve a byte-identical repeat (same RawHash, same
	// tenant-isolated namespace) WITHOUT embedding. This is the collision-proof
	// complement to the vector path below — it reads the exact, length-prefixed,
	// tenant-first key Store wrote, so it can never serve another tenant's or a
	// merely-similar request's bytes, and it works for prompts far larger than any
	// embedder's context window (where the vector path's embed call would fail). A
	// byte-identical request has an identical queryText, hence cosine 1.0 by
	// construction, so it is gated by the SAME serve threshold (the learned one when
	// present): when 1.0 < threshold the route is withheld here too, preserving the
	// "threshold is the single serve gate" contract (Pattern 5 / pattern5_test). The
	// negation guard is skipped (it can never fire on identical text), but the serve
	// verifier still runs when configured — the contract is that it gates EVERY live
	// serve (veto-only, never causes an FP), so honoring it on the exact path keeps
	// that invariant intact; a veto or error is a clean miss (fail toward forwarding).
	if 1.0 >= p.serveThreshold(req) {
		if id, ierr := idFor(req); ierr == nil {
			if raw, found, gerr := p.kv.Get(ctx, valueKey(id)); gerr == nil && found {
				var out provider.CanonicalResponse
				if json.Unmarshal(raw, &out) == nil {
					if p.serveVerifier != nil {
						serve, verr := p.serveVerifier.Verify(ctx, queryText(req), answerText(&out))
						if verr != nil || !serve {
							return nil, false, nil
						}
					}
					return &out, true, nil
				}
			}
		}
	}
	id, resp, cos, had, c, err := p.bestCandidate(ctx, req)
	if err != nil || !had {
		return nil, false, err
	}
	// Cosine is the trusted confidence signal in both modes: never serve a
	// zero/negative or below-threshold match (guards against false hits even at
	// a pathologically low threshold). The threshold is the learned one when
	// available (Pattern 5), else the configured static threshold.
	if cos <= 0 || cos < p.serveThreshold(req) {
		return nil, false, nil
	}
	// Optional negation/antonym veto (M14): a lexical embedder can rank the
	// semantic OPPOSITE of the query as a near-identical match. If query and
	// candidate disagree on a polarity token, forward instead of serving. Veto
	// only — never turns a miss into a hit. Candidate tokens exist in hybrid mode.
	if p.negationGuard {
		if negationMismatch(embed.Tokenize(queryText(req)), p.candidateTokens(c, id)) {
			return nil, false, nil
		}
	}
	// Second-stage content-aware veto (PLAN_V2 Tier-0 #1): the cosine gate cannot
	// separate entity-swap near-duplicates, so a content-aware judge decides whether
	// the cached answer actually applies. Veto (forward) on a no OR any error — fail
	// toward forwarding, so the verifier can only prevent a false positive, never
	// cause one. It runs only here (live serve), never in LookupScored (shadow), so
	// shadow keeps observing raw cosine and the judge cost is bounded to live hits.
	if p.serveVerifier != nil {
		serve, verr := p.serveVerifier.Verify(ctx, queryText(req), answerText(resp))
		if verr != nil || !serve {
			return nil, false, nil
		}
	}
	return resp, true, nil
}

// candidateTokens returns the stored query tokens of candidate id (hybrid mode),
// read under the corpus lock. The returned slice is set once at Store and never
// mutated, so it is safe to read without copying. Returns nil in cosine-only mode
// (where no tokens are retained) — the negation guard then can't fire.
func (p *Path) candidateTokens(c *corpus, id string) []string {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if dm := c.docs[id]; dm != nil {
		return dm.tokens
	}
	return nil
}

// LookupScored selects the best candidate for req and returns it with its cosine
// score WITHOUT applying the serve threshold (cache.Scored). The shadow layer
// uses this to compare a would-be hit against the real upstream response and to
// calibrate thresholds. hadCandidate is false on a clean miss (empty namespace,
// no neighbours, or index/store skew).
func (p *Path) LookupScored(ctx context.Context, req *provider.CanonicalRequest) (*provider.CanonicalResponse, float64, bool, error) {
	_, resp, cos, had, _, err := p.bestCandidate(ctx, req)
	return resp, cos, had, err
}

// bestCandidate selects the best candidate for req and returns its id, response,
// cosine score, whether one existed, and the owning corpus — WITHOUT applying the
// serve threshold. It backs both LookupScored (shadow; drops id/corpus) and
// Lookup (serve; uses them for the negation veto), so the selection logic lives
// in one place.
func (p *Path) bestCandidate(ctx context.Context, req *provider.CanonicalRequest) (id string, resp *provider.CanonicalResponse, cosine float64, had bool, c *corpus, err error) {
	ns := nsKey(req)
	// Distributed mode (PLAN.md §8): a namespace this instance never wrote to may
	// still hold vectors stored by a peer. ensureHydrated loads them once, exactly
	// once across concurrent first lookups, and only marks the namespace done on a
	// successful load — so a transient backend error retries later rather than
	// caching an empty corpus. It is a no-op in single-binary mode.
	p.ensureHydrated(ctx, ns)
	c = p.corpus(ns, false)
	if c == nil {
		return "", nil, 0, false, nil, nil
	}
	qtext := queryText(req)
	vec, eerr := p.emb.Embed(qtext)
	if eerr != nil {
		return "", nil, 0, false, c, fmt.Errorf("semantic: embed: %w", eerr)
	}
	cosineHits := c.vec.Search(vec, p.topK)
	if len(cosineHits) == 0 {
		return "", nil, 0, false, c, nil
	}

	id, cosine = p.selectBest(req, qtext, cosineHits, c)

	raw, ok, gerr := p.kv.Get(ctx, valueKey(id))
	if gerr != nil {
		return id, nil, cosine, false, c, fmt.Errorf("semantic: get %q: %w", id, gerr)
	}
	if !ok {
		// Index/store skew: the selected vector's response body is gone (expired
		// from the shared L2, typically). Evict the dead vector from the local
		// index so it stops being selected on every future lookup — otherwise, in
		// distributed mode, hydrated-but-expired entries accumulate and degrade the
		// O(corpus) brute-force search. Then report a miss.
		p.evict(c, id)
		return id, nil, cosine, false, c, nil
	}
	var out provider.CanonicalResponse
	if uerr := json.Unmarshal(raw, &out); uerr != nil {
		return id, nil, cosine, false, c, fmt.Errorf("semantic: unmarshal %q: %w", id, uerr)
	}
	return id, &out, cosine, true, c, nil
}

// selectBest returns the chosen candidate id and its cosine similarity. In
// cosine-only mode it is simply the top cosine hit; in hybrid mode it fuses
// cosine and BM25 rankings with RRF and reranks the fused candidates.
func (p *Path) selectBest(req *provider.CanonicalRequest, qtext string, cosineHits []store.Hit, c *corpus) (id string, cosine float64) {
	cosByID := make(map[string]float64, len(cosineHits))
	cosList := make([]Scored, len(cosineHits))
	for i, h := range cosineHits {
		cosByID[h.ID] = float64(h.Score)
		cosList[i] = Scored{ID: h.ID, Score: float64(h.Score)}
	}

	if !p.hybrid || c.bm25 == nil {
		return cosineHits[0].ID, float64(cosineHits[0].Score)
	}

	qtokens := embed.Tokenize(qtext)
	bm25Hits := c.bm25.Search(qtokens, p.topK)
	bm25ByID := make(map[string]float64, len(bm25Hits))
	var maxBM25 float64
	for _, s := range bm25Hits {
		bm25ByID[s.ID] = s.Score
		if s.Score > maxBM25 {
			maxBM25 = s.Score
		}
	}

	fused := RRF(p.rrfC, cosList, bm25Hits)
	if len(fused) > p.topK {
		fused = fused[:p.topK]
	}

	qset := toolSetOf(req)
	bestID, bestCos, bestScore := cosineHits[0].ID, float64(cosineHits[0].Score), -1.0
	c.mu.RLock()
	for _, cand := range fused {
		cos := cosByID[cand.ID]
		var bm float64
		if maxBM25 > 0 {
			bm = bm25ByID[cand.ID] / maxBM25
		}
		var lenR, pfx, toolM float64 = 0, 0, 0
		// docMeta pointers are immutable once stored (Store replaces, never
		// mutates), so reading under RLock and using outside is safe.
		if dm := c.docs[cand.ID]; dm != nil {
			lenR = lenRatio(qtokens, dm.tokens)
			pfx = prefixOverlap(qtokens, dm.tokens)
			toolM = boolf(equalStrings(qset, dm.toolSet))
		}
		s := p.reranker.Score(Features{
			Cosine: clamp01(cos), BM25: bm, LenRatio: lenR,
			PrefixOverlap: pfx, ToolSetMatch: toolM, SameModel: 1,
		})
		if s > bestScore {
			bestScore, bestID, bestCos = s, cand.ID, cos
		}
	}
	c.mu.RUnlock()
	return bestID, bestCos
}

// Store indexes req's query under its namespace and persists resp.
//
// The response body is persisted under the EXACT, tenant-isolated key FIRST —
// before embedding — so a byte-identical repeat can be served by the exact-match
// fast path in Lookup even when the embedder is unavailable or rejects an over-long
// prompt. Embedding then adds the OPTIONAL vector/paraphrase capability; an embed
// failure there is non-fatal (degrade to exact-only caching) rather than failing
// the whole store, which previously cached nothing whenever a large agent prompt
// overflowed the embedder's context window.
func (p *Path) Store(ctx context.Context, req *provider.CanonicalRequest, resp *provider.CanonicalResponse) error {
	id, err := idFor(req)
	if err != nil {
		return fmt.Errorf("semantic: hash: %w", err)
	}
	ns := nsKey(req)
	b, err := json.Marshal(resp)
	if err != nil {
		return fmt.Errorf("semantic: marshal: %w", err)
	}
	// One per-route TTL for both the body and the replicated vector so they expire
	// together (the no-orphaned-vector invariant below).
	ttl := p.effectiveTTL(req)
	if err := p.kv.Set(ctx, valueKey(id), b, ttl); err != nil {
		return fmt.Errorf("semantic: set %q: %w", id, err)
	}
	// Vector index = the OPTIONAL paraphrase capability. Embed failure is non-fatal:
	// the exact body is already stored above, so a byte-identical repeat still hits.
	qtext := queryText(req)
	vec, eerr := p.emb.Embed(qtext)
	if eerr != nil {
		return nil
	}
	c := p.corpus(ns, true)
	meta := map[string]string{
		"tenant": req.Tenant, "provider": string(req.Provider), "model": req.Model,
	}
	c.vec.Add(id, vec, meta)
	// Distributed mode: replicate the vector so peers can hydrate this namespace.
	// The response body is already in the shared L2 (the kv.Set above), so a
	// hydrated vector always resolves to a retrievable response. Replicate carries
	// the same TTL as the body so the two expire together (no orphaned vectors),
	// and is asynchronous so a slow shared store never blocks the request.
	if p.dist != nil {
		p.dist.Replicate(id, vec, meta, ttl)
	}
	if p.hybrid {
		tokens := embed.Tokenize(qtext)
		c.bm25.Add(id, tokens)
		dm := &docMeta{tokens: tokens, toolSet: toolSetOf(req)}
		c.mu.Lock()
		c.docs[id] = dm
		c.mu.Unlock()
	}
	return nil
}

// PurgeNamespacePrefix drops every in-process namespace (its vector index, BM25
// index, and doc metadata) whose key starts with prefix, and clears the matching
// hydration markers so a later Store re-creates and (in distributed mode)
// re-hydrates the namespace. It backs the admin purge (M18): the KV purge removes
// the stored response bodies, and this removes the matching in-memory vectors so a
// hydrated vector can never resolve to a purged body.
//
// nsKey is "{len}:{tenant}{len}:{provider}...", so a tenant prefix is the
// length-prefixed "{len}:{tenant}" and a route prefix adds provider/model — both
// unambiguous (the length prefix prevents one tenant/route from matching another).
// Returns the number of namespaces dropped. Safe for concurrent use.
func (p *Path) PurgeNamespacePrefix(prefix string) int {
	p.mu.Lock()
	n := 0
	for ns := range p.corpora {
		if strings.HasPrefix(ns, prefix) {
			delete(p.corpora, ns)
			n++
		}
	}
	p.mu.Unlock()

	p.hydMu.Lock()
	for ns := range p.hydrated {
		if strings.HasPrefix(ns, prefix) {
			delete(p.hydrated, ns)
		}
	}
	p.hydMu.Unlock()
	return n
}

// corpus returns the namespace's corpus, optionally creating it.
func (p *Path) corpus(ns string, create bool) *corpus {
	p.mu.Lock()
	defer p.mu.Unlock()
	c := p.corpora[ns]
	if c == nil && create {
		c = &corpus{vec: p.newIndex()}
		if p.hybrid {
			c.bm25 = NewBM25()
			c.docs = make(map[string]*docMeta)
		}
		p.corpora[ns] = c
	}
	return c
}

// nsKey isolates the vector space per tenant, provider, model AND available tool
// set, with a length-prefixed encoding so the join is injective regardless of
// which bytes appear in the (client-controlled, unsanitized) model — no value
// can straddle a separator to collide two distinct tuples. This is the cardinal
// isolation property; it must hold by construction.
//
// The tool-set hash (Pattern 5, PLAN.md §10) means a cached tool-selection
// decision is only retrievable when the same set of tools is on offer; a request
// presenting a different tool set lands in a different namespace and can never be
// served a decision referencing a tool it cannot invoke. Tool-less requests all
// share the empty-set hash, so non-tool traffic is namespaced exactly as before.
func nsKey(req *provider.CanonicalRequest) string {
	ts := keying.ToolSetHash(req)
	return fmt.Sprintf("%d:%s%d:%s%d:%s%d:%s",
		len(req.Tenant), req.Tenant,
		len(req.Provider), req.Provider,
		len(req.Model), req.Model,
		len(ts), ts)
}

// ensureHydrated loads ns's vectors from the shared store exactly once per
// instance, the first time the namespace is looked up in distributed mode. It is
// a no-op in single-binary mode (dist == nil) and after a successful hydration.
//
// Concurrency: hydGroup coalesces concurrent first-touch calls for the same ns
// into one Redis fan and blocks the rest until it completes, so (a) there is no
// thundering herd of SMEMBERS+GETs and (b) no concurrent lookup searches a
// half-populated corpus and returns a false miss. Only a successful Hydrate marks
// the namespace done; a transient backend error leaves it unmarked so the next
// lookup retries instead of permanently serving misses.
func (p *Path) ensureHydrated(ctx context.Context, ns string) {
	if p.dist == nil {
		return
	}
	p.hydMu.Lock()
	done := p.hydrated[ns]
	p.hydMu.Unlock()
	if done {
		return
	}
	_, _, _ = p.hydGroup.Do(ns, func() (any, error) {
		p.hydMu.Lock()
		done := p.hydrated[ns]
		p.hydMu.Unlock()
		if done {
			return nil, nil
		}
		c := p.corpus(ns, true)
		err := p.dist.Hydrate(ctx, ns, func(id string, vec []float32, meta map[string]string) {
			c.vec.Add(id, vec, meta)
		})
		if err == nil {
			p.hydMu.Lock()
			p.hydrated[ns] = true
			p.hydMu.Unlock()
		}
		return nil, nil
	})
}

// evict removes a dead entry (one whose response body is gone) from a corpus's
// indexes so it is never selected again. Safe for concurrent use.
func (p *Path) evict(c *corpus, id string) {
	c.vec.Remove(id)
	if p.hybrid {
		if c.bm25 != nil {
			c.bm25.Remove(id)
		}
		c.mu.Lock()
		delete(c.docs, id)
		c.mu.Unlock()
	}
}

// Inject applies a vector pushed by a peer (distributed mode) into this
// instance's in-process index for the vector's namespace, but only if a corpus
// for that namespace already exists locally. A namespace with no local corpus is
// left untouched — it is hydrated wholesale the next time it is looked up — so
// Inject never creates unbounded empty corpora from broadcast traffic. Safe for
// concurrent use (corpus lookup and the index Add are individually locked).
//
// Like Hydrate, a pushed vector populates only the cosine index, not BM25/docs;
// cosine is the trusted gate, so a hydrated entry is served on the same safety
// floor as a locally-stored one, with reranker features defaulting conservatively.
func (p *Path) Inject(id string, vec []float32, meta map[string]string) {
	c := p.corpus(nsOfID(id), false)
	if c == nil {
		return
	}
	c.vec.Add(id, vec, meta)
}

// nsOfID recovers the namespace from a value id of the form "{ns}#{hash}". The
// hash is a hex digest with no '#', so the last '#' is the separator even if the
// namespace itself contains one.
func nsOfID(id string) string {
	if i := strings.LastIndexByte(id, '#'); i >= 0 {
		return id[:i]
	}
	return id
}

func valueKey(id string) string { return "sem:" + id }

// idFor returns the storage id for req: its tenant-isolated namespace joined to
// the raw request-body hash, "{nsKey}#{RawHash}". This is the SINGLE source of the
// exact key that Store writes and the exact-match Lookup path reads — keeping both
// sides identical by construction. nsKey is length-prefixed (tenant first), so the
// id can never straddle a separator to collide two distinct tenants/routes, and
// RawHash is injective over the request body, so the id identifies exactly one
// request shape. An error is returned only when the request can't be canonicalized.
func idFor(req *provider.CanonicalRequest) (string, error) {
	hash, err := keying.RawHash(req)
	if err != nil {
		return "", err
	}
	return nsKey(req) + "#" + hash, nil
}

// queryText reduces a request to the text used for matching: text blocks from
// the system prompt and messages, tool-result content, and tool calls (name +
// args), joined in order.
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

// ---- reranker feature helpers ----

func clamp01(x float64) float64 {
	if x < 0 {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

func boolf(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func lenRatio(a, b []string) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	lo, hi := len(a), len(b)
	if lo > hi {
		lo, hi = hi, lo
	}
	return float64(lo) / float64(hi)
}

func prefixOverlap(a, b []string) float64 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	common := 0
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			break
		}
		common++
	}
	return float64(common) / float64(max(len(a), len(b)))
}

// toolSetOf returns the sorted, de-duplicated tool names exposed by req.
func toolSetOf(req *provider.CanonicalRequest) []string {
	if len(req.Tools) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(req.Tools))
	out := make([]string, 0, len(req.Tools))
	for _, t := range req.Tools {
		if !seen[t.Name] {
			seen[t.Name] = true
			out = append(out, t.Name)
		}
	}
	sort.Strings(out)
	return out
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
