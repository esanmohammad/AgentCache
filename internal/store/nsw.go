package store

import (
	"container/heap"
	"math"
	"sort"
	"sync"
)

// NSW is an in-process, single-layer Navigable Small World approximate-nearest-
// neighbour index implementing VectorIndex. It is the OPT-IN large-corpus
// alternative to Brute (selected by routes.semantic.index: hnsw): Brute scans every
// vector on every query (O(n)), while NSW navigates a small-world graph and visits
// only O(ef·degree) nodes per query, so search cost stays near-constant as a
// namespace's corpus grows. Vectors are assumed L2-normalized by the embedder, so
// cosine similarity is their dot product (identical scoring to Brute).
//
// WHY single-layer (NSW, not full multi-layer HNSW): the layer hierarchy only
// improves the constant on the descent to the query's neighbourhood; at this scale
// (per-namespace cap 50k, dim 384/768, small k) a single layer with a wide beam
// already gives the dominant asymptotic win, and it removes a whole class of subtle
// multi-layer failure modes (level-distribution skew, empty upper layers, entry-point
// demotion across layers). The graph quality that the layer hierarchy would have
// provided is recovered by the connectivity-preserving heuristic neighbour selection
// (selectNeighbors) plus a wide search beam (efSearch).
//
// SAFETY (the cardinal invariant is structural, not internal to this type): the
// semantic lane constructs ONE index per (tenant,provider,model,tool-set) namespace
// via its newIndex factory, exactly as it does for Brute, so an NSW instance can
// never physically hold two namespaces' vectors — tenant isolation is independent of
// every graph/tombstone/rebuild detail below. And an APPROXIMATE result is safe here:
// a recall miss (the graph fails to surface the true nearest neighbour) only yields a
// CACHE MISS — the request forwards upstream — never a wrong or cross-tenant serve.
// The cosine serve threshold and the LLM serve-verifier still gate correctness
// downstream, unchanged. So NSW optimizes for recall@k near the serve threshold and
// for Add/Remove/replace correctness, NOT for exactness.
//
// DETERMINISM: NSW is fully deterministic given a fixed insertion/replace/remove
// ORDER (no randomness is used — single layer needs no level draw, and the search
// uses a single deterministic entry point). It is NOT order-independent the way Brute
// is: two distributed instances that hydrate the same vectors in a DIFFERENT order
// (e.g. Redis-set iteration order vs original write order) build different graphs and
// may surface slightly different candidate SETS → divergent cache HIT-RATE across
// instances. That is a hit-rate/agreement effect only (recall-only, miss-only by the
// safety argument above), never an isolation or correctness issue; within whatever
// candidate set a search does find, results are still sorted by (score desc, id asc)
// identically to Brute, so local ordering is stable.
//
// NSW is safe for concurrent use: Search takes a read lock (concurrent), Add/Remove
// take the write lock. The only mutable search state (the visited set, the heaps) is
// allocated per call, so concurrent searches share nothing mutable.
type NSW struct {
	mu  sync.RWMutex
	dim int

	nodes []nswNode        // slot-indexed arena; a slot is stable until a rebuild renumbers it
	pos   map[string]int32 // id -> slot, LIVE nodes only (a tombstone is removed so re-Add is a fresh insert)
	entry int32            // entry-point slot; -1 when the index holds no live nodes
	live  int              // count of non-tombstoned nodes
	dead  int              // count of tombstoned-but-not-yet-reclaimed nodes

	// graph parameters (hardcoded v1 defaults; see the nsw* consts).
	mNeighbors int // neighbours selected for a new node
	mMax       int // hard degree cap; an overflowing node is pruned back to this
	efConstr   int // beam width while inserting (graph build quality)
	efSearch   int // beam width while querying (the recall knob)

	// cap / LRU — identical contract to Brute's NewBruteCapped.
	max   int    // 0 = unbounded
	clock uint64 // monotonic write tick (insert OR replace); reads do NOT advance it

	// rebuildAt is the tombstone fraction dead/(live+dead) at or above which Remove/
	// eviction triggers a copy-out rebuild that reclaims tombstones and heals graph
	// connectivity. Bounds wasted memory to ~live/(1-rebuildAt) and tombstone-skip work
	// to ~rebuildAt of a traversal.
	rebuildAt float64
}

// nswNode is one graph vertex. neighbours are SLOT indices (not ids), so a distance
// probe needs no map lookup; a slot is stable for a node's lifetime and only
// renumbered by a full rebuild (which rewrites every edge).
type nswNode struct {
	id   string
	vec  []float32
	meta map[string]string
	nbrs []int32
	dead bool   // tombstone: skipped in results, still traversed as a routing waypoint
	used uint64 // LRU write tick (insert or re-store); reads do not refresh it
}

const (
	nswM         = 16   // neighbours per new node
	nswMmax      = 32   // degree cap (2*M for the single layer)
	nswEfConstr  = 64   // insert beam width (>= efSearch so the graph is built at least as well as it is queried)
	nswEfSearch  = 64   // search beam width — the primary recall knob
	nswRebuildAt = 0.30 // rebuild when >=30% of slots are tombstones
)

// NewNSW returns an empty, UNBOUNDED single-layer NSW index for vectors of the given
// dimensionality. A dim <= 0 disables the length check (any length accepted), mirroring
// Brute, though in practice the embedder's true dim is always passed.
func NewNSW(dim int) *NSW { return newNSW(dim, 0) }

// NewNSWCapped returns an index bounded to at most maxEntries LIVE vectors, tombstoning
// the least-recently-WRITTEN entry when a new id would exceed the cap (the same LRU
// contract as NewBruteCapped). maxEntries <= 0 is unbounded.
func NewNSWCapped(dim, maxEntries int) *NSW {
	if maxEntries < 0 {
		maxEntries = 0
	}
	return newNSW(dim, maxEntries)
}

func newNSW(dim, max int) *NSW {
	return &NSW{
		dim: dim, pos: make(map[string]int32), entry: -1,
		mNeighbors: nswM, mMax: nswMmax, efConstr: nswEfConstr, efSearch: nswEfSearch,
		max: max, rebuildAt: nswRebuildAt,
	}
}

// dot is the similarity primitive (cosine, since inputs are L2-normalized). Lengths are
// equal by construction (dim enforced on Add); the min guard is purely defensive against
// a mismatched query reaching the inner loop.
func dotf(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var s float32
	for i := 0; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

// Add inserts or REPLACES the vector for id. A wrong-dimension or non-finite vector is
// dropped (defensive; a mismatched/garbage embedder must never corrupt the graph),
// matching Brute's drop-on-mismatch. Replace is implemented as tombstone-old +
// fresh-insert, which both refreshes LRU recency and re-links the moved vector into the
// graph from scratch (no stale edges, no self-loop).
func (n *NSW) Add(id string, vec []float32, meta map[string]string) {
	if n.dim > 0 && len(vec) != n.dim {
		return
	}
	// Defensive copy + non-finite reject, BEFORE taking the lock. A NaN/Inf component
	// would poison every dot comparison it touches, so such a vector is dropped.
	cp := make([]float32, len(vec))
	for i, x := range vec {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return
		}
		cp[i] = x
	}
	var m map[string]string
	if meta != nil {
		m = make(map[string]string, len(meta))
		for k, v := range meta {
			m[k] = v
		}
	}

	n.mu.Lock()
	defer n.mu.Unlock()
	n.clock++
	if slot, ok := n.pos[id]; ok {
		// REPLACE: tombstone the old slot (live--, dead++, entry reassigned if needed),
		// then fall through to a fresh insert of the new vector. Net live is unchanged,
		// so the cap check below cannot evict on a replace — matching Brute's "re-store
		// refreshes recency, never evicts".
		n.tombstoneLocked(slot)
	}
	if n.max > 0 && n.live >= n.max {
		n.evictLRULocked()
	}
	n.insertLocked(id, cp, m, n.clock)
	n.maybeRebuildLocked()
}

// insertLocked appends a new node and links it into the graph. Caller holds the write
// lock. used is the LRU tick to record (Add passes the live clock; rebuild passes the
// survivor's preserved tick).
func (n *NSW) insertLocked(id string, vec []float32, meta map[string]string, used uint64) {
	slot := int32(len(n.nodes))
	n.nodes = append(n.nodes, nswNode{id: id, vec: vec, meta: meta, used: used})
	n.pos[id] = slot
	n.live++
	if n.entry < 0 {
		n.entry = slot
		return
	}
	// Candidate neighbours: a beam search from the entry point. The just-appended slot
	// has no in-edges and is not the entry, so the search can never reach it — no
	// self-link is possible.
	cands := n.searchLayerLocked(vec, n.efConstr)
	sel := n.selectNeighbors(vec, cands, n.mNeighbors)
	n.nodes[slot].nbrs = sel
	// Link bidirectionally and prune any neighbour that overflows the degree cap.
	for _, nb := range sel {
		n.nodes[nb].nbrs = append(n.nodes[nb].nbrs, slot)
		if len(n.nodes[nb].nbrs) > n.mMax {
			n.pruneLocked(nb)
		}
	}
}

// distItem is a (slot, distance) pair where distance = -dot (smaller = nearer), so the
// usual nearest-neighbour heap framing applies. Heaps below order by this distance.
type distItem struct {
	slot int32
	dist float32
}

// distHeap is a binary heap over distItems. When min, the root is the SMALLEST distance
// (nearest) — used for the candidate frontier (expand nearest-first). When !min, the root
// is the LARGEST distance (farthest) — used for the bounded result set (evict the worst).
type distHeap struct {
	items []distItem
	min   bool
}

func (h distHeap) Len() int { return len(h.items) }
func (h distHeap) Less(i, j int) bool {
	if h.min {
		return h.items[i].dist < h.items[j].dist
	}
	return h.items[i].dist > h.items[j].dist
}
func (h distHeap) Swap(i, j int) { h.items[i], h.items[j] = h.items[j], h.items[i] }
func (h *distHeap) Push(x any)   { h.items = append(h.items, x.(distItem)) }
func (h *distHeap) Pop() any {
	old := h.items
	k := len(old)
	it := old[k-1]
	h.items = old[:k-1]
	return it
}

// searchLayerLocked is the greedy best-first beam search over the single layer, returning
// up to ef LIVE result items (unordered — the caller sorts). Caller holds at least the
// read lock.
//
// Tombstone handling (the critical correctness call): a dead node is NEVER admitted to
// the result set, but it IS expanded as a routing WAYPOINT — its out-edges are followed —
// so the live graph stays navigable even when up to rebuildAt of nodes are tombstones.
// (Skipping a dead node's edges entirely is the classic "graph silently disconnects,
// recall craters" bug; here deletes accumulate as on-path tombstones and must be crossed.)
// This is the canonical hnswlib formulation: a neighbour is pushed to the candidate
// frontier whenever it could still improve the result (or the result is not yet full),
// regardless of liveness; only result admission tests dead.
func (n *NSW) searchLayerLocked(q []float32, ef int) []distItem {
	if n.entry < 0 {
		return nil
	}
	visited := make(map[int32]struct{})
	cand := &distHeap{min: true} // frontier: expand nearest unexpanded first
	res := &distHeap{min: false} // result: root is the current worst (farthest) live hit

	epDist := -dotf(q, n.nodes[n.entry].vec)
	visited[n.entry] = struct{}{}
	heap.Push(cand, distItem{n.entry, epDist})
	if !n.nodes[n.entry].dead {
		heap.Push(res, distItem{n.entry, epDist})
	}

	for cand.Len() > 0 {
		c := heap.Pop(cand).(distItem)
		// Termination: once we hold ef live results, stop as soon as the nearest
		// unexpanded candidate is farther than the worst kept result — nothing reachable
		// from here can improve the result. (When res holds < ef, worst() is +Inf, so we
		// keep exploring; this also drives free exploration when the entry region is dead.)
		if res.Len() >= ef && c.dist > heapWorst(res) {
			break
		}
		for _, nb := range n.nodes[c.slot].nbrs {
			if _, seen := visited[nb]; seen {
				continue
			}
			visited[nb] = struct{}{}
			d := -dotf(q, n.nodes[nb].vec)
			if res.Len() < ef || d < heapWorst(res) {
				heap.Push(cand, distItem{nb, d}) // expand dead or live alike (waypoint)
				if !n.nodes[nb].dead {
					heap.Push(res, distItem{nb, d})
					if res.Len() > ef {
						heap.Pop(res) // drop the worst (max-heap root)
					}
				}
			}
		}
	}
	return res.items
}

// heapWorst peeks the worst (largest) distance held by a max-heap result set, or +Inf
// when empty (so an empty result admits everything and never terminates early).
func heapWorst(res *distHeap) float32 {
	if len(res.items) == 0 {
		return float32(math.Inf(1))
	}
	return res.items[0].dist
}

// selectNeighbors picks up to m neighbours for base from the candidate set using HNSW's
// connectivity-preserving heuristic (Malkov & Yashunin Algorithm 4): a candidate is kept
// only if it is nearer to base than to any already-kept neighbour, which preserves
// long-range "bridge" edges that naive nearest-m pruning would orphan (the documented
// reason HNSW does not just keep the m closest). If the heuristic keeps fewer than m, the
// remaining closest candidates backfill the degree (keepPrunedConnections) so navigability
// is not starved. NOTE: this sorts cands in place; callers must not rely on its order after.
func (n *NSW) selectNeighbors(base []float32, cands []distItem, m int) []int32 {
	sort.Slice(cands, func(i, j int) bool { return cands[i].dist < cands[j].dist })
	result := make([]int32, 0, m)
	for _, c := range cands {
		if len(result) >= m {
			break
		}
		keep := true
		for _, r := range result {
			// dist(c, r) < dist(c, base) ⇒ c sits nearer an already-kept neighbour than
			// to base, so the edge to c is redundant with r — drop it (preserves diversity).
			if -dotf(n.nodes[c.slot].vec, n.nodes[r].vec) < c.dist {
				keep = false
				break
			}
		}
		if keep {
			result = append(result, c.slot)
		}
	}
	// Backfill to keep degree near m so the graph stays navigable.
	if len(result) < m {
		for _, c := range cands {
			if len(result) >= m {
				break
			}
			dup := false
			for _, r := range result {
				if r == c.slot {
					dup = true
					break
				}
			}
			if !dup {
				result = append(result, c.slot)
			}
		}
	}
	return result
}

// pruneLocked trims an over-degree node back to mMax using the same heuristic selection,
// so pruning drops redundant edges in preference to diverse bridges. Caller holds the
// write lock.
func (n *NSW) pruneLocked(slot int32) {
	nd := &n.nodes[slot]
	cands := make([]distItem, 0, len(nd.nbrs))
	for _, nb := range nd.nbrs {
		cands = append(cands, distItem{nb, -dotf(nd.vec, n.nodes[nb].vec)})
	}
	nd.nbrs = n.selectNeighbors(nd.vec, cands, n.mMax)
}

// Search returns the top-k LIVE entries by cosine similarity, highest first, with ties
// broken by id asc — identical ordering contract to Brute over whatever candidate set the
// graph search surfaces. Read-locked, so concurrent searches run in parallel.
func (n *NSW) Search(vec []float32, k int) []Hit {
	if k <= 0 {
		return nil
	}
	n.mu.RLock()
	defer n.mu.RUnlock()
	if n.entry < 0 {
		return nil
	}
	if n.dim > 0 && len(vec) != n.dim {
		return nil // a mismatched query must miss, not panic in the dot loop
	}
	ef := n.efSearch
	if k > ef {
		ef = k
	}
	items := n.searchLayerLocked(vec, ef)
	hits := make([]Hit, 0, len(items))
	for _, it := range items {
		nd := &n.nodes[it.slot]
		if nd.dead { // defensive: searchLayer never admits dead nodes
			continue
		}
		hits = append(hits, Hit{ID: nd.id, Score: -it.dist, Meta: nd.meta})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].ID < hits[j].ID
	})
	if len(hits) > k {
		hits = hits[:k]
	}
	return hits
}

// Remove tombstones id (idempotent if absent). The node and its edges stay physically in
// place so neighbour lists pointing at it remain valid — search crosses it as a waypoint
// but never returns it — and the slot is reclaimed only by a later rebuild. Tombstoning is
// therefore O(1) plus an amortized rebuild, never the O(degree) reverse-edge hunt a hard
// delete would need.
func (n *NSW) Remove(id string) {
	n.mu.Lock()
	defer n.mu.Unlock()
	slot, ok := n.pos[id]
	if !ok {
		return
	}
	n.tombstoneLocked(slot)
	n.maybeRebuildLocked()
}

// tombstoneLocked marks a slot dead and, if it was the entry point, reassigns the entry to
// a live node — preferring a live neighbour of the removed node (which is in the same
// connected component) and falling back to the first live node in the arena. Caller holds
// the write lock.
func (n *NSW) tombstoneLocked(slot int32) {
	nd := &n.nodes[slot]
	if nd.dead {
		return
	}
	nd.dead = true
	delete(n.pos, nd.id)
	n.live--
	n.dead++
	if n.entry == slot {
		n.entry = n.pickEntryLocked(slot)
	}
}

// pickEntryLocked chooses a new entry point after the old one was tombstoned: a live
// neighbour of old if any (same component, cheap), else the first live node in the arena
// (deterministic; the O(n) fallback only fires when every neighbour is also dead), else -1
// when the index holds no live nodes.
func (n *NSW) pickEntryLocked(old int32) int32 {
	for _, nb := range n.nodes[old].nbrs {
		if !n.nodes[nb].dead {
			return nb
		}
	}
	for i := range n.nodes {
		if !n.nodes[i].dead {
			return int32(i)
		}
	}
	return -1
}

// evictLRULocked tombstones the least-recently-WRITTEN live node, the LRU-cap eviction.
// O(n) scan like Brute's; it fires only on an insert that exceeds the cap, never on the
// hot search path. Caller holds the write lock and has confirmed live > 0.
func (n *NSW) evictLRULocked() {
	var minSlot int32 = -1
	var minUsed uint64
	for i := range n.nodes {
		if n.nodes[i].dead {
			continue
		}
		if minSlot < 0 || n.nodes[i].used < minUsed {
			minSlot = int32(i)
			minUsed = n.nodes[i].used
		}
	}
	if minSlot >= 0 {
		n.tombstoneLocked(minSlot)
	}
}

// maybeRebuildLocked rebuilds when tombstones reach rebuildAt of the slots. Caller holds
// the write lock.
func (n *NSW) maybeRebuildLocked() {
	if n.live > 0 && float64(n.dead) >= n.rebuildAt*float64(n.live+n.dead) {
		n.rebuildLocked()
	}
}

// rebuildLocked compacts the index: it snapshots the live nodes in ascending write-tick
// order (so LRU recency survives), discards all tombstones, and re-inserts each survivor
// through the normal insert path — which renumbers slots, rewrites every edge fresh
// (healing any connectivity damage that deletes caused), and resets the dead count. It is
// O(live · efConstr · degree) and runs under the write lock, so it lands on the write path
// (a Store after an upstream miss, or a Remove) — never on the concurrent Search path. The
// physical node count between rebuilds is bounded to ~live/(1-rebuildAt), the memory
// ceiling. Caller holds the write lock.
func (n *NSW) rebuildLocked() {
	type snap struct {
		id   string
		vec  []float32
		meta map[string]string
		used uint64
	}
	survivors := make([]snap, 0, n.live)
	for i := range n.nodes {
		if n.nodes[i].dead {
			continue
		}
		survivors = append(survivors, snap{n.nodes[i].id, n.nodes[i].vec, n.nodes[i].meta, n.nodes[i].used})
	}
	sort.Slice(survivors, func(i, j int) bool { return survivors[i].used < survivors[j].used })

	n.nodes = make([]nswNode, 0, len(survivors))
	n.pos = make(map[string]int32, len(survivors))
	n.entry = -1
	n.live = 0
	n.dead = 0
	for _, s := range survivors {
		// No cap check: the corpus only shrinks during a rebuild (survivors <= live <= max).
		n.insertLocked(s.id, s.vec, s.meta, s.used)
	}
}

// Len reports the number of live (non-tombstoned) indexed vectors.
func (n *NSW) Len() int {
	n.mu.RLock()
	defer n.mu.RUnlock()
	return n.live
}

var _ VectorIndex = (*NSW)(nil)
