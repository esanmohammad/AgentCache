package store

import (
	"sort"
	"sync"
)

// Brute is an in-process, brute-force cosine vector index implementing
// VectorIndex. Vectors are assumed L2-normalized by the embedder, so cosine
// similarity is their dot product. It is the correct, dependency-free baseline
// for the <10k-vector regime called out in PLAN.md §8; an HNSW index can later
// drop in behind the same interface for larger corpora.
//
// Brute is safe for concurrent use.
type Brute struct {
	mu   sync.RWMutex
	dim  int
	ids  []string
	vecs [][]float32
	meta []map[string]string
	pos  map[string]int // id -> slot
	// max bounds the number of vectors a single (per-namespace) index holds (0 =
	// unbounded, the default). When full, inserting a NEW id evicts the
	// least-recently-WRITTEN entry (M22.8) — a per-namespace memory ceiling so a
	// real embedder driving corpus growth cannot turn the brute index into a
	// latency/memory DoS. Recency is by last write (insert or re-store); reads do
	// NOT refresh it — a deliberate cheap simplification (a true read-LRU or HNSW is
	// the follow-on for large corpora). used[i] is slot i's write tick; clock is the
	// monotonic source.
	max   int
	used  []uint64
	clock uint64
}

// NewBrute returns an empty, UNBOUNDED index for vectors of the given
// dimensionality (the historical default; no eviction).
func NewBrute(dim int) *Brute {
	return &Brute{dim: dim, pos: make(map[string]int)}
}

// NewBruteCapped returns an index bounded to at most maxEntries vectors, evicting
// the least-recently-written entry when a new id would exceed the cap. maxEntries
// <= 0 is unbounded (identical to NewBrute).
func NewBruteCapped(dim, maxEntries int) *Brute {
	b := NewBrute(dim)
	if maxEntries > 0 {
		b.max = maxEntries
	}
	return b
}

// Add inserts or replaces the vector for id. Vectors whose length does not
// match the index dimensionality are ignored (defensive; a mismatched embedder
// should never reach here). When a cap is set and a NEW id would exceed it, the
// least-recently-written existing entry is evicted first.
func (b *Brute) Add(id string, vec []float32, meta map[string]string) {
	if b.dim > 0 && len(vec) != b.dim {
		return
	}
	cp := append([]float32(nil), vec...)
	// Copy meta so a caller mutating its map after Add cannot tear a concurrent
	// reader's view.
	var m map[string]string
	if meta != nil {
		m = make(map[string]string, len(meta))
		for k, v := range meta {
			m[k] = v
		}
	}
	meta = m
	b.mu.Lock()
	defer b.mu.Unlock()
	b.clock++
	if i, ok := b.pos[id]; ok {
		b.vecs[i] = cp
		b.meta[i] = meta
		b.used[i] = b.clock // a re-store refreshes recency
		return
	}
	// New id: enforce the cap by evicting the least-recently-written entry.
	if b.max > 0 && len(b.ids) >= b.max {
		b.evictLRULocked()
	}
	b.pos[id] = len(b.ids)
	b.ids = append(b.ids, id)
	b.vecs = append(b.vecs, cp)
	b.meta = append(b.meta, meta)
	b.used = append(b.used, b.clock)
}

// evictLRULocked removes the slot with the smallest write tick. Caller holds the
// write lock and has confirmed the index is non-empty.
func (b *Brute) evictLRULocked() {
	if len(b.ids) == 0 {
		return
	}
	minSlot := 0
	for i := 1; i < len(b.used); i++ {
		if b.used[i] < b.used[minSlot] {
			minSlot = i
		}
	}
	b.removeSlotLocked(minSlot)
}

// Search returns the top-k entries by cosine similarity (dot product of
// normalized vectors), highest first.
func (b *Brute) Search(vec []float32, k int) []Hit {
	if k <= 0 {
		return nil
	}
	b.mu.RLock()
	defer b.mu.RUnlock()

	hits := make([]Hit, 0, len(b.ids))
	for i, v := range b.vecs {
		if len(v) != len(vec) {
			continue
		}
		var dot float32
		for j := range v {
			dot += v[j] * vec[j]
		}
		hits = append(hits, Hit{ID: b.ids[i], Score: dot, Meta: b.meta[i]})
	}
	// Deterministic order: by score desc, then id asc to break ties (stable
	// choice across runs and instances, important for distributed agreement).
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

// Remove deletes id from the index (swap-removal; order is not preserved).
func (b *Brute) Remove(id string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	i, ok := b.pos[id]
	if !ok {
		return
	}
	b.removeSlotLocked(i)
}

// removeSlotLocked swap-removes slot i, keeping ids/vecs/meta/used and the pos
// index consistent. Caller holds the write lock.
func (b *Brute) removeSlotLocked(i int) {
	id := b.ids[i]
	last := len(b.ids) - 1
	if i != last {
		b.ids[i] = b.ids[last]
		b.vecs[i] = b.vecs[last]
		b.meta[i] = b.meta[last]
		b.used[i] = b.used[last]
		b.pos[b.ids[i]] = i
	}
	b.ids = b.ids[:last]
	b.vecs = b.vecs[:last]
	b.meta = b.meta[:last]
	b.used = b.used[:last]
	delete(b.pos, id)
}

// Len reports the number of indexed vectors.
func (b *Brute) Len() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return len(b.ids)
}

var _ VectorIndex = (*Brute)(nil)
