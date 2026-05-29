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
}

// NewBrute returns an empty index for vectors of the given dimensionality.
func NewBrute(dim int) *Brute {
	return &Brute{dim: dim, pos: make(map[string]int)}
}

// Add inserts or replaces the vector for id. Vectors whose length does not
// match the index dimensionality are ignored (defensive; a mismatched embedder
// should never reach here).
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
	if i, ok := b.pos[id]; ok {
		b.vecs[i] = cp
		b.meta[i] = meta
		return
	}
	b.pos[id] = len(b.ids)
	b.ids = append(b.ids, id)
	b.vecs = append(b.vecs, cp)
	b.meta = append(b.meta, meta)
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
	last := len(b.ids) - 1
	if i != last {
		b.ids[i] = b.ids[last]
		b.vecs[i] = b.vecs[last]
		b.meta[i] = b.meta[last]
		b.pos[b.ids[i]] = i
	}
	b.ids = b.ids[:last]
	b.vecs = b.vecs[:last]
	b.meta = b.meta[:last]
	delete(b.pos, id)
}

// Len reports the number of indexed vectors.
func (b *Brute) Len() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return len(b.ids)
}

var _ VectorIndex = (*Brute)(nil)
