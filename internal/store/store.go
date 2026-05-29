// Package store defines storage abstractions: a byte KV (L1/L2/Redis) and a
// vector index. See PLAN.md §8.
package store

import (
	"context"
	"time"
)

// KV is a byte key/value store with TTL. Implemented by ristretto (L1), bbolt
// (L2) and redis (distributed) behind the same interface.
type KV interface {
	Get(ctx context.Context, key string) (val []byte, ok bool, err error)
	Set(ctx context.Context, key string, val []byte, ttl time.Duration) error
	Del(ctx context.Context, key string) error
}

// Hit is a vector search result.
type Hit struct {
	ID    string
	Score float32
	Meta  map[string]string
}

// VectorIndex is an approximate-nearest-neighbour index over embeddings.
type VectorIndex interface {
	Add(id string, vec []float32, meta map[string]string)
	Search(vec []float32, k int) []Hit
	Remove(id string)
}
