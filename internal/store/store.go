// Package store defines storage abstractions: a byte KV (L1/L2/Redis) and a
// vector index. See PLAN.md §8.
package store

import (
	"context"
	"errors"
	"time"
)

// KV is a byte key/value store with TTL. Implemented by ristretto (L1), bbolt
// (L2) and redis (distributed) behind the same interface.
type KV interface {
	Get(ctx context.Context, key string) (val []byte, ok bool, err error)
	Set(ctx context.Context, key string, val []byte, ttl time.Duration) error
	Del(ctx context.Context, key string) error
}

// Scanner is an OPTIONAL capability some KV backends provide: enumerate keys
// sharing a prefix. It is deliberately NOT part of KV (ristretto/L1 cannot
// enumerate cheaply, and most call sites never need it). The purge/admin path
// (M18) uses it to find a tenant's keys for a tenant-scoped invalidation; callers
// type-assert for it and fall back to ErrScanUnsupported when absent.
//
// fn is called once per matching key in unspecified order; returning a non-nil
// error stops the scan and is propagated. Implementations must not hold an
// exclusive store lock across fn (so fn may call back into the store, e.g. Del).
type Scanner interface {
	Scan(ctx context.Context, prefix string, fn func(key string) error) error
}

// ErrScanUnsupported is returned when a Scan is requested of a KV that does not
// implement Scanner (e.g. the in-memory L1 alone).
var ErrScanUnsupported = errors.New("store: scan not supported by this backend")

// VersionedKV is an OPTIONAL KV capability: an ATOMIC compare-by-version put. It
// is the control plane's consensus-lite primitive (M24): a slow peer's blind write
// can no longer drop a higher-versioned per-route mode state across the cluster.
//
// The stored value MUST begin with a sortable version header followed by a newline
// ("<header>\n<payload>"). SetIfNewer writes val (which carries that header) IFF
// the supplied header sorts STRICTLY AFTER the header of the value currently stored
// under key — or nothing is stored — and reports whether it wrote. The compare +
// write are one atomic step on the backend (a Redis EVAL), so concurrent writers
// from different processes cannot lose an update. Callers type-assert for it and
// fall back to a coarser read-compare-write when it is absent (e.g. a single-process
// bbolt durable tier, where a process-local lock already serializes writers).
//
// Header ordering must be lexical so a byte-string >= comparison matches the
// caller's logical version order (the control plane zero-pads the counter to a
// fixed width and appends the origin, so lexical order == (counter, origin) order).
type VersionedKV interface {
	SetIfNewer(ctx context.Context, key, header string, val []byte, ttl time.Duration) (wrote bool, err error)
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
