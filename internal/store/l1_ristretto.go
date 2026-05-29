package store

import (
	"context"
	"time"

	"github.com/dgraph-io/ristretto/v2"
)

// Ristretto is an in-memory L1 KV backed by github.com/dgraph-io/ristretto/v2.
//
// It implements [KV]. Cost is tracked as the byte length of each stored value,
// so the MaxCost passed to [NewRistretto] is an approximate cap on the total
// number of value bytes held in the cache (ristretto admits/evicts entries to
// stay under this budget; it is not a hard limit).
type Ristretto struct {
	c *ristretto.Cache[string, []byte]
}

// Compile-time assertion that *Ristretto satisfies KV.
var _ KV = (*Ristretto)(nil)

// NewRistretto builds an L1 cache with the given maximum cost (the approximate
// total value-byte budget; see [Ristretto]). NumCounters is sized at 1e7 per
// ristretto's guidance of roughly 10x the expected number of resident items.
func NewRistretto(maxCost int64) (*Ristretto, error) {
	c, err := ristretto.NewCache(&ristretto.Config[string, []byte]{
		NumCounters: 1e7,
		MaxCost:     maxCost,
		BufferItems: 64,
	})
	if err != nil {
		return nil, err
	}
	return &Ristretto{c: c}, nil
}

// Get returns the value stored under key. ok is false when the key is absent
// (or has been evicted/expired). It never returns an error; the ctx is accepted
// to satisfy [KV] and is otherwise unused for this in-memory store.
func (r *Ristretto) Get(ctx context.Context, key string) (val []byte, ok bool, err error) {
	_ = ctx
	v, found := r.c.Get(key)
	if !found {
		return nil, false, nil
	}
	return v, true, nil
}

// Set stores val under key with the value's byte length as its cost. When ttl
// is positive the entry is given that TTL; otherwise it is stored without
// expiry.
//
// Set calls Wait after writing so that a subsequent Get observes the value
// (ristretto buffers Sets asynchronously, so without Wait a read immediately
// after a write may miss). This makes writes read-after-write consistent at the
// cost of throughput: callers on a hot write path that do not need that
// guarantee would be better served by a buffered path. The ctx is accepted to
// satisfy [KV] and is otherwise unused.
func (r *Ristretto) Set(ctx context.Context, key string, val []byte, ttl time.Duration) error {
	_ = ctx
	cost := int64(len(val))
	if ttl > 0 {
		r.c.SetWithTTL(key, val, cost, ttl)
	} else {
		r.c.Set(key, val, cost)
	}
	r.c.Wait()
	return nil
}

// Del removes key from the cache. It is a no-op if the key is absent and never
// returns an error. The ctx is accepted to satisfy [KV] and is otherwise
// unused.
func (r *Ristretto) Del(ctx context.Context, key string) error {
	_ = ctx
	r.c.Del(key)
	return nil
}

// Close releases the resources held by the underlying cache. The Ristretto must
// not be used after Close.
func (r *Ristretto) Close() {
	r.c.Close()
}
