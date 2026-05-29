package store

import (
	"context"
	"time"
)

// Tiered is a two-level KV: reads check L1 then L2; writes populate both with
// the same TTL. There is no read-backfill into L1 (avoids serving entries past
// their L2 expiry); L1 is repopulated on the next Set. See PLAN.md §8.
type Tiered struct {
	l1 KV
	l2 KV
}

// NewTiered composes an L1 (fast, bounded) over an L2 (durable) store.
func NewTiered(l1, l2 KV) *Tiered {
	return &Tiered{l1: l1, l2: l2}
}

// Get returns the value from L1 if present, otherwise from L2.
func (t *Tiered) Get(ctx context.Context, key string) ([]byte, bool, error) {
	if v, ok, err := t.l1.Get(ctx, key); err == nil && ok {
		return v, true, nil
	}
	return t.l2.Get(ctx, key)
}

// Set writes to both tiers.
func (t *Tiered) Set(ctx context.Context, key string, val []byte, ttl time.Duration) error {
	if err := t.l2.Set(ctx, key, val, ttl); err != nil {
		return err
	}
	return t.l1.Set(ctx, key, val, ttl)
}

// Del removes from both tiers.
func (t *Tiered) Del(ctx context.Context, key string) error {
	_ = t.l1.Del(ctx, key)
	return t.l2.Del(ctx, key)
}

var _ KV = (*Tiered)(nil)
