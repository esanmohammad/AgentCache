package store

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/redis/go-redis/v9"
)

// Redis is a byte KV backed by a Redis server (go-redis v9). It implements [KV]
// and is the shared L2 tier in distributed deployments (PLAN.md §8): every proxy
// instance points at the same Redis, so a value written by one instance is
// immediately visible to the others. The single-binary default never constructs
// one — it stays zero-dependency on bbolt.
//
// Keys are used verbatim (the cache layer already namespaces every key by tenant
// first, per PLAN.md §8), and values are stored as raw bytes. A non-positive TTL
// stores the value without expiry, matching the bbolt and ristretto tiers.
type Redis struct {
	c *redis.Client
}

// Compile-time assertion that *Redis satisfies KV.
var _ KV = (*Redis)(nil)

// NewRedis dials addr (host:port) and returns a Redis KV. It verifies
// connectivity with a PING so a misconfigured address fails fast at boot rather
// than on the first cache operation.
func NewRedis(addr string) (*Redis, error) {
	c := redis.NewClient(&redis.Options{Addr: addr})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := c.Ping(ctx).Err(); err != nil {
		_ = c.Close()
		return nil, fmt.Errorf("store: redis ping %q: %w", addr, err)
	}
	return &Redis{c: c}, nil
}

// NewRedisFromClient wraps an existing *redis.Client (used in tests with an
// in-process miniredis, and to share a client between the KV, the bus, and the
// vector replicator). It does not PING.
func NewRedisFromClient(c *redis.Client) *Redis { return &Redis{c: c} }

// Client exposes the underlying go-redis client so the bus and vector replicator
// can share one connection pool with the KV.
func (r *Redis) Client() *redis.Client { return r.c }

// Get returns the value stored under key. ok is false when the key is absent or
// has expired. redis.Nil (the "no such key" sentinel) is translated to a clean
// miss, not an error.
func (r *Redis) Get(ctx context.Context, key string) (val []byte, ok bool, err error) {
	b, err := r.c.Get(ctx, key).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, fmt.Errorf("store: redis get %q: %w", key, err)
	}
	return b, true, nil
}

// Set stores val under key. A positive ttl sets an expiry; a non-positive ttl
// stores the value without expiry (go-redis treats a zero expiration as "no
// expiry"), matching the other KV tiers.
func (r *Redis) Set(ctx context.Context, key string, val []byte, ttl time.Duration) error {
	if ttl < 0 {
		ttl = 0
	}
	if err := r.c.Set(ctx, key, val, ttl).Err(); err != nil {
		return fmt.Errorf("store: redis set %q: %w", key, err)
	}
	return nil
}

// Del removes key. Deleting a missing key is not an error.
func (r *Redis) Del(ctx context.Context, key string) error {
	if err := r.c.Del(ctx, key).Err(); err != nil {
		return fmt.Errorf("store: redis del %q: %w", key, err)
	}
	return nil
}

// Close releases the underlying client.
func (r *Redis) Close() error { return r.c.Close() }
