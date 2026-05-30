package store

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"
)

var (
	_ Scanner     = (*Redis)(nil)
	_ VersionedKV = (*Redis)(nil)
)

// setIfNewerScript atomically writes ARGV[2] under KEYS[1] IFF the incoming version
// header ARGV[1] sorts strictly after the header of the value already stored (the
// bytes up to the first '\n'), or nothing is stored / the stored value is
// header-less (old/foreign format — overwrite to self-heal). It is the cluster-wide
// CAS that makes the control plane's per-route mode state convergent (M24): two
// instances racing to write one route cannot leave the LOWER version durable.
// cjson-free (header is a sortable byte-string) so it runs under miniredis too.
const setIfNewerScript = `
local cur = redis.call('GET', KEYS[1])
if cur then
  local nl = string.find(cur, '\n', 1, true)
  if nl ~= nil and string.sub(cur, 1, nl - 1) >= ARGV[1] then
    return 0
  end
end
redis.call('SET', KEYS[1], ARGV[2])
local ttl = tonumber(ARGV[3])
if ttl ~= nil and ttl > 0 then
  redis.call('PEXPIRE', KEYS[1], ttl)
end
return 1`

// SetIfNewer implements [VersionedKV] over a single atomic EVAL. ttl<=0 stores
// without expiry (matching Set). Returns whether the value was written.
func (r *Redis) SetIfNewer(ctx context.Context, key, header string, val []byte, ttl time.Duration) (bool, error) {
	ms := ttl.Milliseconds()
	if ttl <= 0 {
		ms = 0
	}
	n, err := r.c.Eval(ctx, setIfNewerScript, []string{key}, header, val, ms).Int64()
	if err != nil {
		return false, fmt.Errorf("store: redis setifnewer %q: %w", key, err)
	}
	return n == 1, nil
}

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

// NewRedisWithOptions dials addr with optional AUTH (password), a logical DB
// index, and TLS (M18). A nil tlsCfg uses a plaintext connection (the prior
// behavior). It PINGs to fail fast, exactly like NewRedis. The password is never
// logged.
func NewRedisWithOptions(addr, password string, db int, tlsCfg *tls.Config) (*Redis, error) {
	c := redis.NewClient(&redis.Options{
		Addr:      addr,
		Password:  password,
		DB:        db,
		TLSConfig: tlsCfg,
	})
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

// Scan calls fn for every key with the given prefix, using a non-blocking
// cursor-based SCAN+MATCH (never KEYS, which blocks the server). Glob
// metacharacters in the prefix are escaped so a tenant id containing one cannot
// widen or narrow the match. fn is invoked as keys arrive; a non-nil fn error
// stops the scan.
func (r *Redis) Scan(ctx context.Context, prefix string, fn func(key string) error) error {
	match := globEscape(prefix) + "*"
	var cursor uint64
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		keys, next, err := r.c.Scan(ctx, cursor, match, 256).Result()
		if err != nil {
			return fmt.Errorf("store: redis scan %q: %w", prefix, err)
		}
		for _, k := range keys {
			if err := fn(k); err != nil {
				return err
			}
		}
		cursor = next
		if cursor == 0 {
			return nil
		}
	}
}

// globEscape backslash-escapes the Redis glob metacharacters so a key prefix is
// matched literally (a tenant id is not trusted to be glob-free).
func globEscape(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `*`, `\*`, `?`, `\?`, `[`, `\[`, `]`, `\]`, `^`, `\^`)
	return r.Replace(s)
}

// Close releases the underlying client.
func (r *Redis) Close() error { return r.c.Close() }
