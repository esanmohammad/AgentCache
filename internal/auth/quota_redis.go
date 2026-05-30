package auth

import (
	"context"
	"time"

	"github.com/redis/go-redis/v9"
)

// RedisLimiter is a cluster-global per-tenant request limiter (M20): a Redis
// fixed-window counter (INCR + EXPIRE on the first hit of a window) keyed by the
// tenant-first quotaKey, so every instance enforces one shared budget per tenant.
//
// It FAILS OPEN: any Redis error (timeout, unreachable) delegates to an
// in-process fallback Limiter rather than rejecting the request — availability is
// preferred over strict global enforcement for a coarse abuse guard, and a Redis
// outage must never 503 the whole fleet's quota'd traffic. Each call is bounded
// by a short context so a slow Redis cannot stall the request path.
//
// Tenant isolation: the key is quotaKey(tenant) (tenant-first, length-prefixed),
// so tenant A's INCR can never touch tenant B's counter.
type RedisLimiter struct {
	c        redis.Cmdable
	window   time.Duration
	fallback Limiter
	timeout  time.Duration
}

var _ Limiter = (*RedisLimiter)(nil)

// incrWindowScript atomically increments the tenant's window counter and, IF the
// key has no TTL (PTTL < 0: -1 = no expiry, -2 = absent — impossible right after
// INCR), (re-)applies the window expiry in milliseconds. Doing both in one EVAL is
// what makes the window SELF-HEALING: a counter can never be left without a TTL
// (which would block the tenant forever and never reset), because any request that
// finds a TTL-less key repairs it. Re-applying only when PTTL<0 keeps true
// fixed-window semantics — the TTL set on the first hit governs the window and is
// not extended by later hits within it.
const incrWindowScript = `
local n = redis.call('INCR', KEYS[1])
if redis.call('PTTL', KEYS[1]) < 0 then
  redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return n`

// NewRedisLimiter builds a Redis-backed limiter over c with the given window. The
// fallback (an in-process QuotaLimiter) is consulted on any Redis error; a nil
// fallback fails open to "allowed". window<=0 defaults to one minute.
func NewRedisLimiter(c redis.Cmdable, window time.Duration, fallback Limiter) *RedisLimiter {
	if window <= 0 {
		window = time.Minute
	}
	return &RedisLimiter{c: c, window: window, fallback: fallback, timeout: 250 * time.Millisecond}
}

// Allow increments the tenant's window counter and reports whether it is within
// limit. A non-positive limit is unlimited. The INCR + TTL-repair runs as one
// atomic EVAL so a counter is never left without an expiry (no permanent block).
// On any Redis error it fails open to the in-process fallback.
func (r *RedisLimiter) Allow(tenant string, limit int) bool {
	if limit <= 0 {
		return true
	}
	ctx, cancel := context.WithTimeout(context.Background(), r.timeout)
	defer cancel()

	key := quotaKey(tenant)
	n, err := r.c.Eval(ctx, incrWindowScript, []string{key}, r.window.Milliseconds()).Int64()
	if err != nil {
		return r.failOpen(tenant, limit)
	}
	return n <= int64(limit)
}

// failOpen delegates to the in-process fallback (or allows when none is set).
func (r *RedisLimiter) failOpen(tenant string, limit int) bool {
	if r.fallback != nil {
		return r.fallback.Allow(tenant, limit)
	}
	return true
}
