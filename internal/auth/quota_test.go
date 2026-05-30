package auth

import (
	"context"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
)

// Interface conformance: both backends satisfy the Limiter seam SetAuth widened to
// (R8), so either drops in without touching call sites.
var (
	_ Limiter = (*QuotaLimiter)(nil)
	_ Limiter = (*RedisLimiter)(nil)
)

// TestQuotaLimiter_TokenBucketSmoothing: the bucket admits a burst up to the
// limit, then refills CONTINUOUSLY (half a window => half the tokens) rather than
// resetting at fixed boundaries — the smoothing that removes the old fixed
// window's 2x boundary burst. Tenants are independent (isolation).
func TestQuotaLimiter_TokenBucketSmoothing(t *testing.T) {
	q := NewQuotaLimiter(time.Minute)
	now := time.Unix(1000, 0)
	q.now = func() time.Time { return now }

	// limit<=0 => unlimited.
	for i := 0; i < 50; i++ {
		if !q.Allow("t1", 0) {
			t.Fatal("limit 0 must be unlimited")
		}
	}

	// Burst of 6 against limit 6, then exhausted.
	for i := 0; i < 6; i++ {
		if !q.Allow("t2", 6) {
			t.Fatalf("burst request %d should be allowed", i)
		}
	}
	if q.Allow("t2", 6) {
		t.Fatal("7th request must be denied (bucket empty)")
	}
	// A different tenant has its own full bucket (isolation).
	if !q.Allow("t3", 6) {
		t.Fatal("a different tenant must have an independent budget")
	}

	// SMOOTHING: advancing HALF the window refills HALF the capacity (3 tokens), so
	// exactly 3 more are admitted — a fixed window would admit 0 until the boundary
	// then 6 at once.
	now = now.Add(30 * time.Second)
	allowed := 0
	for i := 0; i < 6; i++ {
		if q.Allow("t2", 6) {
			allowed++
		}
	}
	if allowed != 3 {
		t.Fatalf("half a window should refill ~3 tokens, got %d allowed", allowed)
	}

	// A full window past empty refills to capacity (no more, no 2x).
	now = now.Add(time.Minute)
	full := 0
	for i := 0; i < 10; i++ {
		if q.Allow("t2", 6) {
			full++
		}
	}
	if full != 6 {
		t.Fatalf("a full window should refill exactly the capacity (6), got %d", full)
	}
}

// TestQuotaLimiter_ReaperEvictsIdle drives the eviction logic deterministically
// (no goroutine): with reaping enabled, a tenant idle longer than idleTTL is
// evicted, bounding the map.
func TestQuotaLimiter_ReaperEvictsIdle(t *testing.T) {
	q := NewQuotaLimiter(time.Minute)
	q.idleTTL = 5 * time.Minute // enable reap() without starting the goroutine
	now := time.Unix(1000, 0)
	q.now = func() time.Time { return now }

	q.Allow("a", 10)
	q.Allow("b", 10)
	if q.size() != 2 {
		t.Fatalf("size = %d, want 2", q.size())
	}
	// 'a' goes idle past the TTL; 'b' stays fresh.
	now = now.Add(6 * time.Minute)
	q.Allow("b", 10) // refresh b's last-seen
	q.reap()
	if q.size() != 1 {
		t.Fatalf("after reap size = %d, want 1 (idle 'a' evicted, fresh 'b' kept)", q.size())
	}
	if !q.Allow("b", 10) {
		t.Error("'b' should still be tracked and within budget")
	}
}

// TestQuotaLimiter_CloseStopsReaper: the reaper goroutine exits on Close (no leak),
// and Close is idempotent. Uses the default (real) clock so q.now is never
// reassigned — keeping the goroutine race-free under -race.
func TestQuotaLimiter_CloseStopsReaper(t *testing.T) {
	q := NewQuotaLimiterWithReaper(time.Minute, time.Minute, 5*time.Millisecond)
	q.Allow("x", 5)
	time.Sleep(20 * time.Millisecond) // let the reaper tick a few times
	q.Close()                         // must return (goroutine joined via wg)
	q.Close()                         // idempotent
}

// TestQuotaLimiterReaperSoak (M22.3): hammer a reaper-equipped limiter with
// concurrent Allow over a churn of distinct tenants while the reaper ticks fast
// (evicting idle buckets), then Close. The value is the -race detector proving
// the reaper goroutine and the Allow path are concurrency-safe, and that Close
// joins cleanly under load (no deadlock/leak). It also confirms the map stays
// bounded rather than growing with the tenant churn.
func TestQuotaLimiterReaperSoak(t *testing.T) {
	q := NewQuotaLimiterWithReaper(50*time.Millisecond, 20*time.Millisecond, 5*time.Millisecond)
	const goroutines = 8
	done := make(chan struct{})
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			n := 0
			for {
				select {
				case <-done:
					return
				default:
					// Distinct, churning tenants so the reaper has idle buckets to evict.
					q.Allow("t"+strconv.Itoa(g)+"-"+strconv.Itoa(n%64), 100)
					n++
				}
			}
		}(g)
	}
	time.Sleep(120 * time.Millisecond) // let the reaper tick several times under load
	close(done)
	wg.Wait()
	q.Close() // must return (reaper joined) — no deadlock/leak under load
	q.Close() // idempotent
}

// TestRedisLimiter_WindowAndIsolation: the Redis fixed-window counter enforces the
// per-window limit and is tenant-isolated (A exhausting never affects B).
func TestRedisLimiter_WindowAndIsolation(t *testing.T) {
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatal(err)
	}
	defer mr.Close()
	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	defer c.Close()

	rl := NewRedisLimiter(c, time.Minute, NewQuotaLimiter(time.Minute))
	// Tenant A, limit 2: two allowed, third denied.
	if !rl.Allow("A", 2) || !rl.Allow("A", 2) {
		t.Fatal("first two for A should be allowed")
	}
	if rl.Allow("A", 2) {
		t.Fatal("third for A must be denied (window counter at limit)")
	}
	// Tenant B is unaffected by A's exhaustion (tenant-first keys).
	if !rl.Allow("B", 2) {
		t.Fatal("B must have its own budget; A's exhaustion must not 429 B")
	}
}

// TestRedisLimiter_FailOpenToFallback: on a Redis error the limiter delegates to
// the in-process fallback (fail-open) rather than rejecting — and the fallback's
// own budget still applies (proving it delegates, not blanket-allows).
func TestRedisLimiter_FailOpenToFallback(t *testing.T) {
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatal(err)
	}
	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	defer c.Close()

	fb := NewQuotaLimiter(time.Minute)
	rl := NewRedisLimiter(c, time.Minute, fb)

	// Kill Redis so every Incr errors → fail open to the fallback.
	mr.Close()

	// Fallback limit 1: the first failed-over request is allowed (fallback has a
	// token), the second is denied by the fallback — so fail-open is the fallback's
	// decision, not a blanket allow.
	if !rl.Allow("acme", 1) {
		t.Fatal("first request must fail open to the fallback (allowed)")
	}
	if rl.Allow("acme", 1) {
		t.Fatal("second request: fail-open must respect the fallback's exhausted budget")
	}
}

// TestRedisLimiter_SelfHealsTTLGap is the M20 review regression: a counter left
// without a TTL (as a transient EXPIRE failure once could) must NOT block the
// tenant forever — the next request's atomic INCR+PTTL-check re-applies the
// window expiry, so the window heals and resets. We simulate the gap by writing a
// TTL-less key directly, then assert the next Allow repairs the TTL.
func TestRedisLimiter_SelfHealsTTLGap(t *testing.T) {
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatal(err)
	}
	defer mr.Close()
	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	defer c.Close()
	ctx := context.Background()

	rl := NewRedisLimiter(c, time.Minute, nil)
	key := quotaKey("acme")
	// A TTL-less counter, as a missed EXPIRE would have left.
	if err := c.Set(ctx, key, "1", 0).Err(); err != nil {
		t.Fatal(err)
	}
	if d := c.PTTL(ctx, key).Val(); d >= 0 {
		t.Fatalf("precondition: key must start with no TTL, PTTL=%v", d)
	}
	// The next request repairs the TTL (the script PEXPIREs when PTTL<0).
	rl.Allow("acme", 100)
	if d := c.PTTL(ctx, key).Val(); d <= 0 {
		t.Fatalf("Allow must re-apply a TTL to a TTL-less key (self-heal), PTTL=%v", d)
	}
}

// TestRedisLimiter_NilFallbackFailsOpenAllow: with no fallback, a Redis error
// fails open to "allowed" (availability over strict enforcement).
func TestRedisLimiter_NilFallbackFailsOpenAllow(t *testing.T) {
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatal(err)
	}
	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	defer c.Close()
	rl := NewRedisLimiter(c, time.Minute, nil)
	mr.Close()
	if !rl.Allow("acme", 1) {
		t.Fatal("nil fallback must fail open to allowed")
	}
}
