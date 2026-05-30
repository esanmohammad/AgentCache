package auth

import (
	"strconv"
	"sync"
	"time"
)

// Limiter is the per-tenant request-budget seam (M20). The proxy calls Allow per
// request; an implementation must be safe for concurrent use. Both the in-process
// QuotaLimiter and the Redis-backed RedisLimiter satisfy it, so the handler's
// SetAuth takes a Limiter (R8 — the one sanctioned signature widening) and either
// backend drops in without touching call sites.
type Limiter interface {
	// Allow reports whether a request for tenant is within its budget and, when it
	// is, counts the request. A non-positive limit means unlimited.
	Allow(tenant string, limit int) bool
}

// Compile-time assertion that the in-process limiter satisfies the seam.
var _ Limiter = (*QuotaLimiter)(nil)

// QuotaLimiter enforces a per-tenant request budget with a TOKEN BUCKET (M20,
// replacing the earlier fixed window). A token bucket smooths the rate — the old
// fixed window admitted up to 2× the limit across a window boundary; a bucket of
// capacity=limit refilling at limit/window tokens never exceeds the configured
// rate over any window.
//
// The per-tenant bucket map is bounded by an optional background reaper that
// evicts tenants idle longer than idleTTL, so a churn of distinct tenants cannot
// grow it without limit. NewQuotaLimiter has no reaper (no goroutine);
// NewQuotaLimiterWithReaper starts one and is stopped by Close.
//
// QuotaLimiter is safe for concurrent use.
type QuotaLimiter struct {
	mu      sync.Mutex
	window  time.Duration
	now     func() time.Time // injectable for tests
	buckets map[string]*bucket

	idleTTL  time.Duration // 0 = no reaping
	stop     chan struct{}
	stopOnce sync.Once
	wg       sync.WaitGroup
}

// bucket is one tenant's token state. tokens is the current allowance (in [0,
// limit]); last is when it was last refilled. The capacity and refill rate are
// derived from the per-call limit, so a tenant whose limit changes is handled
// without rebuilding the bucket.
type bucket struct {
	tokens float64
	last   time.Time
}

// NewQuotaLimiter builds a token-bucket limiter with the given window (e.g. one
// minute). A non-positive window defaults to one minute. No reaper goroutine is
// started; Close is still safe (a no-op).
func NewQuotaLimiter(window time.Duration) *QuotaLimiter {
	if window <= 0 {
		window = time.Minute
	}
	return &QuotaLimiter{
		window:  window,
		now:     time.Now,
		buckets: make(map[string]*bucket),
		stop:    make(chan struct{}),
	}
}

// NewQuotaLimiterWithReaper builds a token-bucket limiter that periodically evicts
// tenant buckets idle longer than idleTTL, bounding the map. reapEvery is how
// often the reaper runs (defaulted to idleTTL when non-positive). Call Close to
// stop the reaper goroutine. A non-positive idleTTL disables reaping (equivalent
// to NewQuotaLimiter).
func NewQuotaLimiterWithReaper(window, idleTTL, reapEvery time.Duration) *QuotaLimiter {
	q := NewQuotaLimiter(window)
	if idleTTL <= 0 {
		return q
	}
	q.idleTTL = idleTTL
	if reapEvery <= 0 {
		reapEvery = idleTTL
	}
	q.wg.Add(1)
	go q.reapLoop(reapEvery)
	return q
}

// Allow reports whether a request for tenant is within its per-window budget and,
// when it is, consumes a token. A non-positive limit means unlimited (always
// allowed, not counted). The bucket starts full so a tenant's first request is
// always admitted.
func (q *QuotaLimiter) Allow(tenant string, limit int) bool {
	if limit <= 0 {
		return true
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	now := q.now()
	b := q.buckets[tenant]
	if b == nil {
		// New tenant: a full bucket, minus the token this request consumes.
		q.buckets[tenant] = &bucket{tokens: float64(limit) - 1, last: now}
		return true
	}
	// Refill by elapsed time at limit/window tokens per unit time, capped at limit.
	rate := float64(limit) / q.window.Seconds()
	b.tokens += now.Sub(b.last).Seconds() * rate
	if b.tokens > float64(limit) {
		b.tokens = float64(limit)
	}
	b.last = now
	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}

// Close stops the reaper goroutine (if any) and blocks until it exits. It is
// idempotent and safe to call on a limiter built without a reaper.
func (q *QuotaLimiter) Close() {
	q.stopOnce.Do(func() { close(q.stop) })
	q.wg.Wait()
}

// reapLoop evicts idle tenant buckets until Close. It uses q.now() for the
// idleness comparison so an injected clock controls eviction in tests.
func (q *QuotaLimiter) reapLoop(every time.Duration) {
	defer q.wg.Done()
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-q.stop:
			return
		case <-t.C:
			q.reap()
		}
	}
}

// reap deletes every bucket idle longer than idleTTL. Exposed (unexported) for a
// deterministic test that advances the injected clock and calls it directly.
func (q *QuotaLimiter) reap() {
	if q.idleTTL <= 0 {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	now := q.now()
	for tenant, b := range q.buckets {
		if now.Sub(b.last) > q.idleTTL {
			delete(q.buckets, tenant)
		}
	}
}

// size returns the current bucket count (test helper).
func (q *QuotaLimiter) size() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.buckets)
}

// quotaKey is the tenant-first, length-prefixed key a distributed limiter uses so
// one tenant's counter can never collide with or be incremented by another's —
// preserving tenant isolation at the quota layer. The length prefix keeps it
// injective regardless of which bytes a tenant id contains.
func quotaKey(tenant string) string {
	return "q:" + strconv.Itoa(len(tenant)) + ":" + tenant
}
