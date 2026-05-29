package auth

import (
	"sync"
	"time"
)

// QuotaLimiter enforces a per-tenant request budget using a fixed time window
// (PLAN.md §12). It is in-process: in a distributed deployment each instance
// enforces its own window, which is adequate for coarse abuse protection. A
// Redis INCR/EXPIRE backend behind the same Allow signature would give global
// enforcement and is a clean future drop-in.
//
// QuotaLimiter is safe for concurrent use.
type QuotaLimiter struct {
	mu     sync.Mutex
	window time.Duration
	now    func() time.Time // injectable for tests
	counts map[string]*windowCount
}

type windowCount struct {
	start time.Time
	n     int
}

// NewQuotaLimiter builds a limiter with the given fixed window (e.g. one
// minute). A non-positive window defaults to one minute.
func NewQuotaLimiter(window time.Duration) *QuotaLimiter {
	if window <= 0 {
		window = time.Minute
	}
	return &QuotaLimiter{
		window: window,
		now:    time.Now,
		counts: make(map[string]*windowCount),
	}
}

// Allow reports whether a request for tenant is within its limit (requests per
// window) and, when it is, counts the request. A non-positive limit means
// unlimited (always allowed, not counted). The window resets lazily: the first
// request seen at or after a window's end starts a fresh window.
func (q *QuotaLimiter) Allow(tenant string, limit int) bool {
	if limit <= 0 {
		return true
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	now := q.now()
	wc := q.counts[tenant]
	if wc == nil || now.Sub(wc.start) >= q.window {
		wc = &windowCount{start: now}
		q.counts[tenant] = wc
	}
	if wc.n >= limit {
		return false
	}
	wc.n++
	return true
}
