package shadow

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"regexp"
	"sync"
	"time"

	"agentcache/internal/store"
)

// Pattern 6 — failure caching (PLAN.md §10, §3 "Failure"). OFF by default,
// per-route opt-in.
//
// When an upstream is failing in a retryable way (rate limit, overload, 5xx),
// hammering it with the client's retries makes things worse and burns quota for
// nothing. Pattern 6 negative-caches a retryable error for a short, jittered TTL
// so a retry storm against a failing upstream collapses to a single real call:
// the first request takes the failure, every retry within the window is answered
// from the negative cache. A circuit breaker escalates: after enough consecutive
// failures on a (tenant, provider) it opens and fast-fails until a cooldown lets
// a single probe through.
//
// All three pieces are conservative by construction: only retryable errors are
// ever cached (never a success, never a client 4xx like 400/401/404), TTLs are
// 1–2s, and the breaker only ever withholds calls to an upstream that is already
// failing.

// ---- retryable classifier ----

// retryableStatuses is the anvil retryable status set (PLAN.md §10). 0 denotes a
// transport-level failure (no HTTP response). 5xx like 500/501 are intentionally
// excluded: a hard server error is not assumed transient.
var retryableStatuses = map[int]bool{
	0: true, 408: true, 425: true, 429: true, 502: true, 503: true, 504: true,
}

// retryableBodyRe matches provider error bodies that signal a transient
// condition even when the status alone is ambiguous (some providers return a
// soft error in the body). Case-insensitive.
var retryableBodyRe = regexp.MustCompile(`(?i)insufficient_quota|rate[ _-]?limit|overloaded|resource_exhausted|server_error|temporarily unavailable|please try again|service unavailable`)

// IsRetryable reports whether an upstream outcome (HTTP status + raw body) is a
// transient failure worth negative-caching and counting toward the breaker.
//
// The status set is authoritative. The soft body-pattern fallback is consulted
// ONLY for ambiguous/server-side statuses — a transport failure (0) or any 5xx
// (covers off-list codes like Anthropic's 529 "overloaded") — never for a 2xx
// and never for a deterministic 4xx client error. Without that restriction a
// validation 400 whose body merely names a field ("unknown parameter:
// rate_limit") would be misclassified as transient, then negative-cached and
// counted toward the breaker — penalising a permanent client bug as if the
// upstream were flaky. Genuinely-retryable 4xx codes (408/425/429) are already
// in the status set, so they do not need the body fallback.
func IsRetryable(status int, body []byte) bool {
	if status >= 200 && status < 300 {
		return false
	}
	if retryableStatuses[status] {
		return true
	}
	if status == 0 || status >= 500 {
		return len(body) > 0 && retryableBodyRe.Match(body)
	}
	return false
}

// ---- circuit breaker ----

type breakerState int

const (
	cbClosed breakerState = iota
	cbOpen
	cbHalfOpen
)

type cbEntry struct {
	state    breakerState
	failures int       // consecutive failures while closed
	openedAt time.Time // when the breaker last opened
	probing  bool      // a half-open trial is in flight
}

// CircuitBreaker is a per-key (typically tenant+provider) failure breaker. It is
// safe for concurrent use. Keys are independent, so one tenant's failing upstream
// never trips another tenant's breaker.
type CircuitBreaker struct {
	mu        sync.Mutex
	threshold int           // consecutive failures that open the breaker
	cooldown  time.Duration // how long to stay open before a probe is allowed
	now       func() time.Time
	m         map[string]*cbEntry
}

// NewCircuitBreaker builds a breaker that opens after threshold consecutive
// failures and, once open, fast-fails for cooldown before letting a single probe
// through. A non-positive threshold is treated as 1.
func NewCircuitBreaker(threshold int, cooldown time.Duration) *CircuitBreaker {
	if threshold <= 0 {
		threshold = 1
	}
	return &CircuitBreaker{
		threshold: threshold,
		cooldown:  cooldown,
		now:       time.Now,
		m:         make(map[string]*cbEntry),
	}
}

func (b *CircuitBreaker) entry(key string) *cbEntry {
	e := b.m[key]
	if e == nil {
		e = &cbEntry{state: cbClosed}
		b.m[key] = e
	}
	return e
}

// Allow reports whether a request to key may proceed to upstream. Closed always
// allows. Open fast-fails until the cooldown elapses, then admits exactly one
// half-open probe. Half-open admits a single probe and withholds the rest until
// that probe resolves via OnSuccess/OnFailure.
func (b *CircuitBreaker) Allow(key string) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	e := b.entry(key)
	switch e.state {
	case cbOpen:
		if b.now().Sub(e.openedAt) >= b.cooldown {
			e.state = cbHalfOpen
			e.probing = true
			return true
		}
		return false
	case cbHalfOpen:
		if e.probing {
			return false
		}
		e.probing = true
		return true
	default: // cbClosed
		return true
	}
}

// OnSuccess records a successful call: the breaker closes and its failure run
// resets.
func (b *CircuitBreaker) OnSuccess(key string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	e := b.entry(key)
	e.state = cbClosed
	e.failures = 0
	e.probing = false
}

// OnFailure records a failed call. A failure during a half-open probe re-opens
// immediately; otherwise the consecutive-failure count is advanced and the
// breaker opens once it reaches the threshold.
func (b *CircuitBreaker) OnFailure(key string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	e := b.entry(key)
	wasHalfOpen := e.state == cbHalfOpen
	e.probing = false
	e.failures++
	if wasHalfOpen || e.failures >= b.threshold {
		e.state = cbOpen
		e.openedAt = b.now()
	}
}

// ---- failure (negative) cache ----

// FailureEntry is the cached representation of a retryable upstream error,
// replayed verbatim to coalesced retries within the TTL window.
type FailureEntry struct {
	Status int    `json:"status"`
	Body   []byte `json:"body"`
	CType  string `json:"ctype"`
}

// FailureCache negative-caches retryable errors in the shared KV with a short,
// optionally-jittered TTL.
type FailureCache struct {
	kv     store.KV
	ttl    time.Duration
	jitter bool
}

// defaultFailureTTL is the fallback negative-cache TTL. It guards against a
// misconfigured non-positive TTL: the KV tiers treat ttl<=0 as "never expires",
// which would turn a TRANSIENT error into a permanently-cached one — the opposite
// of Pattern 6's intent. We clamp to a short, self-healing window instead.
const defaultFailureTTL = 2 * time.Second

// NewFailureCache builds a failure cache over kv with base TTL ttl. A
// non-positive ttl is clamped to defaultFailureTTL so a negative cache can never
// be permanent. When jitter is true each entry's TTL is spread across
// [ttl, 1.5*ttl) to avoid a thundering-herd expiry where every cached failure
// lapses at once.
func NewFailureCache(kv store.KV, ttl time.Duration, jitter bool) *FailureCache {
	if ttl <= 0 {
		ttl = defaultFailureTTL
	}
	return &FailureCache{kv: kv, ttl: ttl, jitter: jitter}
}

// FailureKey derives the negative-cache key. It is scoped by tenant so one
// tenant's rate-limit (a per-credential 429) can never fast-fail another tenant,
// by provider AND by model so a failure for one model never masks another, and
// length-prefixed so no field value can straddle a separator. The model must be
// passed explicitly because for URL-path-model providers (Gemini) it is absent
// from the body hash.
func FailureKey(tenant, provider, model, rawHash string) string {
	return fmt.Sprintf("fail:%d:%s%d:%s%d:%s%d:%s",
		len(tenant), tenant, len(provider), provider, len(model), model, len(rawHash), rawHash)
}

// Get returns the cached failure for key, if present and unexpired.
func (f *FailureCache) Get(ctx context.Context, key string) (*FailureEntry, bool, error) {
	raw, ok, err := f.kv.Get(ctx, key)
	if err != nil || !ok {
		return nil, false, err
	}
	var e FailureEntry
	if err := json.Unmarshal(raw, &e); err != nil {
		return nil, false, nil // corrupt entry: treat as a miss
	}
	return &e, true, nil
}

// Put negative-caches e under key with the configured (optionally jittered) TTL.
func (f *FailureCache) Put(ctx context.Context, key string, e *FailureEntry) error {
	b, err := json.Marshal(e)
	if err != nil {
		return err
	}
	return f.kv.Set(ctx, key, b, f.entryTTL())
}

func (f *FailureCache) entryTTL() time.Duration {
	if !f.jitter || f.ttl <= 0 {
		return f.ttl
	}
	return f.ttl + time.Duration(rand.Int64N(int64(f.ttl)/2+1))
}
