// Package gemcache manages Gemini EXPLICIT cachedContents resources off the hot
// path (M23). Gemini's explicit cache requires creating a remote resource
// (POST /v1beta/cachedContents) before a request can reference it — a synchronous
// remote-resource lifecycle on the serving path would be unsafe (it adds an
// upstream round-trip, a failure mode, and latency to every request), which is why
// it was deferred. This Manager makes it safe by doing the lifecycle ASYNCHRONOUSLY
// and FAIL-OPEN:
//
//   - Reference is non-blocking: it returns a ready resource name if one exists, or
//     "" while scheduling a background create. The request proceeds normally (no
//     injection) until a resource is ready — a created resource only ever SPEEDS UP
//     and CHEAPENS later requests; a missing one is a no-op, never an error.
//   - Creation runs in a goroutine bounded by a per-call timeout (and a parent ctx
//     cancelled on shutdown). Any failure is logged WITHOUT the credential or the
//     response body and simply leaves the resource absent (retried on a later
//     Reference) — it never affects serving.
//
// Tenant isolation: the Manager treats its key as opaque; the CALLER builds it
// tenant-first (length-prefixed), and the create call authenticates with THAT
// tenant's own upstream credential, so a resource is created in — and only ever
// referenced for — the tenant that owns it. The credential is held only for the
// duration of one create call and is NEVER logged.
package gemcache

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

// entry is a created, not-yet-expired cachedContents resource.
type entry struct {
	name   string
	expiry time.Time // local expiry (server ttl minus a refresh margin)
}

// Manager tracks ready cachedContents resources and creates missing ones off the
// hot path. The zero value is not usable; construct with New.
type Manager struct {
	ctx           context.Context // parent; cancellation aborts in-flight creates on shutdown
	client        *http.Client
	ttl           time.Duration // requested resource ttl
	refreshMargin time.Duration // recreate this long before the local expiry
	fallbackTTL   time.Duration // short window used when the server returns no usable expireTime
	timeout       time.Duration // per-create upstream timeout
	max           int           // bound on tracked entries (LRU-by-expiry eviction)
	now           func() time.Time
	log           *slog.Logger

	mu       sync.Mutex
	entries  map[string]entry
	inflight map[string]struct{}

	created     atomic.Int64
	failed      atomic.Int64
	references  atomic.Int64 // ready-resource hits returned to the hot path
	invalidated atomic.Int64 // entries dropped after an upstream rejection (reference-side fail-open)
}

// New builds a Manager. ttl<=0 defaults to 1h; max<=0 defaults to 4096. The http
// client gets a sane default if nil. ctx cancels in-flight creates on shutdown.
func New(ctx context.Context, ttl time.Duration, max int, log *slog.Logger) *Manager {
	if ttl <= 0 {
		ttl = time.Hour
	}
	if max <= 0 {
		max = 4096
	}
	margin := ttl / 10
	if margin > 5*time.Minute {
		margin = 5 * time.Minute
	}
	return &Manager{
		ctx:           ctx,
		client:        &http.Client{Timeout: 10 * time.Second},
		ttl:           ttl,
		refreshMargin: margin,
		fallbackTTL:   time.Minute,
		timeout:       10 * time.Second,
		max:           max,
		now:           time.Now,
		log:           log,
		entries:       make(map[string]entry),
		inflight:      make(map[string]struct{}),
	}
}

// TTLString renders the configured ttl as the seconds-with-suffix form the Gemini
// cachedContents API expects (e.g. "3600s").
func (m *Manager) TTLString() string {
	return fmt.Sprintf("%ds", int64(m.ttl.Seconds()))
}

// Reference returns a ready cachedContents resource name for key, or "" if none is
// ready yet (in which case it schedules a background create from createURL +
// createBody, authenticated with cred). It NEVER blocks on the network and NEVER
// logs cred. A "" return means "proceed without explicit caching this time".
func (m *Manager) Reference(createURL, key string, createBody []byte, cred string) string {
	now := m.now()
	m.mu.Lock()
	if e, ok := m.entries[key]; ok && now.Before(e.expiry) {
		m.mu.Unlock()
		m.references.Add(1)
		return e.name
	}
	if _, busy := m.inflight[key]; busy {
		m.mu.Unlock()
		return "" // a create is already in flight for this key; don't pile on
	}
	if cred == "" || createURL == "" || len(createBody) == 0 {
		m.mu.Unlock()
		return "" // nothing to create with
	}
	m.inflight[key] = struct{}{}
	m.mu.Unlock()

	// Copy the credential into the goroutine's own string (no aliasing of caller
	// buffers) and create asynchronously.
	go m.create(createURL, key, createBody, cred)
	return ""
}

// Invalidate drops the tracked resource for key so the NEXT Reference recreates it.
// The handler calls this when an upstream request that referenced an injected
// resource is rejected — converting a server-side resource drop (eviction before
// expireTime, manual delete, quota) from a persistent failure (every matching miss
// fails until local expiry) into a single failure plus an automatic recreate. It is
// the REFERENCE-side fail-open complement to the create-side one. No-op if absent.
func (m *Manager) Invalidate(key string) {
	m.mu.Lock()
	delete(m.entries, key)
	m.mu.Unlock()
	m.invalidated.Add(1)
}

// createResponse is the subset of the cachedContents create reply we need. The
// server returns the authoritative expireTime; we never let the local expiry exceed
// it, so we cannot reference a resource the server has already dropped.
type createResponse struct {
	Name       string `json:"name"`
	ExpireTime string `json:"expireTime"` // RFC3339; the server's authoritative expiry
}

func (m *Manager) create(createURL, key string, createBody []byte, cred string) {
	defer func() {
		m.mu.Lock()
		delete(m.inflight, key)
		m.mu.Unlock()
	}()

	ctx, cancel := context.WithTimeout(m.ctx, m.timeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, createURL, bytes.NewReader(createBody))
	if err != nil {
		m.failed.Add(1)
		m.log.Warn("gemcache: build create request failed", "err", err) // no cred, no body
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", cred) // tenant's own key; NEVER logged

	resp, err := m.client.Do(req)
	if err != nil {
		m.failed.Add(1)
		m.log.Warn("gemcache: create call failed", "err", err) // fail-open; resource stays absent
		return
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		m.failed.Add(1)
		// Log the status only — NOT the body (a provider error body could echo back
		// request material). The credential is never in scope here.
		m.log.Warn("gemcache: create rejected", "status", resp.StatusCode)
		return
	}
	var cr createResponse
	if err := json.NewDecoder(resp.Body).Decode(&cr); err != nil || cr.Name == "" {
		m.failed.Add(1)
		m.log.Warn("gemcache: create response unusable", "err", err)
		return
	}

	// Local expiry = our requested ttl, capped to the server's authoritative
	// expireTime (it may cap the ttl), minus a refresh margin so a resource is
	// recreated before it lapses — so we never reference a resource the server has
	// already expired NATURALLY. If the server returns no usable expireTime
	// (missing/unparseable), we do NOT assume it honored the full ttl: we store with
	// a short conservative window so we neither over-reference a possibly-capped
	// resource nor recreate on every single request (a billable storm).
	var expiry time.Time
	if t, perr := time.Parse(time.RFC3339, cr.ExpireTime); cr.ExpireTime != "" && perr == nil {
		expiry = m.now().Add(m.ttl)
		if t.Before(expiry) {
			expiry = t
		}
		expiry = expiry.Add(-m.refreshMargin)
	} else {
		m.log.Warn("gemcache: create response missing/unparseable expireTime; using a short conservative expiry")
		expiry = m.now().Add(m.fallbackTTL)
	}

	m.mu.Lock()
	m.evictIfFullLocked()
	m.entries[key] = entry{name: cr.Name, expiry: expiry}
	m.mu.Unlock()
	m.created.Add(1)
}

// evictIfFullLocked drops the soonest-to-expire entry when the map is at capacity,
// so a real embedder's resource churn cannot grow the map without bound. Caller
// holds m.mu.
func (m *Manager) evictIfFullLocked() {
	if len(m.entries) < m.max {
		return
	}
	var oldestKey string
	var oldest time.Time
	first := true
	for k, e := range m.entries {
		if first || e.expiry.Before(oldest) {
			oldestKey, oldest, first = k, e.expiry, false
		}
	}
	if oldestKey != "" {
		delete(m.entries, oldestKey)
	}
}

// Stats reports lifetime counters for observability (no per-tenant detail, no
// resource names — safe to log/expose).
func (m *Manager) Stats() (created, failed, references, invalidated int64) {
	return m.created.Load(), m.failed.Load(), m.references.Load(), m.invalidated.Load()
}
