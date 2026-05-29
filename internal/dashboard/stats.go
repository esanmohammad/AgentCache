// Package dashboard is the embedded control plane (PLAN.md §13): a small static
// SPA plus a JSON API that reports cache effectiveness (hit-rate, $/tokens saved,
// recent activity) and lets an operator flip per-route modes (off|shadow|live)
// live through the runtime mode registry. It is auth-gated and optional.
package dashboard

import (
	"sync"
	"time"
)

// Event is one request outcome reported by the proxy. Decision mirrors the
// proxy's decision label (hit, miss, passthrough, failure_cache, circuit_open,
// ...). TokensSaved/USDSaved are non-zero only for cache hits.
type Event struct {
	Path        string
	Provider    string
	Tenant      string
	Decision    string
	TokensSaved int
	USDSaved    float64
	UnixNano    int64 // set by the caller (no time source inside Record)
}

type routeKey struct{ path, provider, tenant string }

// routeCounts accumulates per-route outcomes.
type routeCounts struct {
	Hits   int64
	Misses int64
	Other  int64
}

// recentEvent is a trimmed Event kept in the recent-activity ring.
type recentEvent struct {
	Path     string  `json:"path"`
	Provider string  `json:"provider"`
	Tenant   string  `json:"tenant"`
	Decision string  `json:"decision"`
	USDSaved float64 `json:"usd_saved,omitempty"`
	UnixMS   int64   `json:"unix_ms"`
}

// Stats is a thread-safe in-memory aggregator of request outcomes for the
// dashboard. It holds only counters and a bounded recent-activity ring — no
// request payloads — so it retains nothing beyond what the dashboard renders.
type Stats struct {
	mu     sync.Mutex
	routes map[routeKey]*routeCounts

	totalHits   int64
	totalMisses int64
	totalOther  int64
	tokensSaved int64
	usdSaved    float64

	recent    []recentEvent // ring buffer
	recentCap int
	next      int
	filled    bool
}

// maxRoutes bounds the per-route counter map. The route key includes the tenant,
// which in passthrough mode is derived from the client's own credential, so an
// abusive or simply high-cardinality caller could otherwise grow the map without
// bound. Beyond this many distinct routes, totals and the recent ring keep
// updating but no new per-route bucket is created, so memory and per-snapshot
// cost stay bounded.
const maxRoutes = 4096

// NewStats builds a collector retaining the last recentCap events (default 100
// when non-positive).
func NewStats(recentCap int) *Stats {
	if recentCap <= 0 {
		recentCap = 100
	}
	return &Stats{
		routes:    make(map[routeKey]*routeCounts),
		recent:    make([]recentEvent, recentCap),
		recentCap: recentCap,
	}
}

// Record folds one outcome into the aggregate. Safe for concurrent use.
func (s *Stats) Record(ev Event) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	k := routeKey{ev.Path, ev.Provider, ev.Tenant}
	rc := s.routes[k]
	if rc == nil {
		if len(s.routes) >= maxRoutes {
			// Cardinality cap reached: still fold into the totals and recent ring
			// below, but do not allocate a new permanent per-route bucket.
			rc = &routeCounts{}
		} else {
			rc = &routeCounts{}
			s.routes[k] = rc
		}
	}
	switch ev.Decision {
	case "hit":
		rc.Hits++
		s.totalHits++
		s.tokensSaved += int64(ev.TokensSaved)
		s.usdSaved += ev.USDSaved
	case "miss":
		rc.Misses++
		s.totalMisses++
	default:
		rc.Other++
		s.totalOther++
	}

	s.recent[s.next] = recentEvent{
		Path: ev.Path, Provider: ev.Provider, Tenant: ev.Tenant,
		Decision: ev.Decision, USDSaved: ev.USDSaved, UnixMS: ev.UnixNano / int64(time.Millisecond),
	}
	s.next = (s.next + 1) % s.recentCap
	if s.next == 0 {
		s.filled = true
	}
}

// ---- snapshot (JSON) ----

// RouteStat is one route's counters in a Snapshot.
type RouteStat struct {
	Path     string  `json:"path"`
	Provider string  `json:"provider"`
	Tenant   string  `json:"tenant"`
	Hits     int64   `json:"hits"`
	Misses   int64   `json:"misses"`
	Other    int64   `json:"other"`
	HitRate  float64 `json:"hit_rate"`
}

// Snapshot is the JSON-serialized dashboard view.
type Snapshot struct {
	TotalHits   int64         `json:"total_hits"`
	TotalMisses int64         `json:"total_misses"`
	TotalOther  int64         `json:"total_other"`
	HitRate     float64       `json:"hit_rate"`
	TokensSaved int64         `json:"tokens_saved"`
	USDSaved    float64       `json:"usd_saved"`
	Routes      []RouteStat   `json:"routes"`
	Recent      []recentEvent `json:"recent"`
}

// Snapshot returns a point-in-time copy of the aggregate.
func (s *Stats) Snapshot() Snapshot {
	s.mu.Lock()
	defer s.mu.Unlock()

	out := Snapshot{
		TotalHits: s.totalHits, TotalMisses: s.totalMisses, TotalOther: s.totalOther,
		TokensSaved: s.tokensSaved, USDSaved: s.usdSaved,
		HitRate: hitRate(s.totalHits, s.totalMisses),
		Routes:  make([]RouteStat, 0, len(s.routes)),
	}
	for k, rc := range s.routes {
		out.Routes = append(out.Routes, RouteStat{
			Path: k.path, Provider: k.provider, Tenant: k.tenant,
			Hits: rc.Hits, Misses: rc.Misses, Other: rc.Other,
			HitRate: hitRate(rc.Hits, rc.Misses),
		})
	}

	// Recent events, newest first.
	n := s.recentCap
	if !s.filled {
		n = s.next
	}
	out.Recent = make([]recentEvent, 0, n)
	for i := 0; i < n; i++ {
		idx := (s.next - 1 - i + s.recentCap) % s.recentCap
		out.Recent = append(out.Recent, s.recent[idx])
	}
	return out
}

func hitRate(hits, misses int64) float64 {
	total := hits + misses
	if total == 0 {
		return 0
	}
	return float64(hits) / float64(total)
}
