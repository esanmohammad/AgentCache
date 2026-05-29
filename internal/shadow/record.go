// Package shadow implements AgentCache's learning & safety layer (PLAN.md §10):
// divergence logging, the threshold learner, adaptive TTL, and drift
// auto-demote. It turns the byproduct of shadow-mode traffic — a stream of
// "would the cached answer have matched the real upstream answer?" observations —
// into calibrated thresholds and a safety net that reverts a drifting live route
// back to shadow.
//
// Nothing in this package serves cache hits or talks to upstreams; it only
// observes outcomes the proxy feeds it and adjusts control-plane state
// (cache.Modes) and learned parameters. All exported types are safe for
// concurrent use.
package shadow

import (
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/provider"
)

// Route identifies the unit that modes, thresholds and drift detection act on:
// a (path, provider, model, tenant) tuple. Threshold learning and drift are
// keyed on this — never coarser — so one tenant's calibration or demotion can
// never affect another's.
type Route struct {
	Path     cache.Name
	Provider string
	Model    string
	Tenant   string
}

// Sample is one labelled retrieval outcome: the lane's retrieval Similarity for
// the candidate it would have served, and whether that cached candidate Matched
// the real upstream response. These feed both the threshold learner and the
// drift detector.
type Sample struct {
	Similarity float64
	Match      bool
}

// Record is a full divergence-log entry (PLAN.md §10).
type Record struct {
	TS           time.Time
	Route        Route
	ReqHash      string
	Similarity   float64
	Match        bool
	LatencyDelta time.Duration
}

// Sample projects a Record onto the (similarity, match) pair the learner and
// drift detector consume.
func (r Record) Sample() Sample { return Sample{Similarity: r.Similarity, Match: r.Match} }

// Comparator decides whether a cached response is equivalent to a real upstream
// response for divergence accounting. Implementations must ignore non-semantic
// differences (reasoning traces, token usage, ids, timestamps, raw bytes) and
// compare only the content that determines whether serving the cache would have
// been correct.
type Comparator interface {
	Match(cached, real *provider.CanonicalResponse) bool
}
