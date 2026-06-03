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

// Source distinguishes WHERE a sample came from, so the promotion controller can
// read a clean signal across a mode transition. A shadow-mode miss (RecordDivergence)
// observes what the lane WOULD have served without serving — the pre-serve proxy that
// gates a shadow→live PROMOTION. A live re-check (ObserveLiveSample) observes what a
// served hit actually was vs a fresh upstream — the signal that DEMOTES a drifting live
// route. A route's rolling window can hold both kinds across a transition, so promotion
// reads SrcShadow specifically and a leftover live sample never inflates the promote rate.
//
// SrcShadow is the zero value, so any Sample/Record built without setting Source counts
// as a shadow observation — the conservative default (it can only gate promotion, never
// serving).
type Source uint8

const (
	SrcShadow Source = iota // a shadow-mode "would it have matched?" observation
	SrcLive                 // a re-check of a served live hit (drift sample)
)

// Sample is one labelled retrieval outcome: the lane's retrieval Similarity for
// the candidate it would have served, whether that cached candidate Matched the
// real upstream response, and which Source produced it. These feed the threshold
// learner, the drift detector, and the promotion controller.
type Sample struct {
	Similarity float64
	Match      bool
	Source     Source
}

// Record is a full divergence-log entry (PLAN.md §10).
type Record struct {
	TS           time.Time
	Route        Route
	ReqHash      string
	Similarity   float64
	Match        bool
	Source       Source
	LatencyDelta time.Duration
}

// Sample projects a Record onto the (similarity, match, source) triple the learner,
// drift detector and promotion controller consume.
func (r Record) Sample() Sample {
	return Sample{Similarity: r.Similarity, Match: r.Match, Source: r.Source}
}

// Comparator decides whether a cached response is equivalent to a real upstream
// response for divergence accounting. Implementations must ignore non-semantic
// differences (reasoning traces, token usage, ids, timestamps, raw bytes) and
// compare only the content that determines whether serving the cache would have
// been correct.
type Comparator interface {
	Match(cached, real *provider.CanonicalResponse) bool
}
