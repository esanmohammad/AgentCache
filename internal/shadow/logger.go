package shadow

import (
	"sync"

	"agentcache/internal/cache"
)

// Sink is the pluggable downstream for divergence records. The Recorder calls
// Emit once per accepted Record so that callers can persist the full entry
// (PLAN.md §10 writes it to a bbolt bucket and a dashboard) without the
// Recorder having to know about storage. Emit is invoked OUTSIDE the Recorder's
// lock, so a slow or blocking Sink can never stall concurrent Add/Samples/
// MatchRate callers; implementations that touch I/O should therefore be
// prepared for concurrent Emit calls from multiple Add goroutines and must do
// their own synchronisation.
type Sink interface {
	Emit(Record)
}

// Recorder keeps, per Route, a bounded rolling window of the most recent
// retrieval outcomes (Sample values) and optionally forwards every full Record
// to a Sink. It is the in-memory feeder for the threshold learner and the drift
// auto-demote detector: those read the rolling MatchRate while the proxy feeds
// raw Records in. We keep only Samples (not full Records) in memory because the
// learner and drift detector only ever need (similarity, match) pairs, and a
// Route can accumulate a high volume of traffic — bounding to a window keeps
// memory flat and makes the match-rate reflect *recent* behaviour, which is the
// signal drift detection needs.
//
// All methods are safe for concurrent use.
type Recorder struct {
	// mu guards window. We use an RWMutex because Samples and MatchRate are
	// read-only snapshots that can run concurrently with one another, while
	// Add is the only writer.
	mu sync.RWMutex
	// cap is the per-route window capacity; at most this many most-recent
	// samples are retained for any single Route.
	cap int
	// sink, if non-nil, receives every accepted Record via Emit, called after
	// the lock is released so it can never block in-memory accounting.
	sink Sink
	// window holds, per Route, the bounded sample history oldest->newest.
	// Route is comparable, so it is used directly as the map key.
	window map[Route][]Sample
}

// NewRecorder constructs a Recorder whose per-route window retains at most
// window most-recent samples. A non-positive window is treated as the default
// of 500, matching the sizing the rest of §10 assumes for rolling shadow
// samples. sink may be nil, in which case Add performs no emission.
func NewRecorder(window int, sink Sink) *Recorder {
	if window <= 0 {
		window = 500
	}
	return &Recorder{
		cap:    window,
		sink:   sink,
		window: make(map[Route][]Sample),
	}
}

// Add appends rec's projected Sample to rec.Route's rolling window, evicting the
// oldest sample(s) so the window never exceeds the configured capacity, then —
// after releasing the lock — forwards the full Record to the Sink if one is
// configured.
//
// The two phases are deliberately separated: in-memory accounting happens under
// the write lock and must stay fast, whereas Emit may do I/O. Calling Emit
// outside the lock means a slow Sink cannot serialise the hot path or deadlock
// against a Sink that re-enters the Recorder.
func (r *Recorder) Add(rec Record) {
	r.mu.Lock()
	buf := append(r.window[rec.Route], rec.Sample())
	// Enforce the bound. When we overflow we drop the oldest entries and
	// re-slice; copying down to a fresh backing array keeps the slice from
	// pinning the evicted (and any further) elements, so memory stays bounded
	// rather than the backing array growing without limit under steady traffic.
	if len(buf) > r.cap {
		trimmed := make([]Sample, r.cap)
		copy(trimmed, buf[len(buf)-r.cap:])
		buf = trimmed
	}
	r.window[rec.Route] = buf
	r.mu.Unlock()

	if r.sink != nil {
		r.sink.Emit(rec)
	}
}

// Samples returns a fresh copy of route's current window, oldest->newest. The
// copy is independent of the Recorder's internal state, so callers may retain or
// mutate the returned slice without affecting (or racing) future Adds. An
// unknown or zero Route yields an empty slice.
func (r *Recorder) Samples(route Route) []Sample {
	r.mu.RLock()
	defer r.mu.RUnlock()
	src := r.window[route]
	if len(src) == 0 {
		return nil
	}
	out := make([]Sample, len(src))
	copy(out, src)
	return out
}

// MatchRate reports the fraction of samples in route's current window whose
// Match is true, along with n, the window size the rate was computed over.
// Reporting n lets the learner and drift detector weight the rate by sample
// support and ignore routes with too little traffic to trust. When the window
// is empty it returns (0, 0). It counts samples of EVERY source (the blended
// rate the drift detector and learner read); the promotion controller reads the
// source-filtered MatchRateBySource instead.
func (r *Recorder) MatchRate(route Route) (rate float64, n int) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	src := r.window[route]
	n = len(src)
	if n == 0 {
		return 0, 0
	}
	matches := 0
	for _, s := range src {
		if s.Match {
			matches++
		}
	}
	return float64(matches) / float64(n), n
}

// MatchRateBySource reports the match-rate over ONLY the samples of the given
// source in route's window, with n the count of that source. It is the clean
// signal the promotion controller gates on: promotion reads SrcShadow so a
// leftover live re-check sample (from a prior live stint of a since-demoted route)
// can never inflate the promote rate. Empty → (0, 0).
func (r *Recorder) MatchRateBySource(route Route, want Source) (rate float64, n int) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	matches := 0
	for _, s := range r.window[route] {
		if s.Source != want {
			continue
		}
		n++
		if s.Match {
			matches++
		}
	}
	if n == 0 {
		return 0, 0
	}
	return float64(matches) / float64(n), n
}

// ModelsUnder returns every Route currently in the window that shares the given
// (path, provider, tenant) triple — i.e. the distinct models observed under the
// control-plane route the promotion controller acts on. The promotion gate uses it
// to require AGREEMENT across all co-resident models before flipping the triple to
// live, since cache.Modes has no model axis: promoting on one deterministic model's
// evidence must not enable live serving for an unevaluated free-form sibling model.
func (r *Recorder) ModelsUnder(path cache.Name, provider, tenant string) []Route {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Route
	for rt := range r.window {
		if rt.Path == path && rt.Provider == provider && rt.Tenant == tenant {
			out = append(out, rt)
		}
	}
	return out
}
