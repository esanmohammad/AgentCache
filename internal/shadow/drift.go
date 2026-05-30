package shadow

import (
	"sync"

	"agentcache/internal/cache"
)

// Alert is the side-effect a Detector fires exactly once when it auto-demotes a
// drifting live route back to shadow (PLAN.md §10 "Drift auto-demote"). It is
// invoked with the route, the rolling match-rate that tripped the bar, and the
// sample count n that backed that rate. The Detector always calls it OUTSIDE its
// own lock so an alert handler may do arbitrary work (page, log, enqueue) without
// risking a deadlock or stalling concurrent Check callers.
type Alert func(route Route, matchRate float64, n int)

// Detector implements drift auto-demote: a live route keeps a permanent shadow
// sample (every served request is still compared against the real upstream and
// recorded), and when that route's rolling match-rate falls below a configured
// bar — with enough support behind it — the route is automatically reverted from
// live to shadow and an alert fires.
//
// The design intent is that an auto-demotion is a one-shot safety trip per
// live→shadow transition, not a repeating siren. Once a route has been demoted
// we remember it in the fired set and refuse to demote (or re-alert) it again,
// even under a storm of concurrent Check calls, until a human (or the dashboard)
// has explicitly re-promoted the route back to live. Re-promotion re-arms the
// trip so genuine future drift on the same route is caught again. This keeps the
// alert exactly-once per transition while still allowing the route to be watched
// across its whole lifecycle.
//
// All methods are safe for concurrent use.
type Detector struct {
	rec        *Recorder
	modes      *cache.Modes
	bar        float64
	minSupport int
	alert      Alert

	// mu guards fired and serializes the read-modify-write of the demotion
	// decision so that, even with many goroutines calling Check on the same
	// drifting route at once, exactly one observes the route as still live and
	// not-yet-fired and therefore performs the single demotion + alert.
	mu sync.Mutex
	// fired records routes that have already been auto-demoted and not yet
	// re-promoted. Its presence is what makes demotion idempotent; its removal
	// on re-promotion is what re-arms detection.
	fired map[Route]bool
}

// NewDetector builds a Detector watching match-rates via rec and acting on modes.
// bar is the match-rate floor (a route is demoted when its rolling rate drops
// strictly below bar). minSupport is the minimum number of samples required
// before a low rate is trusted enough to act on; a non-positive minSupport is
// treated as 1 so a single mismatch can never be silently ignored by a zero
// threshold. alert may be nil, in which case demotion still happens but no
// notification is fired.
func NewDetector(rec *Recorder, modes *cache.Modes, bar float64, minSupport int, alert Alert) *Detector {
	if minSupport <= 0 {
		minSupport = 1
	}
	return &Detector{
		rec:        rec,
		modes:      modes,
		bar:        bar,
		minSupport: minSupport,
		alert:      alert,
		fired:      make(map[Route]bool),
	}
}

// Observe is the hot-path entry point: it records the divergence outcome into the
// rolling window and then immediately re-evaluates the route for drift. Recording
// and checking are coupled here so callers cannot forget to check after adding a
// sample — every observed outcome is a chance to trip the safety net.
func (d *Detector) Observe(rec Record) {
	d.rec.Add(rec)
	d.Check(rec.Route)
}

// Check evaluates a single route for drift auto-demotion. It is split out from
// Observe so the proxy (or tests) can re-check a route without adding a sample.
//
// The decision is made under d.mu in two phases:
//
//  1. Re-arm: if the route is currently live yet still marked fired, a human or
//     the dashboard must have re-promoted it after a prior auto-demotion. We
//     clear the fired flag so genuine future drift is caught again. (We only
//     re-arm when the route is live: a route we demoted that is still shadow has
//     not been re-promoted, so its fired flag must stay set to suppress a
//     duplicate alert.)
//
//  2. Demote: if the route has not already fired, has at least minSupport samples,
//     a rolling match-rate strictly below bar, AND is currently live, we flip it
//     to shadow, mark it fired, and capture (rate, n) to alert on.
//
// Holding the lock across both the read of the current mode and the Set makes the
// transition atomic: only the single goroutine that observes the route as
// live-and-not-yet-fired will demote, so the alert is fired exactly once per
// live→shadow transition no matter how many Checks race. The alert itself is
// fired only after the lock is released.
func (d *Detector) Check(route Route) {
	var (
		demoted bool
		rate    float64
		n       int
	)

	d.mu.Lock()
	// Phase 1 — re-arm on manual re-promotion.
	live := d.modes.Mode(route.Path, route.Provider, route.Tenant) == cache.ModeLive
	if live && d.fired[route] {
		delete(d.fired, route)
	}

	// Phase 2 — demote on confirmed drift. We re-read fired because phase 1 may
	// have cleared it. Note we never auto-promote: demotion is gated on the route
	// being live right now, so shadow/off routes are left untouched.
	if !d.fired[route] {
		if r, cnt := d.rec.MatchRate(route); cnt >= d.minSupport && r < d.bar && live {
			// modes.Set is control-plane-aware (M17): when a durable control plane is
			// installed, this demotion is persisted (survives restart) and broadcast
			// across the cluster automatically — no change needed here.
			d.modes.Set(route.Path, route.Provider, route.Tenant, cache.ModeShadow)
			d.fired[route] = true
			demoted = true
			rate = r
			n = cnt
		}
	}
	d.mu.Unlock()

	// Fire the alert outside the lock so handlers cannot deadlock or block peers.
	if demoted && d.alert != nil {
		d.alert(route, rate, n)
	}
}
