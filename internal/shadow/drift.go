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

// PromoteAlert is the symmetric side-effect fired exactly once when a stable shadow
// route is auto-PROMOTED to live (the capstone of the self-calibrating loop). Like
// Alert it runs outside the lock and carries the shadow match-rate + support that
// justified the promotion.
type PromoteAlert func(route Route, matchRate float64, n int)

// PromotionConfig enables and parameterizes shadow→live auto-promotion (default OFF:
// without SetPromotion the Detector is demote-only, exactly as before). It is the
// symmetric half of drift: a shadow route that has DEMONSTRATED, over a real
// production false-positive signal, that serving it would be safe is flipped to live.
//
// Every field is REQUIRED for promotion to ever fire; a nil predicate is treated as
// "return false" (fail-safe: that gate can never pass), and a PromoteBar that does
// not strictly exceed the demote bar disables promotion entirely (the dead-band that
// prevents flapping must exist).
type PromotionConfig struct {
	// PromoteBar is the SrcShadow match-rate at or above which a route may promote.
	// It MUST exceed the demote bar (a strict dead-band) or promotion is disabled.
	PromoteBar float64
	// MinPromoteSupport is the minimum SrcShadow sample count a model must have before
	// its rate is trusted for promotion. Larger than the demote MinSupport so promotion
	// is slower to fire than demotion (fast safety, slow serving).
	MinPromoteSupport int
	// LearnedThreshold reports a model's calibrated serve threshold and whether one
	// exists yet. Promotion REQUIRES ok==true for every qualifying model — i.e. the
	// route has proven some cutoff hits the precision target on its served subset.
	LearnedThreshold func(Route) (float64, bool)
	// Promotable reports whether a model's route may safely serve live at all. It
	// encodes the bag-baseline guard (a route the lane would refuse to serve live must
	// never be auto-promoted) and any embedder-quality veto. false ⇒ never promote.
	Promotable func(Route) bool
	// CanSample reports whether a route can be re-checked once live (the permanent
	// drift sample). A route the loop cannot watch must not be auto-promoted — without
	// the live sample, drift could never demote it back. false ⇒ never promote.
	CanSample func(Route) bool
	// OnPromote, if non-nil, fires once per shadow→live auto-promotion, outside the lock.
	OnPromote PromoteAlert
}

func (c PromotionConfig) ready(demoteBar float64) bool {
	return c.PromoteBar > demoteBar && c.MinPromoteSupport > 0 &&
		c.LearnedThreshold != nil && c.Promotable != nil && c.CanSample != nil
}

// routeTriple is the (path, provider, tenant) key cache.Modes acts on — coarser than
// a shadow.Route, which also carries the model. Promotion state is tracked here
// because a promotion flips the whole triple to live (Modes has no model axis), so the
// gate requires AGREEMENT across the models observed under the triple.
type routeTriple struct {
	path     cache.Name
	provider string
	tenant   string
}

func tripleOf(r Route) routeTriple {
	return routeTriple{path: r.Path, provider: r.Provider, tenant: r.Tenant}
}

// pstate is the per-triple promotion latch. pArmed = eligible to auto-promote;
// pPromoted = this controller already promoted it (exactly-once, never re-promote);
// pBlocked = this controller auto-demoted it (sticky — no auto-RE-promotion until a
// human/peer flips it live again, which re-arms it). The asymmetry is deliberate: an
// auto-demotion is a one-way safety trip, never silently undone by the same loop that
// could have caused the original false positive.
type pstate uint8

const (
	pArmed pstate = iota
	pPromoted
	pBlocked
)

// Detector implements drift auto-demote and, when promotion is enabled, the symmetric
// shadow→live auto-promote — a single bidirectional controller so the two transitions
// share one lock and one state map and can never race each other on a route's mode.
//
// DEMOTE (unchanged from M6): a live route keeps a permanent shadow sample (every
// served request is re-checked against the real upstream and recorded); when that
// route's rolling match-rate falls below the demote bar with enough support, the route
// is reverted live→shadow and an alert fires, exactly once per live→shadow transition
// (the fired set makes it idempotent; a manual re-promotion re-arms it).
//
// PROMOTE (the new half, default off): a shadow route accumulates the same match-rate
// signal without serving (RecordDivergence on every miss). When EVERY sufficiently-
// observed model under a (path,provider,tenant) triple clears a HIGHER promote bar over
// the SrcShadow signal, has a learned threshold, is safe to serve (promotable) and can
// be watched once live (CanSample) — and none is known-bad — the triple is flipped
// shadow→live, exactly once. The dead-band (PromoteBar > demote bar) plus the sticky
// pBlocked state prevent flapping.
//
// All methods are safe for concurrent use.
type Detector struct {
	rec        *Recorder
	modes      *cache.Modes
	bar        float64 // demote bar
	minSupport int
	alert      Alert

	// mu guards fired + promo and serializes the read-modify-write of every mode
	// transition so that, even under a storm of concurrent Check/CheckPromote calls on
	// one route, exactly one goroutine performs each demote/promote and fires its alert.
	mu sync.Mutex
	// fired is the DEMOTE latch, keyed by the full quad (Route). Its presence makes
	// demotion idempotent; its removal on re-promotion re-arms detection. UNCHANGED.
	fired map[Route]bool
	// promo is the per-triple PROMOTION latch (see pstate). Absent == pArmed.
	promo map[routeTriple]pstate

	// promoCfg, when ready, enables auto-promotion. nil/not-ready = demote-only.
	promoCfg *PromotionConfig
}

// NewDetector builds a Detector watching match-rates via rec and acting on modes.
// bar is the match-rate floor (a route is demoted when its rolling rate drops
// strictly below bar). minSupport is the minimum number of samples required
// before a low rate is trusted enough to act on; a non-positive minSupport is
// treated as 1 so a single mismatch can never be silently ignored by a zero
// threshold. alert may be nil, in which case demotion still happens but no
// notification is fired. Promotion is OFF until SetPromotion is called.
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
		promo:      make(map[routeTriple]pstate),
	}
}

// SetPromotion enables shadow→live auto-promotion with cfg. It is a no-op (promotion
// stays off) unless cfg.ready: PromoteBar must strictly exceed the demote bar (the
// anti-flap dead-band) and every predicate must be non-nil. CONTRACT: wiring-time
// only, before serving — it is not safe to call concurrently with Observe/Check.
func (d *Detector) SetPromotion(cfg PromotionConfig) {
	if !cfg.ready(d.bar) {
		return
	}
	c := cfg
	d.promoCfg = &c
}

// PromotionEnabled reports whether auto-promotion is active.
func (d *Detector) PromotionEnabled() bool { return d.promoCfg != nil }

// Observe is the LIVE-route hot path: record the divergence outcome and re-evaluate
// the route for drift demotion.
func (d *Detector) Observe(rec Record) {
	d.rec.Add(rec)
	d.Check(rec.Route)
}

// Check evaluates a single route for drift auto-demotion (the unchanged M6 behavior).
// It is split out from Observe so the proxy (or tests) can re-check without adding a
// sample.
//
// Under d.mu in two phases: (1) re-arm — if the route is live yet still fired, a human
// re-promoted it after a prior auto-demote, so clear the latch (and re-arm the
// triple's promotion block); (2) demote — if not already fired, with >= minSupport
// samples, a rolling match-rate below bar, and currently live, flip it to shadow, mark
// it fired (and block the triple from auto-re-promotion), and capture (rate, n).
//
// Holding the lock across the mode read and the Set makes the transition atomic so the
// alert fires exactly once per live→shadow transition; the alert itself fires after
// the lock is released.
func (d *Detector) Check(route Route) {
	var (
		demoted bool
		rate    float64
		n       int
	)
	tr := tripleOf(route)

	d.mu.Lock()
	live := d.modes.Mode(route.Path, route.Provider, route.Tenant) == cache.ModeLive

	// Phase 1 — re-arm on manual/peer re-promotion.
	if live {
		if d.fired[route] {
			delete(d.fired, route)
		}
		// A triple that we auto-demoted but is live again must have been re-promoted by
		// a human/peer: re-arm it so future drift is caught AND so auto-promotion is
		// allowed again. (We never auto-undo our own demotion — only an external live
		// flip clears pBlocked.)
		if d.promo[tr] == pBlocked {
			d.promo[tr] = pArmed
		}
	}

	// Phase 2 — demote on confirmed drift (live routes only; never auto-promote here).
	if live && !d.fired[route] {
		if r, cnt := d.rec.MatchRate(route); cnt >= d.minSupport && r < d.bar {
			d.modes.Set(route.Path, route.Provider, route.Tenant, cache.ModeShadow)
			d.fired[route] = true
			// Block the triple from auto-re-promotion until a human re-arms it (sticky).
			d.promo[tr] = pBlocked
			demoted, rate, n = true, r, cnt
		}
	}
	d.mu.Unlock()

	if demoted && d.alert != nil {
		d.alert(route, rate, n)
	}
}

// CheckPromote evaluates a SHADOW route for auto-promotion. It is the symmetric entry
// point to Check, fired from the shadow hot path (RecordDivergence) after a sample is
// recorded. A no-op unless promotion is enabled.
//
// Under d.mu, exactly once like Check: only the goroutine that observes the triple as
// shadow-and-armed AND passing the full agreement gate flips it to live and latches it
// pPromoted; concurrent callers see the latch and no-op. modes.Set runs under the lock
// (matching the demote path's atomicity); OnPromote fires after the lock is released.
func (d *Detector) CheckPromote(route Route) {
	cfg := d.promoCfg
	if cfg == nil {
		return
	}
	var (
		promoted bool
		rate     float64
		n        int
	)
	tr := tripleOf(route)

	d.mu.Lock()
	live := d.modes.Mode(tr.path, tr.provider, tr.tenant) == cache.ModeLive
	if !live && d.promo[tr] == pArmed {
		if ok, r, cnt := d.promotableLocked(tr, cfg); ok {
			d.modes.Set(tr.path, tr.provider, tr.tenant, cache.ModeLive)
			d.promo[tr] = pPromoted
			promoted, rate, n = true, r, cnt
		}
	}
	d.mu.Unlock()

	if promoted && cfg.OnPromote != nil {
		cfg.OnPromote(route, rate, n)
	}
}

// promotableLocked is the full promotion gate, evaluated under d.mu. It returns whether
// the triple may promote, plus the (rate, n) of the strongest qualifying model for the
// alert.
//
// AGREEMENT across models (the fix for cache.Modes having no model axis): every model
// observed under the triple with >= MinPromoteSupport SrcShadow samples must clear
// PromoteBar, have a learned threshold, be promotable, and be sampleable. A single
// well-observed model BELOW the bar (or lacking any of those) DISQUALIFIES the whole
// triple — promoting it would enable live serving for that unsafe sibling model.
// Models with too FEW samples are ignored here (they cannot block forever); if one
// turns out unsafe once it starts serving live, the drift detector demotes the triple.
// At least one qualifying model must exist.
func (d *Detector) promotableLocked(tr routeTriple, cfg *PromotionConfig) (bool, float64, int) {
	models := d.rec.ModelsUnder(tr.path, tr.provider, tr.tenant)
	qualifying := 0
	var bestRate float64
	var bestN int
	for _, m := range models {
		r, cnt := d.rec.MatchRateBySource(m, SrcShadow)
		if cnt < cfg.MinPromoteSupport {
			continue // insufficient evidence: ignore (drift backstops it post-promotion)
		}
		if r < cfg.PromoteBar {
			return false, 0, 0 // a well-observed model is below the bar: disqualify the triple
		}
		if _, ok := cfg.LearnedThreshold(m); !ok {
			return false, 0, 0 // no calibrated threshold yet
		}
		if !cfg.Promotable(m) {
			return false, 0, 0 // lane would refuse to serve this live (e.g. bag baseline)
		}
		if !cfg.CanSample(m) {
			return false, 0, 0 // cannot be watched once live → cannot be safely promoted
		}
		qualifying++
		if cnt > bestN {
			bestRate, bestN = r, cnt
		}
	}
	if qualifying == 0 {
		return false, 0, 0
	}
	return true, bestRate, bestN
}
