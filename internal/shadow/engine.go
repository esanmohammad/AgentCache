package shadow

import (
	"fmt"
	"log/slog"
	"math/rand/v2"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// Config bundles the learning & safety knobs (mirrors config.Learning, PLAN.md §10).
type Config struct {
	TargetMatchRate float64       // threshold-learner precision target (e.g. 0.995)
	MinSupport      int           // min samples before a learned threshold / drift action
	FPBudget        float64       // adaptive-TTL projected false-positive ceiling
	DriftBar        float64       // live match-rate below which a route auto-demotes
	LiveSampleRate  float64       // fraction of live hits re-checked upstream (permanent shadow sample)
	Window          int           // per-route rolling sample capacity
	TTLMin          time.Duration // adaptive TTL lower bound
	TTLMax          time.Duration // adaptive TTL upper bound
	// SampleRoutePerMin / SampleUSDPerMin bound the billable live sampling (M20):
	// per-route samples/min and global estimated USD/min. Both 0 = unlimited.
	SampleRoutePerMin int
	SampleUSDPerMin   float64
}

// Engine is the shadow/learning facade the proxy talks to. It owns the recorder,
// threshold learner, adaptive-TTL controller and drift detector, and turns the
// stream of "would the cache have matched upstream?" observations into calibrated
// parameters and — on live routes — an auto-demote safety net.
//
// It never serves hits or calls upstreams itself; the proxy feeds it outcomes
// and consults it for sampling and learned parameters. Safe for concurrent use.
type Engine struct {
	rec     *Recorder
	learner *Learner
	ttl     *TTLController
	drift   *Detector
	cmp     Comparator
	modes   *cache.Modes
	metrics *obs.Metrics
	log     *slog.Logger
	audit   *obs.AuditLog // M19 audit trail; nil = no audit (Record is nil-safe)

	sampleRate float64
	gov        *samplingGovernor // M20 sampling cost ceiling; nil = probabilistic only
	cost       CostEstimator     // M20 sample-cost estimator; nil = treat samples as free
}

// SetAudit installs the audit log so a drift auto-demote is recorded as an
// attributed mode-change event (M19). nil (the default) leaves auditing off.
// Wiring-time only.
func (e *Engine) SetAudit(a *obs.AuditLog) { e.audit = a }

// SetSamplingCost installs the cost estimator used to price live shadow samples
// against the USD/min ceiling (M20). nil leaves samples priced at $0 (the
// route-rate cap still applies). Wiring-time only.
func (e *Engine) SetSamplingCost(c CostEstimator) { e.cost = c }

// SampleCostUSD prices a model response's token usage for the sampling budget,
// using the installed estimator (0 when none is set or the model is unknown). The
// handler calls it at the sample call site to derive estUSD (and again on the
// fetched response to record actual spend).
func (e *Engine) SampleCostUSD(model string, u provider.Usage) float64 {
	if e.cost == nil {
		return 0
	}
	return e.cost.SavedUSD(model, u)
}

// RecordSampleSpend records the actual USD a completed live sample cost: it feeds
// the governor's rolling USD/min budget and the cumulative SampleSpendUSD metric.
// Safe with a nil governor (meters spend without enforcing a ceiling).
func (e *Engine) RecordSampleSpend(usd float64) {
	if e.gov != nil {
		e.gov.recordSpend(usd)
	}
	if e.metrics != nil && usd > 0 {
		e.metrics.SampleSpendUSD.Add(usd)
	}
}

// NewEngine wires the learning subsystem from cfg. modes is the runtime mode
// registry the drift detector demotes through; metrics and log may be nil.
func NewEngine(cfg Config, modes *cache.Modes, metrics *obs.Metrics, log *slog.Logger) *Engine {
	rec := NewRecorder(cfg.Window, sinkFrom(metrics))
	e := &Engine{
		rec:        rec,
		learner:    NewLearner(rec, cfg.TargetMatchRate, cfg.MinSupport),
		ttl:        NewTTLController(rec, cfg.TTLMin, cfg.TTLMax, cfg.FPBudget, cfg.MinSupport),
		cmp:        CanonicalComparator{},
		modes:      modes,
		metrics:    metrics,
		log:        log,
		sampleRate: cfg.LiveSampleRate,
		gov:        newSamplingGovernor(cfg.SampleRoutePerMin, cfg.SampleUSDPerMin),
	}
	e.drift = NewDetector(rec, modes, cfg.DriftBar, cfg.MinSupport, e.onDemote)
	return e
}

// onDemote is the drift detector's alert: a live route fell below the match-rate
// bar and was reverted to shadow. We log it loudly; the metric is bumped via the
// divergence counter on the mismatches that triggered it.
func (e *Engine) onDemote(route Route, matchRate float64, n int) {
	if e.log != nil {
		e.log.Warn("route auto-demoted to shadow (drift)",
			"path", route.Path, "provider", route.Provider, "model", route.Model,
			"tenant", route.Tenant, "match_rate", matchRate, "samples", n)
	}
	// Attributed audit record (M19): exactly one ActionModeChange per demotion,
	// actor "drift-detector", live->shadow, with the triggering match-rate +
	// sample count. ReqID is empty — a drift demotion has no request context (it
	// may fire from an async sample). Tenant is the opaque id, never a credential.
	e.audit.Record(obs.AuditEvent{
		Actor:    "drift-detector",
		Action:   obs.ActionModeChange,
		Path:     string(route.Path),
		Provider: route.Provider,
		Tenant:   route.Tenant,
		Before:   string(cache.ModeLive),
		After:    string(cache.ModeShadow),
		Detail:   fmt.Sprintf("model=%s match_rate=%.4f samples=%d", route.Model, matchRate, n),
	})
}

// EnablePromotion turns on shadow→live auto-promotion (the capstone of the loop;
// default OFF). promotable is the externally-supplied safety guard — true only when a
// route may safely serve live (the bag-baseline veto and embedder-quality check live
// there, in the proxy wiring that knows the lane). The engine supplies the rest of the
// gate from its own state: the learned threshold, the live-sampling feasibility check,
// and an audited promotion alert. It returns whether promotion actually took effect
// (false if the dead-band or a nil predicate left it disabled — fail-safe).
//
// CONTRACT: wiring-time only, before serving.
func (e *Engine) EnablePromotion(promoteBar float64, minPromoteSupport int, promotable func(Route) bool) bool {
	if promotable == nil || e.sampleRate <= 0 {
		// No guard, or no live sampling at all → a promoted route could never be
		// watched and demoted. Refuse to enable (fail-safe).
		return false
	}
	e.drift.SetPromotion(PromotionConfig{
		PromoteBar:        promoteBar,
		MinPromoteSupport: minPromoteSupport,
		LearnedThreshold:  e.LearnedThreshold,
		Promotable:        promotable,
		CanSample:         e.CanSampleLive,
		OnPromote:         e.onPromote,
	})
	return e.drift.PromotionEnabled()
}

// CanSampleLive reports whether a route can be re-checked against upstream once live —
// the permanent drift sample. A route that can never be sampled (LiveSampleRate <= 0)
// could never be auto-demoted if it later drifted, so it must not be auto-promoted in
// the first place. (The M20 governor only THROTTLES sampling; it never zeroes it, so
// the rate gate is the feasibility floor.)
func (e *Engine) CanSampleLive(Route) bool { return e.sampleRate > 0 }

// onPromote is the promotion controller's alert: a stable shadow route earned live
// serving. Logged loudly and recorded as an attributed audit event (shadow→live,
// actor "promotion-controller"), mirroring onDemote.
func (e *Engine) onPromote(route Route, matchRate float64, n int) {
	if e.log != nil {
		e.log.Info("route auto-promoted to live (stable shadow)",
			"path", route.Path, "provider", route.Provider, "model", route.Model,
			"tenant", route.Tenant, "match_rate", matchRate, "samples", n)
	}
	e.audit.Record(obs.AuditEvent{
		Actor:    "promotion-controller",
		Action:   obs.ActionModeChange,
		Path:     string(route.Path),
		Provider: route.Provider,
		Tenant:   route.Tenant,
		Before:   string(cache.ModeShadow),
		After:    string(cache.ModeLive),
		Detail:   fmt.Sprintf("model=%s match_rate=%.4f samples=%d", route.Model, matchRate, n),
	})
}

// RecordDivergence records a SHADOW-mode observation: the candidate the lane
// would have served (cand/sim/had) versus the real upstream response. It is the
// calibration signal for the threshold learner. Observations with no candidate
// (had==false) carry no signal and are dropped.
func (e *Engine) RecordDivergence(route Route, reqHash string, cand *provider.CanonicalResponse, sim float64, had bool, real *provider.CanonicalResponse, latencyDelta time.Duration) {
	if !had {
		return
	}
	match := e.cmp.Match(cand, real)
	e.rec.Add(Record{
		TS: time.Now(), Route: route, ReqHash: reqHash,
		Similarity: sim, Match: match, Source: SrcShadow, LatencyDelta: latencyDelta,
	})
	e.note("shadow divergence", route, sim, match)
	// Symmetric to drift's Observe→Check: a fresh shadow sample is a chance to
	// auto-PROMOTE this route shadow→live if it has earned it. A no-op unless
	// promotion is enabled (default off).
	e.drift.CheckPromote(route)
}

// ShouldSampleLive reports whether a live hit should be re-checked against
// upstream — the permanent shadow sample that feeds drift detection. It is
// probabilistic (LiveSampleRate) and only meaningful for approximate routes.
// When a sampling governor is installed (M20), a probabilistically-chosen sample
// is additionally gated by the per-route rate and the global USD/min ceiling
// (estUSD is the estimated cost of the upstream re-call); a governor-declined
// sample bumps SampleDenied. With no governor it is purely probabilistic — the
// pre-M20 behavior.
func (e *Engine) ShouldSampleLive(route Route, estUSD float64) bool {
	if e.sampleRate <= 0 || rand.Float64() >= e.sampleRate {
		return false
	}
	if e.gov != nil && !e.gov.allow(route, estUSD) {
		if e.metrics != nil {
			e.metrics.SampleDenied.Inc()
		}
		return false
	}
	return true
}

// ObserveLiveSample records a drift observation for a LIVE route: the served
// cached response versus a freshly fetched real response. It feeds the drift
// detector, which may auto-demote the route to shadow.
func (e *Engine) ObserveLiveSample(route Route, reqHash string, served *provider.CanonicalResponse, sim float64, real *provider.CanonicalResponse, latencyDelta time.Duration) {
	match := e.cmp.Match(served, real)
	e.drift.Observe(Record{
		TS: time.Now(), Route: route, ReqHash: reqHash,
		Similarity: sim, Match: match, Source: SrcLive, LatencyDelta: latencyDelta,
	})
	e.note("live shadow sample", route, sim, match)
}

func (e *Engine) note(msg string, route Route, sim float64, match bool) {
	if !match && e.metrics != nil {
		e.metrics.ShadowDivergence.Inc()
	}
	if e.log != nil {
		e.log.Info(msg,
			"path", route.Path, "provider", route.Provider, "model", route.Model,
			"tenant", route.Tenant, "similarity", sim, "match", match)
	}
}

// LearnedThreshold returns the calibrated serve threshold for route and whether
// one could be derived from the current sample (PLAN.md §10). Consumed by the
// dashboard and by promotion decisions.
func (e *Engine) LearnedThreshold(route Route) (float64, bool) { return e.learner.Threshold(route) }

// ThresholdForReq is the semantic path's learned-threshold provider (Pattern 5):
// it maps a request to the calibrated serve threshold for its semantic route,
// returning ok=false when the route has not accumulated enough shadow evidence
// yet (so the path falls back to its configured static threshold). Wired via
// semantic.Path.SetThresholdFunc.
func (e *Engine) ThresholdForReq(req *provider.CanonicalRequest) (float64, bool) {
	return e.LearnedThreshold(Route{
		Path:     cache.PathSemantic,
		Provider: string(req.Provider),
		Model:    req.Model,
		Tenant:   req.Tenant,
	})
}

// SuggestTTL returns the adaptive TTL for route given its configured base TTL.
func (e *Engine) SuggestTTL(route Route, base time.Duration) time.Duration {
	return e.ttl.TTL(route, base)
}

// TTLFor adapts SuggestTTL to the cache.TTLController seam so the tool and
// semantic lanes can size their store TTLs from the live shadow match-rate
// without importing shadow (M12). The cache.Route and shadow.Route fields are
// identical, so the mapping is mechanical. Fail-safe: returns base until a route
// accumulates enough shadow evidence (inherited from TTLController.TTL).
func (e *Engine) TTLFor(route cache.Route, base time.Duration) time.Duration {
	return e.SuggestTTL(Route{
		Path: route.Path, Provider: route.Provider, Model: route.Model, Tenant: route.Tenant,
	}, base)
}

// Compile-time assertion that Engine satisfies the cache-layer TTL seam.
var _ cache.TTLController = (*Engine)(nil)

// MatchRate exposes the current rolling match-rate and sample count for route.
func (e *Engine) MatchRate(route Route) (float64, int) { return e.rec.MatchRate(route) }

// metricsSink forwards every divergence record's slog-worthy outcome; we keep it
// minimal (the counter is bumped in note()), but the Sink seam lets a bbolt /
// dashboard persister (M10) attach without touching the hot path.
type metricsSink struct{}

func (metricsSink) Emit(Record) {}

func sinkFrom(_ *obs.Metrics) Sink { return metricsSink{} }
