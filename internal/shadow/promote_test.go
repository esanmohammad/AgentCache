package shadow

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"agentcache/internal/cache"
)

// --- helpers -----------------------------------------------------------------

type promoteSpy struct {
	mu    sync.Mutex
	calls []driftCall // reuse driftCall{route, rate, n}
}

func (s *promoteSpy) alert() PromoteAlert {
	return func(route Route, rate float64, n int) {
		s.mu.Lock()
		s.calls = append(s.calls, driftCall{route: route, rate: rate, n: n})
		s.mu.Unlock()
	}
}

func (s *promoteSpy) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.calls)
}

func (s *promoteSpy) last() driftCall {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls[len(s.calls)-1]
}

// promoRoute builds a semantic Route for the given model on the shared coords.
func promoRoute(model string) Route {
	return Route{Path: cache.PathSemantic, Provider: driftProv, Model: model, Tenant: driftTenant}
}

// stdPromotion returns a PromotionConfig with all gates permissive except the bar +
// support, so a test can isolate one gate by overriding a single field.
func stdPromotion(onPromote PromoteAlert) PromotionConfig {
	return PromotionConfig{
		PromoteBar:        0.99,
		MinPromoteSupport: 10,
		LearnedThreshold:  func(Route) (float64, bool) { return 0.9, true },
		Promotable:        func(Route) bool { return true },
		CanSample:         func(Route) bool { return true },
		OnPromote:         onPromote,
	}
}

// feedShadow records n SrcShadow samples for route and re-checks for promotion after
// each, mirroring the production RecordDivergence→CheckPromote hot path.
func feedShadow(d *Detector, rec *Recorder, route Route, match bool, n int) {
	for i := 0; i < n; i++ {
		rec.Add(Record{Route: route, Match: match, Source: SrcShadow})
		d.CheckPromote(route)
	}
}

func newPromoteFixture(t *testing.T, defaultMode cache.Mode, cfg PromotionConfig) (*cache.Modes, *Recorder, *Detector) {
	t.Helper()
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: defaultMode})
	rec := NewRecorder(500, nil)
	d := NewDetector(rec, modes, 0.98, 10, nil)
	d.SetPromotion(cfg)
	if !d.PromotionEnabled() {
		t.Fatal("promotion did not enable with a valid config")
	}
	return modes, rec, d
}

func modeOf(m *cache.Modes, r Route) cache.Mode { return m.Mode(r.Path, r.Provider, r.Tenant) }

// --- core promotion ----------------------------------------------------------

func TestPromoteStableShadowToLiveOnce(t *testing.T) {
	spy := &promoteSpy{}
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(spy.alert()))
	route := promoRoute("m")

	feedShadow(d, rec, route, true, 10) // 10/10 = 1.0 >= 0.99, n=10 >= 10

	if got := modeOf(modes, route); got != cache.ModeLive {
		t.Fatalf("route not promoted: mode = %q, want live", got)
	}
	if got := spy.count(); got != 1 {
		t.Fatalf("OnPromote fired %d times, want 1", got)
	}
	c := spy.last()
	if c.n < 10 || !(c.rate >= 0.99) {
		t.Fatalf("promote alert (rate=%v n=%d) does not back the bar", c.rate, c.n)
	}

	// Continuing to feed (now a live route) must NOT re-promote.
	feedShadow(d, rec, route, true, 10)
	if got := spy.count(); got != 1 {
		t.Fatalf("re-promoted: count = %d, want 1", got)
	}
}

func TestNoPromoteBelowBar(t *testing.T) {
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(nil))
	route := promoRoute("m")
	// 8 match + 2 mismatch = 0.8 < 0.99, with n=10 support.
	rec.Add(Record{Route: route, Match: false, Source: SrcShadow})
	rec.Add(Record{Route: route, Match: false, Source: SrcShadow})
	feedShadow(d, rec, route, true, 8)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("promoted below bar: mode = %q, want shadow", got)
	}
}

func TestNoPromoteBelowSupport(t *testing.T) {
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(nil))
	route := promoRoute("m")
	feedShadow(d, rec, route, true, 9) // rate 1.0 but n=9 < minPromoteSupport(10)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("promoted below support: mode = %q, want shadow", got)
	}
	feedShadow(d, rec, route, true, 1) // now n=10
	if got := modeOf(modes, route); got != cache.ModeLive {
		t.Fatalf("not promoted after reaching support: mode = %q, want live", got)
	}
}

func TestNoPromoteWithoutLearnedThreshold(t *testing.T) {
	cfg := stdPromotion(nil)
	cfg.LearnedThreshold = func(Route) (float64, bool) { return 1.0, false } // never calibrated
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, cfg)
	route := promoRoute("m")
	feedShadow(d, rec, route, true, 20)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("promoted without a learned threshold: mode = %q, want shadow", got)
	}
}

func TestNoPromoteWhenNotPromotable(t *testing.T) {
	cfg := stdPromotion(nil)
	cfg.Promotable = func(Route) bool { return false } // e.g. bag baseline
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, cfg)
	route := promoRoute("m")
	feedShadow(d, rec, route, true, 20)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("promoted an unpromotable (bag) route: mode = %q, want shadow", got)
	}
}

func TestNoPromoteWhenCannotSample(t *testing.T) {
	cfg := stdPromotion(nil)
	cfg.CanSample = func(Route) bool { return false } // route can't be watched live
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, cfg)
	route := promoRoute("m")
	feedShadow(d, rec, route, true, 20)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("promoted a route that cannot be sampled: mode = %q, want shadow", got)
	}
}

// --- agreement across co-resident models -------------------------------------

func TestPromoteRequiresModelAgreement(t *testing.T) {
	// Two well-observed models under one triple; one below the bar must block the
	// whole triple (Modes has no model axis, so promoting would serve the bad sibling).
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(nil))
	good := promoRoute("good")
	bad := promoRoute("bad")
	// Add the disqualifying sibling FIRST so it is present when good's check runs
	// (feedShadow checks after every sample). bad: 7 match + 3 mismatch = 0.7, n=10.
	for i := 0; i < 3; i++ {
		rec.Add(Record{Route: bad, Match: false, Source: SrcShadow})
	}
	feedShadow(d, rec, bad, true, 7)
	feedShadow(d, rec, good, true, 10) // good is 1.0, but the triple holds a bad sibling
	if got := modeOf(modes, good); got != cache.ModeShadow {
		t.Fatalf("triple promoted despite a disqualifying sibling model: mode = %q, want shadow", got)
	}
}

func TestPromoteIgnoresUnderSupportedSibling(t *testing.T) {
	// A barely-seen sibling model (n < support) must NOT block promotion (else a stale
	// single sample would block forever); drift backstops it once it serves live.
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(nil))
	good := promoRoute("good")
	rare := promoRoute("rare")
	rec.Add(Record{Route: rare, Match: false, Source: SrcShadow}) // 1 sample, under support
	feedShadow(d, rec, good, true, 10)
	if got := modeOf(modes, good); got != cache.ModeLive {
		t.Fatalf("under-supported sibling blocked promotion: mode = %q, want live", got)
	}
}

// --- no flapping --------------------------------------------------------------

func TestNoAutoRepromoteAfterAutoDemote(t *testing.T) {
	pspy := &promoteSpy{}
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(pspy.alert()))

	route := promoRoute("m")
	// 1) Promote on stable shadow.
	feedShadow(d, rec, route, true, 10)
	if modeOf(modes, route) != cache.ModeLive {
		t.Fatal("setup: route should be live after promotion")
	}

	// 2) Drift it down on the LIVE signal → auto-demote.
	for i := 0; i < 15; i++ {
		d.Observe(Record{Route: route, Match: false, Source: SrcLive})
	}
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("route not demoted on drift: mode = %q, want shadow", got)
	}

	// 3) Feed a fresh burst of perfect SHADOW samples. The SrcShadow rate is now high
	//    again, but the sticky pBlocked latch must REFUSE auto-re-promotion until a
	//    human intervenes — this is the anti-flap guarantee.
	feedShadow(d, rec, route, true, 30)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("route auto-re-promoted after an auto-demote (FLAP): mode = %q, want shadow", got)
	}
	if got := pspy.count(); got != 1 {
		t.Fatalf("promotion fired %d times; the demoted route must not re-promote", got)
	}
}

func TestHumanRepromoteReArmsThenCanAutoPromoteAgain(t *testing.T) {
	pspy := &promoteSpy{}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	rec := NewRecorder(40, nil) // small window so the drift mismatches age out on recovery
	d := NewDetector(rec, modes, 0.98, 10, nil)
	d.SetPromotion(stdPromotion(pspy.alert()))
	route := promoRoute("m")

	feedShadow(d, rec, route, true, 10) // promote #1 (live)
	for i := 0; i < 15; i++ {           // drift → auto-demote (shadow, pBlocked)
		d.Observe(Record{Route: route, Match: false, Source: SrcLive})
	}
	if modeOf(modes, route) != cache.ModeShadow {
		t.Fatal("setup: route should be shadow after demote")
	}

	// Recovery: a burst of good shadow samples. With the small window the old
	// mismatches age out, so the route's blended rate is healthy again — but pBlocked
	// must still suppress AUTO-re-promotion (only a human can clear the safety trip).
	feedShadow(d, rec, route, true, 40)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("auto-re-promoted while still pBlocked: mode = %q, want shadow", got)
	}

	// Human re-promotes to live; a live Check re-arms (pBlocked→pArmed) and, the window
	// now being healthy, does NOT immediately re-demote.
	modes.Set(route.Path, route.Provider, route.Tenant, cache.ModeLive)
	d.Check(route)
	if got := modeOf(modes, route); got != cache.ModeLive {
		t.Fatalf("re-promote was re-demoted despite a healthy window: mode = %q, want live", got)
	}

	// Human takes it back to shadow; now armed + healthy, a stable shadow signal is
	// allowed to auto-promote a SECOND time.
	modes.Set(route.Path, route.Provider, route.Tenant, cache.ModeShadow)
	feedShadow(d, rec, route, true, 15)
	if got := modeOf(modes, route); got != cache.ModeLive {
		t.Fatalf("re-armed route did not auto-promote: mode = %q, want live", got)
	}
	if got := pspy.count(); got != 2 {
		t.Fatalf("promotion fired %d times, want 2 (re-armed)", got)
	}
}

// --- isolation ----------------------------------------------------------------

func TestPromoteIsolatedPerTenant(t *testing.T) {
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(nil))
	acme := Route{Path: cache.PathSemantic, Provider: driftProv, Model: "m", Tenant: "acme"}
	other := Route{Path: cache.PathSemantic, Provider: driftProv, Model: "m", Tenant: "other"}

	feedShadow(d, rec, acme, true, 10) // only acme earns promotion
	if got := modeOf(modes, acme); got != cache.ModeLive {
		t.Fatalf("acme not promoted: %q", got)
	}
	if got := modeOf(modes, other); got != cache.ModeShadow {
		t.Fatalf("promoting acme leaked to other tenant: mode = %q, want shadow", got)
	}
}

// --- source separation --------------------------------------------------------

func TestPromoteIgnoresLiveSamples(t *testing.T) {
	// A window full of high-match LIVE samples (not shadow) must NOT drive promotion:
	// promotion reads the SrcShadow signal only.
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(nil))
	route := promoRoute("m")
	for i := 0; i < 30; i++ {
		rec.Add(Record{Route: route, Match: true, Source: SrcLive})
	}
	d.CheckPromote(route)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("promoted on live samples alone: mode = %q, want shadow", got)
	}
}

// --- default off + bad config -------------------------------------------------

func TestPromotionDisabledByDefault(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	rec := NewRecorder(500, nil)
	d := NewDetector(rec, modes, 0.98, 10, nil) // no SetPromotion
	if d.PromotionEnabled() {
		t.Fatal("promotion enabled without SetPromotion")
	}
	route := promoRoute("m")
	feedShadow(d, rec, route, true, 50)
	if got := modeOf(modes, route); got != cache.ModeShadow {
		t.Fatalf("a demote-only detector promoted: mode = %q, want shadow", got)
	}
}

func TestSetPromotionRejectsNoDeadBand(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	rec := NewRecorder(500, nil)
	d := NewDetector(rec, modes, 0.98, 10, nil)
	cfg := stdPromotion(nil)
	cfg.PromoteBar = 0.98 // equal to demote bar: no dead-band → must reject
	d.SetPromotion(cfg)
	if d.PromotionEnabled() {
		t.Fatal("promotion enabled with PromoteBar == demote bar (no dead-band)")
	}
}

// --- concurrency (-race) ------------------------------------------------------

func TestPromoteConcurrentChecksFireOnce(t *testing.T) {
	pspy := &promoteSpy{}
	modes, rec, d := newPromoteFixture(t, cache.ModeShadow, stdPromotion(pspy.alert()))
	route := promoRoute("m")
	// Seed enough perfect shadow samples that the route already clears the gate.
	for i := 0; i < 20; i++ {
		rec.Add(Record{Route: route, Match: true, Source: SrcShadow})
	}

	const goroutines = 64
	var ready, done sync.WaitGroup
	var start atomic.Bool
	ready.Add(goroutines)
	done.Add(goroutines)
	for i := 0; i < goroutines; i++ {
		go func() {
			ready.Done()
			for !start.Load() {
				runtime.Gosched()
			}
			d.CheckPromote(route)
			done.Done()
		}()
	}
	ready.Wait()
	start.Store(true)
	done.Wait()

	if got := modeOf(modes, route); got != cache.ModeLive {
		t.Fatalf("route not promoted under concurrency: %q", got)
	}
	if got := pspy.count(); got != 1 {
		t.Fatalf("promotion fired %d times under concurrency, want exactly 1", got)
	}
}
