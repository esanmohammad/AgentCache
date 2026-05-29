package shadow

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"agentcache/internal/cache"
)

// driftProv and driftTenant are the fixed coordinates every test route shares so
// that demotion of one test's route can never bleed into another's expectations.
const (
	driftProv   = "anthropic"
	driftTenant = "acme"
)

// driftCall captures one Alert invocation so tests can assert on the exact
// (route, rate, n) the detector reported, not merely that it fired.
type driftCall struct {
	route Route
	rate  float64
	n     int
}

// driftAlertSpy is a concurrency-safe Alert recorder. Drift alerts may be fired
// from many goroutines (the concurrency test races Check), so every field access
// goes through the mutex and the call counter is the source of truth for
// "exactly once".
type driftAlertSpy struct {
	mu    sync.Mutex
	calls []driftCall
}

// alert returns a closure of the spy suitable for NewDetector. We hand back a
// closure rather than a method value purely to read naturally at the call site.
func (s *driftAlertSpy) alert() Alert {
	return func(route Route, matchRate float64, n int) {
		s.mu.Lock()
		s.calls = append(s.calls, driftCall{route: route, rate: matchRate, n: n})
		s.mu.Unlock()
	}
}

// count reports how many times the alert fired.
func (s *driftAlertSpy) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.calls)
}

// last returns the most recent recorded call; tests only call it after asserting
// count>0 so the index is always valid.
func (s *driftAlertSpy) last() driftCall {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls[len(s.calls)-1]
}

// driftRoute builds a Route on the shared (provider, tenant) for the given path.
func driftRoute(path cache.Name) Route {
	return Route{Path: path, Provider: driftProv, Tenant: driftTenant}
}

// driftRecord builds one divergence Record for route with the given match label.
// Similarity is irrelevant to drift (the detector keys off match-rate alone) so
// we leave it at zero to keep the fixtures honest about what is under test.
func driftRecord(route Route, match bool) Record {
	return Record{Route: route, Match: match}
}

// driftFeed pushes n records for route through the detector via Observe, each
// with the given match label. Observe both records and re-checks, mirroring the
// production hot path.
func driftFeed(d *Detector, route Route, match bool, n int) {
	for i := 0; i < n; i++ {
		d.Observe(driftRecord(route, match))
	}
}

// TestDriftAutoDemoteFiresOnInjectedDrift is the M6 milestone acceptance
// ("injected drift -> auto-demote fires"). A semantic route defaulting to live
// is fed a burst of mismatches; the detector must flip it to shadow and alert
// exactly once with enough support and a rate below the bar.
func TestDriftAutoDemoteFiresOnInjectedDrift(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	rec := NewRecorder(500, nil)
	spy := &driftAlertSpy{}
	d := NewDetector(rec, modes, 0.98, 10, spy.alert())

	route := driftRoute(cache.PathSemantic)
	// Feed strictly more than minSupport mismatches so support is unambiguous.
	driftFeed(d, route, false, 15)

	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("route not demoted: mode = %q, want %q", got, cache.ModeShadow)
	}
	if got := spy.count(); got != 1 {
		t.Fatalf("alert fired %d times, want exactly 1", got)
	}
	c := spy.last()
	if c.route != route {
		t.Errorf("alert route = %+v, want %+v", c.route, route)
	}
	if c.n < 10 {
		t.Errorf("alert n = %d, want >= minSupport (10)", c.n)
	}
	if !(c.rate < 0.98) {
		t.Errorf("alert rate = %v, want < bar 0.98", c.rate)
	}

	// Continuing to feed mismatches after the demotion must NOT re-fire: the
	// route is now shadow + fired, so the safety trip stays latched. This proves
	// the milestone's "exactly once" claim survives ongoing observation, not just
	// the burst that tripped it.
	driftFeed(d, route, false, 10)
	if got := spy.count(); got != 1 {
		t.Fatalf("alert re-fired after demotion: count = %d, want 1", got)
	}
	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("route mode drifted after demotion: mode = %q, want %q", got, cache.ModeShadow)
	}
}

// TestDriftHealthyRouteNotDemoted proves the safety net does not fire on a route
// whose match-rate sits comfortably above the bar.
func TestDriftHealthyRouteNotDemoted(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	rec := NewRecorder(500, nil)
	spy := &driftAlertSpy{}
	d := NewDetector(rec, modes, 0.98, 10, spy.alert())

	route := driftRoute(cache.PathSemantic)
	driftFeed(d, route, true, 100) // rate 1.0, well above 0.98

	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeLive {
		t.Fatalf("healthy route was demoted: mode = %q, want %q", got, cache.ModeLive)
	}
	if got := spy.count(); got != 0 {
		t.Fatalf("alert fired %d times on healthy route, want 0", got)
	}
}

// TestDriftInsufficientSupportNotDemoted proves a low rate is ignored until it
// has enough samples behind it: all mismatches but fewer than minSupport must
// not trip the trap.
func TestDriftInsufficientSupportNotDemoted(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	rec := NewRecorder(500, nil)
	spy := &driftAlertSpy{}
	d := NewDetector(rec, modes, 0.98, 10, spy.alert())

	route := driftRoute(cache.PathSemantic)
	driftFeed(d, route, false, 9) // all mismatches, but n < minSupport

	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeLive {
		t.Fatalf("route demoted on insufficient support: mode = %q, want %q", got, cache.ModeLive)
	}
	if got := spy.count(); got != 0 {
		t.Fatalf("alert fired %d times below support, want 0", got)
	}

	// One more mismatch crosses the support threshold and must now demote.
	d.Observe(driftRecord(route, false))
	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("route not demoted after reaching support: mode = %q, want %q", got, cache.ModeShadow)
	}
	if got := spy.count(); got != 1 {
		t.Fatalf("alert fired %d times after reaching support, want 1", got)
	}
}

// TestDriftShadowRouteUntouched proves the detector never auto-promotes and never
// mutates a route that is not currently live: a route defaulting to shadow stays
// shadow and never alerts, even drowning in mismatches.
func TestDriftShadowRouteUntouched(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	rec := NewRecorder(500, nil)
	spy := &driftAlertSpy{}
	d := NewDetector(rec, modes, 0.98, 10, spy.alert())

	route := driftRoute(cache.PathSemantic)
	driftFeed(d, route, false, 50)

	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("shadow route was changed: mode = %q, want %q", got, cache.ModeShadow)
	}
	if got := spy.count(); got != 0 {
		t.Fatalf("alert fired %d times on shadow route, want 0", got)
	}
}

// TestDriftConcurrentCheckFiresOnce is the -race guard for exactly-once: many
// goroutines hammer Check on an already-drifting route simultaneously, and only
// one demotion + alert may result.
func TestDriftConcurrentCheckFiresOnce(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	rec := NewRecorder(500, nil)
	spy := &driftAlertSpy{}
	d := NewDetector(rec, modes, 0.98, 10, spy.alert())

	route := driftRoute(cache.PathSemantic)
	// Seed the rolling window with enough mismatches that the route is already
	// over the support threshold and below the bar before any Check runs.
	for i := 0; i < 20; i++ {
		rec.Add(driftRecord(route, false))
	}

	const goroutines = 64
	var ready, done sync.WaitGroup
	var start atomic.Bool
	ready.Add(goroutines)
	done.Add(goroutines)
	for i := 0; i < goroutines; i++ {
		go func() {
			ready.Done()
			// Spin until released so the Checks overlap as much as possible. We
			// yield in the loop so a tight empty spin cannot starve the scheduler
			// on a constrained (few-core, -race-instrumented) runner — the goal is
			// maximal overlap, not to monopolise a P.
			for !start.Load() {
				runtime.Gosched()
			}
			d.Check(route)
			done.Done()
		}()
	}
	ready.Wait()
	start.Store(true)
	done.Wait()

	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("route not demoted under concurrency: mode = %q, want %q", got, cache.ModeShadow)
	}
	if got := spy.count(); got != 1 {
		t.Fatalf("alert fired %d times under concurrency, want exactly 1", got)
	}
}

// TestDriftReArmAfterRePromote proves the trip is per-transition: after an
// auto-demote, a manual re-promotion to live re-arms detection so a fresh batch
// of drift demotes and alerts a SECOND time.
func TestDriftReArmAfterRePromote(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	rec := NewRecorder(500, nil)
	spy := &driftAlertSpy{}
	d := NewDetector(rec, modes, 0.98, 10, spy.alert())

	route := driftRoute(cache.PathSemantic)

	// First drift: demote + alert once.
	driftFeed(d, route, false, 15)
	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("first demotion failed: mode = %q, want %q", got, cache.ModeShadow)
	}
	if got := spy.count(); got != 1 {
		t.Fatalf("after first drift, alert count = %d, want 1", got)
	}

	// Manual re-promotion (e.g. operator decides the drift was transient).
	modes.Set(route.Path, route.Provider, route.Tenant, cache.ModeLive)

	// A bare Check while live re-arms the detector. The route's window is still
	// full of mismatches, so this same Check should immediately demote again.
	d.Check(route)
	if got := modes.Mode(route.Path, route.Provider, route.Tenant); got != cache.ModeShadow {
		t.Fatalf("second demotion failed: mode = %q, want %q", got, cache.ModeShadow)
	}
	if got := spy.count(); got != 2 {
		t.Fatalf("after re-promote + drift, alert count = %d, want 2", got)
	}
	// The second alert must describe the SAME route's NEW transition with the
	// support still backing it, proving the demotion came from re-arm + the
	// still-full mismatch window rather than a stale or spurious fire.
	c := spy.last()
	if c.route != route {
		t.Errorf("second alert route = %+v, want %+v", c.route, route)
	}
	if c.n < 10 {
		t.Errorf("second alert n = %d, want >= minSupport (10)", c.n)
	}
	if !(c.rate < 0.98) {
		t.Errorf("second alert rate = %v, want < bar 0.98", c.rate)
	}

	// And it must still be exactly-once for the new transition: more Checks while
	// shadow add nothing.
	d.Check(route)
	d.Check(route)
	if got := spy.count(); got != 2 {
		t.Fatalf("alert re-fired while shadow: count = %d, want 2", got)
	}
}
