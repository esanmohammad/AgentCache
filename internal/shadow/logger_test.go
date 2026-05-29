package shadow

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"agentcache/internal/cache"
)

// recRoute is a convenience constructor for distinct test Routes; varying the
// tenant is enough to produce a Route that is unequal under map-key comparison.
func recRoute(tenant string) Route {
	return Route{
		Path:     cache.PathSemantic,
		Provider: "anthropic",
		Model:    "claude",
		Tenant:   tenant,
	}
}

// recSink records every Record it is handed so tests can assert that Add emits
// exactly once per call and that emission happens with the right payload. It is
// concurrency-safe because Add invokes Emit outside the Recorder lock and the
// concurrency test drives many Add goroutines at once.
type recSink struct {
	mu   sync.Mutex
	got  []Record
	hits atomic.Int64
}

func (s *recSink) Emit(r Record) {
	s.hits.Add(1)
	s.mu.Lock()
	s.got = append(s.got, r)
	s.mu.Unlock()
}

// recReentrantSink calls back into the Recorder from inside Emit. It exists to
// prove the spec's load-bearing contract that Emit is invoked OUTSIDE the
// Recorder's lock: if the implementation regressed to calling Emit while holding
// the write lock, the re-entrant read here (Samples/MatchRate take the RLock)
// and the nested Add (write lock) would deadlock against the held write lock.
// The test surfaces that as a watchdog timeout rather than hanging forever.
type recReentrantSink struct {
	r        *Recorder
	route    Route
	observed atomic.Int64 // samples the re-entrant read saw at Emit time
	reAdds   atomic.Int64 // nested Adds performed (guarded so it cannot recurse forever)
}

func (s *recReentrantSink) Emit(rec Record) {
	// Re-enter on the read paths: these acquire the RLock, impossible to take
	// if Emit is (wrongly) running under the write lock.
	got := s.r.Samples(s.route)
	s.observed.Store(int64(len(got)))
	_, _ = s.r.MatchRate(s.route)

	// Re-enter on the write path exactly once, on a different route, to prove
	// the write lock is genuinely free during Emit. The nested Add itself fires
	// Emit, so the CAS guard ensures only the first outer Emit recurses.
	if s.reAdds.CompareAndSwap(0, 1) {
		s.r.Add(Record{Route: recRoute("reentrant-other"), Match: true})
	}
}

// recMatch builds a Record carrying a given match outcome for the supplied
// route. Similarity is set to a sentinel so copy-independence can be checked.
func recMatch(route Route, match bool) Record {
	return Record{Route: route, Match: match, Similarity: 0.5}
}

// TestRecorderEvictionKeepsLastWindowInOrder verifies the ring semantics: after
// more than `window` Adds only the most-recent `window` samples survive, in
// insertion order (oldest->newest).
func TestRecorderEvictionKeepsLastWindowInOrder(t *testing.T) {
	t.Parallel()
	const recWindow = 3
	r := NewRecorder(recWindow, nil)
	route := recRoute("evict")

	// Add 6 samples with strictly increasing similarities so we can identify
	// exactly which ones were retained by value and position.
	const recAdds = 6
	for i := 0; i < recAdds; i++ {
		r.Add(Record{Route: route, Similarity: float64(i), Match: i%2 == 0})
	}

	got := r.Samples(route)
	if len(got) != recWindow {
		t.Fatalf("retained %d samples, want %d", len(got), recWindow)
	}
	// The last `recWindow` indices added were 3,4,5.
	for i, s := range got {
		wantSim := float64(recAdds - recWindow + i)
		if s.Similarity != wantSim {
			t.Errorf("sample[%d].Similarity = %v, want %v (order/eviction wrong)", i, s.Similarity, wantSim)
		}
		wantMatch := (recAdds-recWindow+i)%2 == 0
		if s.Match != wantMatch {
			t.Errorf("sample[%d].Match = %v, want %v", i, s.Match, wantMatch)
		}
	}
}

// TestRecorderEvictionNeverGrowsUnbounded drives far more Adds than the window
// and asserts the retained length is pinned at exactly `window` on every
// overflow (not just once at the end), and that the newest/oldest boundaries are
// correct. This proves the bound is enforced continuously under steady traffic.
func TestRecorderEvictionNeverGrowsUnbounded(t *testing.T) {
	t.Parallel()
	const recWindow = 4
	r := NewRecorder(recWindow, nil)
	route := recRoute("bound")

	const recAdds = 1000
	for i := 0; i < recAdds; i++ {
		r.Add(Record{Route: route, Similarity: float64(i), Match: true})
		if got := r.Samples(route); len(got) > recWindow {
			t.Fatalf("after %d adds window grew to %d, want <= %d", i+1, len(got), recWindow)
		}
	}
	got := r.Samples(route)
	if len(got) != recWindow {
		t.Fatalf("final window = %d, want %d", len(got), recWindow)
	}
	if got[len(got)-1].Similarity != float64(recAdds-1) {
		t.Errorf("newest sample = %v, want %v (newest must be retained)", got[len(got)-1].Similarity, float64(recAdds-1))
	}
	if got[0].Similarity != float64(recAdds-recWindow) {
		t.Errorf("oldest retained = %v, want %v", got[0].Similarity, float64(recAdds-recWindow))
	}
}

// TestRecorderMatchRateMath checks the match-rate arithmetic and n over a known
// mixed set of outcomes.
func TestRecorderMatchRateMath(t *testing.T) {
	t.Parallel()
	r := NewRecorder(10, nil)
	route := recRoute("rate")

	// 3 matches, 1 miss -> 0.75 over n=4.
	for _, m := range []bool{true, false, true, true} {
		r.Add(recMatch(route, m))
	}

	rate, n := r.MatchRate(route)
	if n != 4 {
		t.Fatalf("n = %d, want 4", n)
	}
	if rate != 0.75 {
		t.Fatalf("rate = %v, want 0.75", rate)
	}
}

// TestRecorderMatchRateRespectsWindow ensures the rate reflects only the
// retained window, not all-time history, after eviction.
func TestRecorderMatchRateRespectsWindow(t *testing.T) {
	t.Parallel()
	const recWindow = 2
	r := NewRecorder(recWindow, nil)
	route := recRoute("ratewin")

	// First two are misses, then two matches. Only the last two (matches)
	// survive, so the rate must be 1.0 over n=2.
	for _, m := range []bool{false, false, true, true} {
		r.Add(recMatch(route, m))
	}

	rate, n := r.MatchRate(route)
	if n != recWindow {
		t.Fatalf("n = %d, want %d", n, recWindow)
	}
	if rate != 1.0 {
		t.Fatalf("rate = %v, want 1.0 (older misses must have been evicted)", rate)
	}
}

// TestRecorderSamplesAreIndependentCopy mutates the slice returned by Samples
// and confirms the Recorder's internal state is untouched on re-read, and that
// two successive snapshots do not alias one another.
func TestRecorderSamplesAreIndependentCopy(t *testing.T) {
	t.Parallel()
	r := NewRecorder(5, nil)
	route := recRoute("copy")
	r.Add(Record{Route: route, Similarity: 1.0, Match: true})
	r.Add(Record{Route: route, Similarity: 2.0, Match: false})

	first := r.Samples(route)
	// Scribble over the returned copy.
	for i := range first {
		first[i] = Sample{Similarity: -1, Match: true}
	}

	second := r.Samples(route)
	if len(second) != 2 {
		t.Fatalf("len after mutation = %d, want 2", len(second))
	}
	if second[0].Similarity != 1.0 || second[0].Match != true {
		t.Errorf("sample[0] mutated internally: %+v", second[0])
	}
	if second[1].Similarity != 2.0 || second[1].Match != false {
		t.Errorf("sample[1] mutated internally: %+v", second[1])
	}
	// Two snapshots must not share a backing array either: mutating the second
	// must not retroactively change a value re-read in the third.
	second[0] = Sample{Similarity: 999, Match: false}
	third := r.Samples(route)
	if third[0].Similarity != 1.0 {
		t.Errorf("snapshots alias each other: third[0]=%v after mutating second[0]", third[0].Similarity)
	}
}

// TestRecorderSinkReceivesOneEmitPerAdd asserts the Sink is called exactly once
// per Add, with the full Records in order.
func TestRecorderSinkReceivesOneEmitPerAdd(t *testing.T) {
	t.Parallel()
	sink := &recSink{}
	r := NewRecorder(100, sink)
	route := recRoute("sink")

	const recN = 5
	for i := 0; i < recN; i++ {
		r.Add(Record{Route: route, Similarity: float64(i), Match: true})
	}

	if got := sink.hits.Load(); got != recN {
		t.Fatalf("Emit called %d times, want %d", got, recN)
	}
	sink.mu.Lock()
	defer sink.mu.Unlock()
	if len(sink.got) != recN {
		t.Fatalf("captured %d records, want %d", len(sink.got), recN)
	}
	for i, rec := range sink.got {
		if rec.Similarity != float64(i) {
			t.Errorf("emitted record[%d].Similarity = %v, want %v", i, rec.Similarity, float64(i))
		}
	}
}

// TestRecorderEmitPayloadIsFullRecord proves Emit forwards the full Record (not
// the projected Sample): the Sink's whole purpose is durable persistence of the
// entire entry (PLAN.md §10), which the Sample projection would lose.
func TestRecorderEmitPayloadIsFullRecord(t *testing.T) {
	t.Parallel()
	sink := &recSink{}
	r := NewRecorder(10, sink)
	route := recRoute("payload")

	rec := Record{
		TS:           time.Unix(12345, 0),
		Route:        route,
		ReqHash:      "deadbeef",
		Similarity:   0.875,
		Match:        true,
		LatencyDelta: 7 * time.Millisecond,
	}
	r.Add(rec)

	sink.mu.Lock()
	defer sink.mu.Unlock()
	if len(sink.got) != 1 {
		t.Fatalf("captured %d records, want 1", len(sink.got))
	}
	if got := sink.got[0]; got != rec {
		t.Errorf("Emit got %+v, want full record %+v", got, rec)
	}
}

// TestRecorderEmitHappensOutsideLock proves the spec's load-bearing contract:
// the Sink's Emit runs with no Recorder lock held, so a Sink may re-enter the
// Recorder (read its own window, even append more Records) without deadlocking.
// If Emit regressed to running under the write lock, the re-entrant Samples /
// MatchRate (RLock) and nested Add (write lock) would block forever; the
// watchdog converts that hang into a clean test failure.
func TestRecorderEmitHappensOutsideLock(t *testing.T) {
	t.Parallel()
	sink := &recReentrantSink{route: recRoute("reentrant")}
	r := NewRecorder(10, sink)
	sink.r = r

	done := make(chan struct{})
	go func() {
		r.Add(Record{Route: sink.route, Similarity: 0.9, Match: true})
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Add did not return within 2s: Emit is holding a lock the re-entrant Sink needs (deadlock)")
	}

	// The re-entrant read saw the freshly-appended sample, confirming Add stored
	// it before releasing the lock and calling Emit.
	if got := sink.observed.Load(); got != 1 {
		t.Errorf("re-entrant Samples saw %d samples at Emit time, want 1", got)
	}
	// The nested Add on the other route must have taken effect.
	if _, n := r.MatchRate(recRoute("reentrant-other")); n != 1 {
		t.Errorf("nested re-entrant Add produced n=%d on its route, want 1", n)
	}
}

// TestRecorderNilSinkDoesNotPanic confirms Add is safe when no Sink is wired.
func TestRecorderNilSinkDoesNotPanic(t *testing.T) {
	t.Parallel()
	r := NewRecorder(4, nil)
	r.Add(recMatch(recRoute("nilsink"), true)) // must not panic
}

// TestRecorderDefaultWindow exercises the documented clamp: a non-positive
// window is replaced by the §10 default of 500, so a zero/negative argument
// retains up to 500 samples (not 0, which would silently drop everything).
func TestRecorderDefaultWindow(t *testing.T) {
	t.Parallel()
	for _, w := range []int{0, -1, -500} {
		r := NewRecorder(w, nil)
		route := recRoute("defwin")
		const recAdds = 600
		for i := 0; i < recAdds; i++ {
			r.Add(Record{Route: route, Similarity: float64(i), Match: true})
		}
		if got := r.Samples(route); len(got) != 500 {
			t.Errorf("NewRecorder(%d) retained %d, want default 500", w, len(got))
		}
	}
}

// TestRecorderUnknownRouteIsEmpty checks the zero-state behaviour: an unknown or
// zero Route yields empty Samples and a (0,0) MatchRate.
func TestRecorderUnknownRouteIsEmpty(t *testing.T) {
	t.Parallel()
	r := NewRecorder(10, nil)

	if got := r.Samples(recRoute("never-added")); len(got) != 0 {
		t.Errorf("Samples(unknown) = %v, want empty", got)
	}
	if rate, n := r.MatchRate(recRoute("never-added")); rate != 0 || n != 0 {
		t.Errorf("MatchRate(unknown) = (%v, %d), want (0, 0)", rate, n)
	}
	// The zero Route must behave the same way.
	var recZero Route
	if got := r.Samples(recZero); len(got) != 0 {
		t.Errorf("Samples(zero route) = %v, want empty", got)
	}
	if rate, n := r.MatchRate(recZero); rate != 0 || n != 0 {
		t.Errorf("MatchRate(zero route) = (%v, %d), want (0, 0)", rate, n)
	}
}

// TestRecorderConcurrentAccess hammers the Recorder from many goroutines doing
// Add, MatchRate, and Samples across both a shared route and per-goroutine
// routes. Each returned snapshot is mutated in the hot loop to expose any
// aliasing with internal state under `-race`. It asserts no panic, that the
// emission count equals total Adds, and that every route stays capped.
func TestRecorderConcurrentAccess(t *testing.T) {
	t.Parallel()
	const (
		recGoroutines = 16
		recPerG       = 200
		recWindow     = 32
	)
	sink := &recSink{}
	r := NewRecorder(recWindow, sink)
	shared := recRoute("shared")

	var wg sync.WaitGroup
	wg.Add(recGoroutines)
	for g := 0; g < recGoroutines; g++ {
		go func(id int) {
			defer wg.Done()
			own := recRoute("g-" + string(rune('a'+id%26)))
			for i := 0; i < recPerG; i++ {
				r.Add(Record{Route: shared, Similarity: float64(i), Match: i%2 == 0})
				r.Add(Record{Route: own, Similarity: float64(i), Match: true})
				// Interleave concurrent reads on both code paths, and mutate the
				// returned snapshot to surface any aliasing with internal state.
				_, _ = r.MatchRate(shared)
				snap := r.Samples(own)
				for j := range snap {
					snap[j] = Sample{Similarity: -1, Match: false}
				}
			}
		}(g)
	}
	wg.Wait()

	// Every Add must have produced exactly one Emit.
	wantEmits := int64(recGoroutines * recPerG * 2)
	if got := sink.hits.Load(); got != wantEmits {
		t.Errorf("Emit count = %d, want %d", got, wantEmits)
	}
	// The shared route received far more than `recWindow` Adds; the bound must
	// still hold.
	if got := r.Samples(shared); len(got) != recWindow {
		t.Errorf("shared window size = %d, want %d (bound violated)", len(got), recWindow)
	}
	if _, n := r.MatchRate(shared); n != recWindow {
		t.Errorf("shared MatchRate n = %d, want %d", n, recWindow)
	}
	// Owned routes must each be capped too (every goroutine wrote recPerG > cap
	// to its own route), proving the bound is per-route, not global.
	for id := 0; id < recGoroutines; id++ {
		own := recRoute("g-" + string(rune('a'+id%26)))
		if got := r.Samples(own); len(got) != recWindow {
			t.Errorf("own route %d window = %d, want %d", id, len(got), recWindow)
		}
	}
}
