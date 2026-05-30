package prefix

import (
	"bytes"
	"fmt"
	"strings"
	"sync"
	"testing"
)

func TestLongestCommonPrefix(t *testing.T) {
	tests := []struct {
		name   string
		bodies [][]byte
		want   int
	}{
		{"empty window", nil, 0},
		{"single body counts fully", [][]byte{[]byte("hello")}, 5},
		{"identical bodies", [][]byte{[]byte("abcdef"), []byte("abcdef")}, 6},
		{"shared prefix", [][]byte{[]byte("abcXYZ"), []byte("abcQRS")}, 3},
		{"no shared prefix", [][]byte{[]byte("abc"), []byte("xyz")}, 0},
		{"shortest bounds lcp", [][]byte{[]byte("abc"), []byte("abcdef")}, 3},
		{"empty body forces zero", [][]byte{[]byte("abc"), []byte("")}, 0},
		{"three bodies", [][]byte{[]byte("common-A"), []byte("common-B"), []byte("common-C")}, 7},
		{"three bodies one diverges early", [][]byte{[]byte("common-A"), []byte("comXon-B"), []byte("common-C")}, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := longestCommonPrefix(tt.bodies); got != tt.want {
				t.Fatalf("longestCommonPrefix(%q) = %d, want %d", tt.bodies, got, tt.want)
			}
		})
	}
}

// TestStabilizesOnSharedPrefix feeds bodies that share a prefix longer than
// minPrefixBytes and asserts that, after `confirmations` consecutive
// qualifying observations, the detector reports stable with a boundary at least
// minPrefixBytes long.
func TestStabilizesOnSharedPrefix(t *testing.T) {
	const minPrefix = 16
	const confirmations = 3
	const window = 4

	d := New(minPrefix, confirmations, window)

	sharedPrefix := "SYSTEM PROMPT: you are a helpful assistant. " // > 16 bytes
	if len(sharedPrefix) <= minPrefix {
		t.Fatalf("test setup: shared prefix %d bytes must exceed minPrefix %d", len(sharedPrefix), minPrefix)
	}

	bodies := [][]byte{
		[]byte(sharedPrefix + "question one"),
		[]byte(sharedPrefix + "a different question two"),
		[]byte(sharedPrefix + "third"),
		[]byte(sharedPrefix + "and a fourth one entirely"),
	}

	// First two observations: a qualifying LCP exists but the streak has not
	// yet reached confirmations, so stable must be false.
	for i := 0; i < confirmations-1; i++ {
		boundary, stable := d.Observe("tenantA", "key1", bodies[i])
		if stable {
			t.Fatalf("observe #%d: stable=true before %d confirmations", i+1, confirmations)
		}
		if i == 0 {
			// First observation is a single body: LCP equals its full length.
			if boundary != len(bodies[0]) {
				t.Fatalf("observe #1 boundary = %d, want %d (full single body)", boundary, len(bodies[0]))
			}
		} else if boundary < minPrefix {
			t.Fatalf("observe #%d boundary = %d, want >= %d", i+1, boundary, minPrefix)
		}
	}

	// The confirming observation must report stable with the expected boundary.
	boundary, stable := d.Observe("tenantA", "key1", bodies[confirmations-1])
	if !stable {
		t.Fatalf("observe #%d: stable=false, want true after %d confirmations", confirmations, confirmations)
	}
	if boundary < minPrefix {
		t.Fatalf("stable boundary = %d, want >= %d", boundary, minPrefix)
	}
	if boundary != len(sharedPrefix) {
		t.Fatalf("stable boundary = %d, want %d (full shared prefix)", boundary, len(sharedPrefix))
	}

	// Boundary() must surface the confirmed value.
	got, ok := d.Boundary("tenantA", "key1")
	if !ok {
		t.Fatal("Boundary: ok=false after stabilization")
	}
	if got != boundary {
		t.Fatalf("Boundary = %d, want %d", got, boundary)
	}
}

// TestDivergentNeverStabilizes feeds bodies with no meaningful common prefix
// and asserts the detector never reports stable and never records a boundary.
func TestDivergentNeverStabilizes(t *testing.T) {
	d := New(16, 2, 4)

	bodies := [][]byte{
		[]byte("alpha request body number one"),
		[]byte("bravo entirely different text"),
		[]byte("charlie has its own beginning"),
		[]byte("delta diverges from the start!"),
		[]byte("echo also shares nothing here."),
	}

	for i, b := range bodies {
		_, stable := d.Observe("tenantB", "key2", b)
		// The very first observation is a single body and would report its
		// full length as LCP, but with two confirmations required it can never
		// be stable on the first call; subsequent calls have LCP 0.
		if stable {
			t.Fatalf("observe #%d on divergent bodies: stable=true, want false", i+1)
		}
	}

	if _, ok := d.Boundary("tenantB", "key2"); ok {
		t.Fatal("Boundary: ok=true for divergent bodies, want false")
	}
}

// TestWindowEviction proves that bodies older than `window` drop out of the LCP
// computation: a long shared prefix established early is abandoned once the
// window fills with bodies that share only a shorter prefix.
func TestWindowEviction(t *testing.T) {
	const minPrefix = 4
	const window = 3

	// confirmations=1 so each qualifying observation reports stable
	// immediately, letting us read the boundary off every call.
	d := New(minPrefix, 1, window)

	longPrefix := "LONGSHAREDPREFIX-" // 17 bytes
	shortPrefix := "SHRT"             // 4 bytes, == minPrefix

	// Fill the window with bodies sharing the long prefix.
	for i := 0; i < window; i++ {
		body := []byte(fmt.Sprintf("%s%d", longPrefix, i))
		boundary, stable := d.Observe("tenantC", "key3", body)
		if !stable {
			t.Fatalf("observe #%d: stable=false during long-prefix fill", i+1)
		}
		if i == 0 {
			// A single body has no peer to differ from: the whole body is
			// trivially its own longest common prefix.
			if boundary != len(body) {
				t.Fatalf("observe #1 boundary = %d, want %d (single body = full length)", boundary, len(body))
			}
		} else if boundary != len(longPrefix) {
			t.Fatalf("observe #%d boundary = %d, want %d (shared long prefix)", i+1, boundary, len(longPrefix))
		}
	}

	// Now feed `window` bodies that share only the short prefix. After exactly
	// `window` such observations all long-prefix bodies have been evicted, so
	// the LCP must collapse to the short prefix length.
	for i := 0; i < window; i++ {
		body := []byte(fmt.Sprintf("%s%d", shortPrefix, i))
		d.Observe("tenantC", "key3", body)
	}

	// One more short-prefix observation to read the settled boundary.
	boundary, stable := d.Observe("tenantC", "key3", []byte(shortPrefix+"final"))
	if !stable {
		t.Fatalf("post-eviction observe: stable=false, want true (short prefix still qualifies)")
	}
	if boundary != len(shortPrefix) {
		t.Fatalf("post-eviction boundary = %d, want %d (long prefix should be evicted)", boundary, len(shortPrefix))
	}
}

// TestWindowDropsBelowMinPrefix confirms that once the window contains only
// fully divergent bodies, the streak resets and Observe stops reporting stable,
// even though an earlier boundary was confirmed.
func TestWindowDropsBelowMinPrefix(t *testing.T) {
	const minPrefix = 8
	const window = 2

	d := New(minPrefix, 1, window)

	shared := "SHAREDPREFIX-"
	d.Observe("t", "k", []byte(shared+"one"))
	boundary, stable := d.Observe("t", "k", []byte(shared+"two"))
	if !stable || boundary != len(shared) {
		t.Fatalf("setup: boundary=%d stable=%v, want %d true", boundary, stable, len(shared))
	}

	// Push two fully divergent bodies so the window holds no shared prefix.
	d.Observe("t", "k", []byte("AAAAAAAAAAAAA"))
	_, stable = d.Observe("t", "k", []byte("BBBBBBBBBBBBB"))
	if stable {
		t.Fatal("after divergent flood: stable=true, want false")
	}

	// The previously confirmed boundary is retained by Boundary().
	got, ok := d.Boundary("t", "k")
	if !ok {
		t.Fatal("Boundary: ok=false, want retained prior boundary")
	}
	if got != len(shared) {
		t.Fatalf("Boundary = %d, want retained %d", got, len(shared))
	}
}

// TestKeysAreIsolated verifies that distinct (tenant, apiKey) tuples do not
// share window state.
func TestKeysAreIsolated(t *testing.T) {
	d := New(8, 1, 4)

	d.Observe("tenant1", "keyA", []byte("PREFIX-AAAAAA-one"))
	d.Observe("tenant1", "keyA", []byte("PREFIX-AAAAAA-two"))

	// A different apiKey under the same tenant must start fresh.
	if _, ok := d.Boundary("tenant1", "keyB"); ok {
		t.Fatal("Boundary(keyB): ok=true, want false (isolated key)")
	}
	// A different tenant with the same apiKey string must start fresh too.
	if _, ok := d.Boundary("tenant2", "keyA"); ok {
		t.Fatal("Boundary(tenant2): ok=true, want false (isolated tenant)")
	}
	// The original tuple is unaffected.
	if _, ok := d.Boundary("tenant1", "keyA"); !ok {
		t.Fatal("Boundary(keyA): ok=false, want true")
	}
}

// TestObserveCopiesBody ensures Observe defensively copies the body, so mutating
// the caller's slice afterward does not corrupt the rolling window.
func TestObserveCopiesBody(t *testing.T) {
	d := New(4, 1, 4)

	// The shared prefix includes the trailing '-', since both bodies carry it.
	prefix := []byte("STABLEPREFIX-")
	b := append([]byte(nil), prefix...)
	b = append(b, []byte("first")...)
	d.Observe("t", "k", b)

	// Mutate the caller's buffer; the detector must not see the change.
	for i := range b {
		b[i] = 'X'
	}

	b2 := append([]byte(nil), prefix...)
	b2 = append(b2, []byte("second")...)
	boundary, stable := d.Observe("t", "k", b2)
	if !stable {
		t.Fatal("stable=false; defensive copy likely failed")
	}
	if boundary != len(prefix) {
		t.Fatalf("boundary = %d, want %d; mutation of caller slice leaked into window", boundary, len(prefix))
	}
}

// TestNewClampsArguments checks that non-positive constructor arguments are
// clamped to safe minimums rather than causing panics or pathological behavior.
func TestNewClampsArguments(t *testing.T) {
	d := New(0, 0, 0)
	if d.minPrefixBytes != 1 || d.confirmations != 1 || d.window != 1 {
		t.Fatalf("clamp: got min=%d conf=%d win=%d, want 1/1/1",
			d.minPrefixBytes, d.confirmations, d.window)
	}

	// With window=1, every Observe sees a single body whose LCP equals its full
	// length, so any non-empty body of >= 1 byte stabilizes immediately.
	boundary, stable := d.Observe("t", "k", []byte("x"))
	if !stable || boundary != 1 {
		t.Fatalf("clamped detector: boundary=%d stable=%v, want 1 true", boundary, stable)
	}
}

// TestConcurrentObserve exercises the mutex by hammering Observe and Boundary
// from many goroutines. Run with -race to catch data races.
func TestConcurrentObserve(t *testing.T) {
	d := New(8, 2, 8)

	shared := strings.Repeat("P", 16)
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			tenant := fmt.Sprintf("tenant-%d", g%4)
			for i := 0; i < 200; i++ {
				body := []byte(fmt.Sprintf("%s-%d-%d", shared, g, i))
				d.Observe(tenant, "key", body)
				d.Boundary(tenant, "key")
			}
		}(g)
	}
	wg.Wait()

	// After the storm, each tenant should have a stable boundary >= minPrefix
	// since all bodies share the 16-byte prefix.
	for i := 0; i < 4; i++ {
		tenant := fmt.Sprintf("tenant-%d", i)
		boundary, ok := d.Boundary(tenant, "key")
		if !ok {
			t.Fatalf("%s: Boundary ok=false after concurrent run", tenant)
		}
		if boundary < len(shared) {
			t.Fatalf("%s: boundary = %d, want >= %d", tenant, boundary, len(shared))
		}
	}
}

// sanity: ensure the defensive copy is a distinct backing array.
func TestDefensiveCopyDistinctBacking(t *testing.T) {
	d := New(1, 1, 2)
	src := []byte("hello")
	d.Observe("t", "k", src)
	d.mu.Lock()
	stored := d.states[key("t", "k")].bodies[0]
	d.mu.Unlock()
	if &stored[0] == &src[0] {
		t.Fatal("stored body shares backing array with caller slice")
	}
	if !bytes.Equal(stored, src) {
		t.Fatalf("stored body = %q, want %q", stored, src)
	}
}

// TestStatesMapIsBounded: the Detector must refuse to track NEW callers past
// maxStates so the per-(tenant,apiKey) map cannot grow without bound under
// credential churn or many tenants (a memory-exhaustion DoS). Already-tracked
// callers keep working after the cap is reached. Regression for the M16 review.
func TestStatesMapIsBounded(t *testing.T) {
	d := New(4, 1, 8)

	// A known caller seen BEFORE the cap keeps a live window.
	d.Observe("t", "known", []byte("abcdefghij"))

	// Flood with distinct keys well past the cap.
	for i := 0; i < maxStates+50; i++ {
		d.Observe("t", fmt.Sprintf("caller-%d", i), []byte("abcdefghij"))
	}

	d.mu.Lock()
	n := len(d.states)
	d.mu.Unlock()
	if n > maxStates {
		t.Fatalf("states map grew past the cap: len=%d, max=%d", n, maxStates)
	}

	// The pre-cap caller is still tracked and still detects (confirmations=1, so a
	// qualifying LCP stabilizes immediately).
	if b, stable := d.Observe("t", "known", []byte("abcdefghij")); !stable || b < 4 {
		t.Fatalf("pre-cap caller lost its window after the flood: boundary=%d stable=%v", b, stable)
	}

	// A brand-new caller past the cap is refused (no detection), but never panics.
	if b, stable := d.Observe("t", "post-cap-new", []byte("abcdefghij")); stable || b != 0 {
		t.Fatalf("new caller past cap should be refused: boundary=%d stable=%v", b, stable)
	}
}
