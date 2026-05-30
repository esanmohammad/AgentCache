// Package prefix implements Pattern 1 (prefix-cache) detection. It watches a
// rolling window of recent request bodies per (tenant, apiKey) tuple and reports
// when those bodies share a stable common byte prefix long enough to be worth
// caching natively upstream.
//
// This package only DETECTS the boundary (a byte offset); it injects nothing.
// The proxy handler consumes the boundary returned here and, on a confirmed
// prefix in live mode, calls Adapter.InjectPrefixCache to splice the provider's
// native prefix-cache marker into the OUTBOUND request — real for Anthropic
// (cache_control), a no-op for OpenAI/Gemini whose prefix caching is automatic
// (M16). See PLAN.md §7 (Pattern 1) and CODE_FLOW.md §1d′.
//
// # Detection model
//
// For each (tenant, apiKey) key the Detector keeps the last `window` request
// bodies. On every Observe it recomputes the longest common byte prefix (LCP)
// across the entire window. The LCP is considered "qualifying" when its length
// is at least minPrefixBytes. A qualifying LCP must persist for at least
// `confirmations` consecutive Observe calls before the boundary is reported as
// stable. This debounce avoids flapping a native-cache hint on/off when a
// caller's prompt prefix is still settling.
//
// The Detector is safe for concurrent use by multiple goroutines.
package prefix

import "sync"

// state tracks the rolling window and confirmation streak for one
// (tenant, apiKey) key.
type state struct {
	// bodies is the rolling window of the most recent request bodies, oldest
	// first. Its length never exceeds the Detector's window.
	bodies [][]byte

	// streak counts how many consecutive Observe calls have produced a
	// qualifying LCP (length >= minPrefixBytes). It resets to zero whenever
	// the LCP drops below minPrefixBytes.
	streak int

	// stableBoundary is the last LCP length that reached stability, i.e. the
	// boundary reported by the most recent stable=true Observe. It is only
	// meaningful when stableSet is true.
	stableBoundary int

	// stableSet reports whether stableBoundary holds a confirmed boundary.
	stableSet bool
}

// maxStates bounds the number of distinct (tenant, apiKey) windows the Detector
// retains, mirroring cache.Modes' maxOverrides. The handler feeds Observe a
// request-controlled key (a per-credential fingerprint) on every request, so
// without a cap the states map would grow without limit under credential churn
// or many tenants — a memory-exhaustion DoS. Refusing to track a NEW caller past
// the cap is fail-safe: the prefix lane is a hint-only optimization that never
// serves, so declining an overflow caller forgoes a cost saving, never
// correctness.
const maxStates = 8192

// Detector detects a stable common byte prefix across a rolling window of
// recent request bodies, partitioned by (tenant, apiKey). The zero value is not
// usable; construct one with New.
type Detector struct {
	mu sync.Mutex

	minPrefixBytes int
	confirmations  int
	window         int

	states map[string]*state
}

// New returns a Detector.
//
//   - minPrefixBytes is the minimum longest-common-prefix length (in bytes)
//     that counts as a qualifying prefix. Values < 1 are clamped to 1, since a
//     zero-length prefix is never worth caching.
//   - confirmations is the number of consecutive qualifying Observe calls
//     required before a boundary is reported stable. Values < 1 are clamped to
//     1 (report as soon as the prefix first qualifies).
//   - window is the number of most-recent bodies retained per (tenant, apiKey).
//     Values < 1 are clamped to 1.
func New(minPrefixBytes, confirmations, window int) *Detector {
	if minPrefixBytes < 1 {
		minPrefixBytes = 1
	}
	if confirmations < 1 {
		confirmations = 1
	}
	if window < 1 {
		window = 1
	}
	return &Detector{
		minPrefixBytes: minPrefixBytes,
		confirmations:  confirmations,
		window:         window,
		states:         make(map[string]*state),
	}
}

// key builds the map key for a (tenant, apiKey) tuple. A NUL separator keeps
// distinct tuples from colliding (NUL cannot appear in either component for our
// inputs, and even if it could the length-prefix-free form is acceptable here
// because both halves are bounded identifiers, not attacker-controlled blobs).
func key(tenant, apiKey string) string {
	return tenant + "\x00" + apiKey
}

// Observe records body as the newest request for (tenant, apiKey), evicting the
// oldest body if the window is full, then evaluates the rolling window.
//
// It returns the longest common byte prefix length across the current window as
// boundary, and stable=true when that prefix is at least minPrefixBytes long
// and has stayed at least minPrefixBytes long for at least confirmations
// consecutive Observe calls. When stable=false the returned boundary is the
// current LCP length (which may be 0); callers should ignore it unless stable
// is true.
//
// A defensive copy of body is retained, so callers may reuse or mutate the
// passed slice after the call returns.
func (d *Detector) Observe(tenant, apiKey string, body []byte) (boundary int, stable bool) {
	// Copy the caller's bytes OUTSIDE the lock: the copy touches only request-
	// private memory and needs no synchronization, so it must not sit in the
	// global critical section that every tenant/caller contends on.
	cp := make([]byte, len(body))
	copy(cp, body)

	d.mu.Lock()
	defer d.mu.Unlock()

	k := key(tenant, apiKey)
	s := d.states[k]
	if s == nil {
		if len(d.states) >= maxStates {
			// At the cap: refuse a new caller rather than grow without bound. The
			// prefix lane never serves, so this only forgoes an optimization.
			return 0, false
		}
		s = &state{}
		d.states[k] = s
	}

	s.bodies = append(s.bodies, cp)
	if len(s.bodies) > d.window {
		// Drop the oldest body. Shift down so the backing array does not grow
		// unbounded and so evicted bodies become collectable.
		copy(s.bodies, s.bodies[1:])
		s.bodies[len(s.bodies)-1] = nil
		s.bodies = s.bodies[:d.window]
	}

	lcp := longestCommonPrefix(s.bodies)

	if lcp >= d.minPrefixBytes {
		s.streak++
		if s.streak >= d.confirmations {
			s.stableBoundary = lcp
			s.stableSet = true
			return lcp, true
		}
		return lcp, false
	}

	// The prefix no longer qualifies; reset the confirmation streak. The last
	// confirmed boundary (if any) is intentionally retained so Boundary can
	// still report it, but a new run of confirmations is required before
	// Observe reports stable=true again.
	s.streak = 0
	return lcp, false
}

// Boundary returns the last stable boundary recorded for (tenant, apiKey).
// ok=false means no boundary has ever stabilized for that tuple.
func (d *Detector) Boundary(tenant, apiKey string) (boundary int, ok bool) {
	d.mu.Lock()
	defer d.mu.Unlock()

	s := d.states[key(tenant, apiKey)]
	if s == nil || !s.stableSet {
		return 0, false
	}
	return s.stableBoundary, true
}

// longestCommonPrefix returns the length, in bytes, of the longest common
// prefix shared by every slice in bodies. For zero or one bodies the result is
// 0 and len(bodies[0]) respectively: a single body has no "common" prefix to
// speak of beyond itself, and we treat one observation as fully common with
// itself. An empty window yields 0.
func longestCommonPrefix(bodies [][]byte) int {
	switch len(bodies) {
	case 0:
		return 0
	case 1:
		return len(bodies[0])
	}

	// Start from the first body's length as the upper bound, then shrink to the
	// shortest body. The LCP can never exceed the shortest body.
	maxLen := len(bodies[0])
	for _, b := range bodies[1:] {
		if len(b) < maxLen {
			maxLen = len(b)
		}
	}
	if maxLen == 0 {
		return 0
	}

	first := bodies[0]
	for i := 0; i < maxLen; i++ {
		c := first[i]
		for _, b := range bodies[1:] {
			if b[i] != c {
				return i
			}
		}
	}
	return maxLen
}
