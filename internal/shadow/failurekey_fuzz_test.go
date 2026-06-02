package shadow

import "testing"

// FuzzFailureKeyIsolation checks the failure-cache key (Pattern 6) is INJECTIVE over
// its full isolation tuple (tenant, provider, model, rawHash): a cached FAILURE for
// one tenant/model must never be keyed identically to another's, or a retry storm on
// tenant A could be suppressed by — or leak the shape of — tenant B's failure. The
// key is length-prefixed; the fuzz tries adversarial colons/digits/empties to break
// the prefix injectivity.
func FuzzFailureKeyIsolation(f *testing.F) {
	f.Add("alice", "anthropic", "claude", "h", "bob", "anthropic", "claude", "h")
	f.Add("", "", "", "", "", "", "", "")
	f.Add("1", "x", "m", "h", "", "1x", "m", "h")     // length-prefix-mimicking split
	f.Add("a:b", "p", "m", "h", "a", "b:p", "m", "h") // colon adversarial
	f.Add("3:abc", "p", "m", "h", "abc", "p", "m", "h")

	f.Fuzz(func(t *testing.T, t1, p1, m1, h1, t2, p2, m2, h2 string) {
		k1 := FailureKey(t1, p1, m1, h1)
		k2 := FailureKey(t2, p2, m2, h2)
		if FailureKey(t1, p1, m1, h1) != k1 {
			t.Fatal("FailureKey not deterministic")
		}
		same := t1 == t2 && p1 == p2 && m1 == m2 && h1 == h2
		switch {
		case same && k1 != k2:
			t.Fatalf("identical tuple produced different failure keys: %q vs %q", k1, k2)
		case !same && k1 == k2:
			t.Fatalf("FAILURE-KEY ISOLATION COLLISION: (%q,%q,%q,%q) vs (%q,%q,%q,%q) -> %q",
				t1, p1, m1, h1, t2, p2, m2, h2, k1)
		}
		if t1 != t2 && k1 == k2 {
			t.Fatalf("TENANT ISOLATION BREACH in failure key: %q vs %q -> %q", t1, t2, k1)
		}
	})
}
