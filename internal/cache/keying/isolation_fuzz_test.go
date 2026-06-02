package keying

import (
	"testing"

	"agentcache/internal/provider"
)

// isoReq builds a minimal request carrying just the isolation tuple + a raw body.
func isoReq(tenant, prov, model string, body []byte) *provider.CanonicalRequest {
	return &provider.CanonicalRequest{
		Tenant:   tenant,
		Provider: provider.Provider(prov),
		Model:    model,
		Raw:      body,
	}
}

// FuzzExactKeyIsolation hammers the CARDINAL invariant at the coalescing-key layer:
// the length-prefixed (tenant, provider, model) salt must be INJECTIVE, so two
// requests with the SAME body but a DIFFERENT isolation tuple can never collide onto
// one ExactKey (which would let one tenant's in-flight upstream call be shared with —
// and its credentialed response served to — another tenant or model). It throws
// adversarial bytes (colons, leading digits that mimic a length prefix, empty
// fields, unicode) at the key builder trying to manufacture a collision.
func FuzzExactKeyIsolation(f *testing.F) {
	f.Add("alice", "openai-chat", "gpt-4o", "bob", "openai-chat", "gpt-4o", []byte(`{"m":"x"}`))
	f.Add("", "", "", "", "", "", []byte(``))
	// adversarial: a length-prefix-mimicking split — t="1",p="x" vs t="",p="1x" etc.
	f.Add("1", "x", "m", "", "1x", "m", []byte(`{}`))
	f.Add("a:b", "openai-chat", "m", "a", "b:openai-chat", "m", []byte(`{}`))
	f.Add("5:alice", "p", "m", "alice", "p", "m", []byte(`{}`))

	f.Fuzz(func(t *testing.T, t1, p1, m1, t2, p2, m2 string, body []byte) {
		k1, e1 := ExactKey(isoReq(t1, p1, m1, body))
		k2, e2 := ExactKey(isoReq(t2, p2, m2, body))
		if e1 != nil || e2 != nil {
			return // non-keyable body; both paths are deterministic, nothing to compare
		}
		// Determinism: same inputs => same key (callers rely on this for keys).
		if k1b, _ := ExactKey(isoReq(t1, p1, m1, body)); k1b != k1 {
			t.Fatalf("ExactKey not deterministic: %q vs %q", k1, k1b)
		}
		sameTuple := t1 == t2 && p1 == p2 && m1 == m2
		switch {
		case sameTuple && k1 != k2:
			t.Fatalf("same (tenant,provider,model)+body produced different keys: %q vs %q", k1, k2)
		case !sameTuple && k1 == k2:
			t.Fatalf("ISOLATION COLLISION: distinct tuple (%q,%q,%q) vs (%q,%q,%q) + same body collided to %q",
				t1, p1, m1, t2, p2, m2, k1)
		}
		// The cardinal sub-case, called out explicitly: a different TENANT (same body)
		// must never share a coalescing key, regardless of provider/model.
		if t1 != t2 && k1 == k2 {
			t.Fatalf("TENANT ISOLATION BREACH: tenants %q vs %q collided to key %q", t1, t2, k1)
		}
	})
}
