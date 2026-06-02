package semantic

import (
	"testing"

	"agentcache/internal/provider"
)

// nsReq builds a request carrying the namespace tuple (tenant, provider, model) plus
// an optional single tool (to exercise the tool-set component of nsKey).
func nsReq(tenant, prov, model, toolName string) *provider.CanonicalRequest {
	r := &provider.CanonicalRequest{
		Tenant:   tenant,
		Provider: provider.Provider(prov),
		Model:    model,
	}
	if toolName != "" {
		r.Tools = []provider.Tool{{Name: toolName}}
	}
	return r
}

// FuzzNsKeyIsolation is the cardinal test at the semantic lane's structural boundary:
// each (tenant, provider, model, tool-set) gets its OWN vector + BM25 index keyed by
// nsKey, so a lookup can never even SEE another namespace's entries. That guarantee
// reduces to nsKey being INJECTIVE. This throws adversarial bytes (colons, digits
// that mimic the length prefix, empty fields, unicode) at distinct tuples trying to
// force two of them onto one namespace — which would let one tenant's cached vectors
// be retrieved for another. A collision here is the worst-case isolation breach.
func FuzzNsKeyIsolation(f *testing.F) {
	f.Add("alice", "openai-chat", "gpt-4o", "", "bob", "openai-chat", "gpt-4o", "")
	f.Add("", "", "", "", "", "", "", "")
	f.Add("1", "x", "m", "", "", "1x", "m", "")                         // prefix-mimicking split
	f.Add("a:b", "openai-chat", "m", "", "a", "b:openai-chat", "m", "") // colons
	f.Add("t", "p", "m", "search", "t", "p", "m", "")                   // same tuple, different tool-set
	f.Add("6:tenant", "p", "m", "", "tenant", "p", "m", "")

	f.Fuzz(func(t *testing.T, t1, p1, m1, tool1, t2, p2, m2, tool2 string) {
		k1 := nsKey(nsReq(t1, p1, m1, tool1))
		k2 := nsKey(nsReq(t2, p2, m2, tool2))
		if nsKey(nsReq(t1, p1, m1, tool1)) != k1 {
			t.Fatal("nsKey not deterministic")
		}
		// The tool-set enters nsKey via a hash, so compare tool SETS by their hash, not
		// the raw name: two distinct names yield distinct hashes (different namespaces).
		sameTuple := t1 == t2 && p1 == p2 && m1 == m2 && tool1 == tool2
		switch {
		case sameTuple && k1 != k2:
			t.Fatalf("identical namespace tuple produced different nsKeys: %q vs %q", k1, k2)
		case !sameTuple && k1 == k2:
			t.Fatalf("NAMESPACE ISOLATION COLLISION: (%q,%q,%q,tool=%q) vs (%q,%q,%q,tool=%q) -> %q",
				t1, p1, m1, tool1, t2, p2, m2, tool2, k1)
		}
		if t1 != t2 && k1 == k2 {
			t.Fatalf("TENANT ISOLATION BREACH in semantic namespace: %q vs %q -> %q", t1, t2, k1)
		}
	})
}
