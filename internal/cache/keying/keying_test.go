package keying

import (
	"encoding/json"
	"testing"

	"agentcache/internal/provider"
)

func ksReq(tools ...provider.Tool) *provider.CanonicalRequest {
	return &provider.CanonicalRequest{Provider: provider.OpenAIChat, Model: "gpt-4o", Tools: tools}
}

// TestToolSetHash_OrderIndependentAndSetSensitive verifies the Pattern 5 tool-set
// fingerprint: order-independent, schema-canonicalized, and distinct for distinct
// sets (so the semantic namespace cannot collide two different tool offerings).
func TestToolSetHash_OrderIndependentAndSetSensitive(t *testing.T) {
	a := provider.Tool{Name: "alpha", Schema: json.RawMessage(`{"type":"object","properties":{"x":{"type":"string"}}}`)}
	b := provider.Tool{Name: "beta", Schema: json.RawMessage(`{"type":"object"}`)}
	// Same schema, different JSON key order / whitespace -> must canonicalize equal.
	aReordered := provider.Tool{Name: "alpha", Schema: json.RawMessage(`{ "properties": { "x": {"type":"string"} }, "type": "object" }`)}

	h1 := ToolSetHash(ksReq(a, b))
	h2 := ToolSetHash(ksReq(b, a)) // reversed order
	if h1 != h2 {
		t.Fatalf("tool order changed the hash: %s vs %s", h1, h2)
	}
	h3 := ToolSetHash(ksReq(aReordered, b))
	if h1 != h3 {
		t.Fatalf("schema key-order changed the hash (JCS not applied): %s vs %s", h1, h3)
	}

	// Different set -> different hash.
	if ToolSetHash(ksReq(a)) == h1 {
		t.Fatalf("a strict subset hashed equal to the full set")
	}
	c := provider.Tool{Name: "gamma"}
	if ToolSetHash(ksReq(a, c)) == h1 {
		t.Fatalf("a different tool set hashed equal")
	}
}

// TestExactKey_IsolatesByTenantAndModel verifies the coalescing key salts the
// body hash with tenant and model, so two tenants (or two URL-path models) with
// identical bodies never collide into one in-flight upstream call.
func TestExactKey_IsolatesByTenantAndModel(t *testing.T) {
	base := func() *provider.CanonicalRequest {
		return &provider.CanonicalRequest{
			Provider: provider.Gemini, Model: "gemini-3-flash", Tenant: "t1",
			Raw: json.RawMessage(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`),
		}
	}
	k1, err := ExactKey(base())
	if err != nil {
		t.Fatal(err)
	}
	// Identical (tenant, provider, model, body) -> identical key (still coalesces).
	k1b, _ := ExactKey(base())
	if k1 != k1b {
		t.Fatalf("identical requests should share a coalescing key")
	}
	// Different tenant, same body -> different key (no cross-tenant flight).
	rt := base()
	rt.Tenant = "t2"
	if k2, _ := ExactKey(rt); k2 == k1 {
		t.Fatalf("different tenants must not share a coalescing key")
	}
	// Same body, different URL-path model (Gemini) -> different key.
	rm := base()
	rm.Model = "gemini-3-pro"
	if k3, _ := ExactKey(rm); k3 == k1 {
		t.Fatalf("different models must not share a coalescing key (body-only collision)")
	}
}

// TestToolSetHash_EmptyIsConstant verifies tool-less requests share one stable
// namespace.
func TestToolSetHash_EmptyIsConstant(t *testing.T) {
	h1 := ToolSetHash(ksReq())
	h2 := ToolSetHash(&provider.CanonicalRequest{Provider: provider.Anthropic, Model: "claude"})
	if h1 != h2 {
		t.Fatalf("empty tool set is not constant across requests: %s vs %s", h1, h2)
	}
	if h1 == "" {
		t.Fatalf("empty tool-set hash should be a fixed non-empty digest")
	}
}
