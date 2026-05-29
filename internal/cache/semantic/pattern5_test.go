package semantic

import (
	"context"
	"encoding/json"
	"testing"

	"agentcache/internal/provider"
)

// toolReq is req() plus a declared tool set, so two otherwise-identical goals can
// be offered different tools.
func toolReq(tenant, model, text string, tools ...string) *provider.CanonicalRequest {
	r := req(tenant, model, text)
	for _, name := range tools {
		r.Tools = append(r.Tools, provider.Tool{Name: name, Schema: json.RawMessage(`{"type":"object"}`)})
	}
	return r
}

// TestPattern5_ToolSetIsolation is half of the M7 P5 acceptance ("wrong-tool ...
// never served"): the SAME goal offered a DIFFERENT tool set must not be served a
// decision cached for the original set — the tool-set hash puts it in a separate
// namespace, so a tool the caller cannot invoke can never be recommended.
func TestPattern5_ToolSetIsolation(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.9)
	goal := "find the cheapest flight to Paris next week"

	if err := p.Store(ctx, toolReq("t1", "gpt-4o", goal, "book_flight", "search_hotels"),
		resp("call book_flight")); err != nil {
		t.Fatal(err)
	}

	// Same goal + same tool set -> hit.
	if _, hit, _ := p.Lookup(ctx, toolReq("t1", "gpt-4o", goal, "book_flight", "search_hotels")); !hit {
		t.Fatalf("identical goal+toolset should hit")
	}
	// Tool order must not matter (set semantics).
	if _, hit, _ := p.Lookup(ctx, toolReq("t1", "gpt-4o", goal, "search_hotels", "book_flight")); !hit {
		t.Fatalf("tool order must not affect the namespace")
	}
	// Same goal, DIFFERENT tool set -> different namespace -> miss (no wrong-tool).
	if r, hit, _ := p.Lookup(ctx, toolReq("t1", "gpt-4o", goal, "book_train")); hit {
		t.Fatalf("different tool set leaked a cached decision: %+v", r)
	}
	// A superset is also a different set -> miss.
	if _, hit, _ := p.Lookup(ctx, toolReq("t1", "gpt-4o", goal, "book_flight", "search_hotels", "book_train")); hit {
		t.Fatalf("differing (superset) tool set must not hit")
	}
}

// TestPattern5_LearnedThresholdGate is the other half: serving is gated by the
// threshold supplied by the ThresholdFunc (the learned threshold in production),
// which overrides the static threshold and, when it cannot be derived, falls back
// to it. A candidate below the effective threshold is never served.
func TestPattern5_LearnedThresholdGate(t *testing.T) {
	ctx := context.Background()
	p := newPath(0.5) // permissive static threshold
	goal := "summarize the quarterly earnings report"
	if err := p.Store(ctx, toolReq("t1", "gpt-4o", goal, "summarize"), resp("decision")); err != nil {
		t.Fatal(err)
	}
	q := func() *provider.CanonicalRequest { return toolReq("t1", "gpt-4o", goal, "summarize") }

	// Baseline: identical goal (cosine 1.0) hits under the static threshold.
	if _, hit, _ := p.Lookup(ctx, q()); !hit {
		t.Fatalf("identical goal should hit at static threshold 0.5")
	}

	// Learned threshold above any achievable cosine -> even an identical goal is
	// withheld. Proves the learned threshold is consulted and gates serving.
	p.SetThresholdFunc(func(*provider.CanonicalRequest) (float64, bool) { return 2.0, true })
	if _, hit, _ := p.Lookup(ctx, q()); hit {
		t.Fatalf("candidate below learned threshold was served")
	}

	// ThresholdFunc declines (ok=false) -> fall back to the static threshold ->
	// identical goal hits again.
	p.SetThresholdFunc(func(*provider.CanonicalRequest) (float64, bool) { return 0, false })
	if _, hit, _ := p.Lookup(ctx, q()); !hit {
		t.Fatalf("with no learned threshold, static threshold should serve the hit")
	}
}
