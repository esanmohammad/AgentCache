package shadow

import (
	"io"
	"log/slog"
	"testing"

	"agentcache/internal/cache"
	"agentcache/internal/provider"
)

// Pattern 5 (tool-selection caching) ships LIVE and serves a tool DECISION, yet
// had no test file — the riskiest, least-tested lane (M22.7). These tests cover
// its two load-bearing safety guarantees: (1) the recognizer that gates metering,
// (2) the learned-threshold "wrong-tool-below-threshold-never-served" property,
// and (3) drift auto-demote of a diverging live tool-selection route.

func toolSelReq(blocks ...provider.Block) *provider.CanonicalRequest {
	msgs := []provider.Message{}
	if len(blocks) > 0 {
		msgs = append(msgs, provider.Message{Role: provider.RoleUser, Content: blocks})
	}
	return &provider.CanonicalRequest{
		Provider: provider.OpenAIChat, Model: "gpt-4o", Tenant: "acme",
		Tools:    []provider.Tool{{Name: "lookup"}},
		Messages: msgs,
	}
}

// TestIsToolSelection: a request offering tools whose latest turn is a plain goal
// is a selection point; one whose latest turn is a tool_use/tool_result is mid
// tool-loop (not a selection); no tools is never a selection.
func TestIsToolSelection(t *testing.T) {
	if !IsToolSelection(toolSelReq(provider.Block{Kind: provider.BlockText, Text: "find the weather"})) {
		t.Error("tools + a plain goal turn must be a selection point")
	}
	if !IsToolSelection(toolSelReq()) {
		t.Error("tools available with no conversational turn yet must be a selection point")
	}
	if IsToolSelection(toolSelReq(provider.Block{Kind: provider.BlockToolUse, Input: []byte(`{}`)})) {
		t.Error("a trailing tool_use means mid tool-loop, NOT a selection point")
	}
	if IsToolSelection(toolSelReq(provider.Block{Kind: provider.BlockToolResult, Content: "18C"})) {
		t.Error("a trailing tool_result means mid tool-loop, NOT a selection point")
	}
	noTools := &provider.CanonicalRequest{Provider: provider.OpenAIChat, Model: "gpt-4o"}
	if IsToolSelection(noTools) {
		t.Error("no tools => never a selection point")
	}
	if IsToolSelection(nil) {
		t.Error("nil request => not a selection point")
	}
}

// TestPattern5WrongToolBelowThresholdNeverServed: the learned threshold calibrated
// from shadow evidence sits ABOVE a merely-vaguely-similar goal's similarity, so
// a wrong-tool decision below the bar is never served. We feed the engine
// high-similarity MATCHING decisions and low-similarity MISMATCHING ones; the
// learner must pick a cutoff that EXCLUDES the low-similarity (wrong) region.
func TestPattern5WrongToolBelowThresholdNeverServed(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	eng := NewEngine(Config{TargetMatchRate: 0.995, MinSupport: 50, Window: 1000}, cache.NewModes(nil), nil, log)

	route := Route{Path: cache.PathSemantic, Provider: "openai", Model: "gpt-4o", Tenant: "acme"}
	same := &provider.CanonicalResponse{Content: []provider.Block{{Kind: provider.BlockText, Text: "call lookup"}}}
	diff := &provider.CanonicalResponse{Content: []provider.Block{{Kind: provider.BlockText, Text: "call delete"}}}

	// Before enough evidence, the route has no learned threshold (the path falls
	// back to its static gate).
	if _, ok := eng.ThresholdForReq(reqFor(route)); ok {
		t.Fatal("no learned threshold should exist before MinSupport evidence")
	}

	// 60 correct decisions at high similarity (>= MinSupport so the high-cutoff set
	// has enough support to qualify) and 20 wrong decisions at low similarity.
	for i := 0; i < 60; i++ {
		eng.RecordDivergence(route, "h", same, 0.97, true, same, 0) // match
	}
	for i := 0; i < 20; i++ {
		eng.RecordDivergence(route, "h", diff, 0.80, true, same, 0) // mismatch (wrong tool)
	}

	thr, ok := eng.ThresholdForReq(reqFor(route))
	if !ok {
		t.Fatal("a learned threshold should exist after MinSupport evidence")
	}
	// The learner must exclude the low-similarity wrong region: the bar sits above
	// 0.80, so a vaguely-similar goal (sim 0.80) is never served the wrong tool.
	if thr <= 0.80 {
		t.Errorf("learned threshold %.3f must exceed the wrong-tool region (0.80) — wrong tool would be served", thr)
	}
}

// TestPattern5DriftAutoDemote: a LIVE tool-selection (semantic) route whose served
// decisions diverge from upstream is auto-demoted to shadow, so a drifting lane
// stops serving wrong tools.
func TestPattern5DriftAutoDemote(t *testing.T) {
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	eng := NewEngine(Config{DriftBar: 0.98, MinSupport: 5, Window: 100}, modes, nil, log)

	route := Route{Path: cache.PathSemantic, Provider: "openai", Model: "gpt-4o", Tenant: "acme"}
	served := &provider.CanonicalResponse{Content: []provider.Block{{Kind: provider.BlockText, Text: "call lookup"}}}
	real := &provider.CanonicalResponse{Content: []provider.Block{{Kind: provider.BlockText, Text: "call delete"}}}

	if modes.Mode(cache.PathSemantic, "openai", "acme") != cache.ModeLive {
		t.Fatal("precondition: route should start live")
	}
	for i := 0; i < 8; i++ {
		eng.ObserveLiveSample(route, "h", served, 1.0, real, 0)
	}
	if got := modes.Mode(cache.PathSemantic, "openai", "acme"); got != cache.ModeShadow {
		t.Errorf("a drifting live tool-selection route must auto-demote to shadow, got %q", got)
	}
}

func reqFor(r Route) *provider.CanonicalRequest {
	return &provider.CanonicalRequest{Provider: provider.Provider(r.Provider), Model: r.Model, Tenant: r.Tenant}
}
