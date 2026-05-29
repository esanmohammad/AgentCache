package shadow

import (
	"encoding/json"
	"testing"

	"agentcache/internal/cache/keying"
	"agentcache/internal/provider"
)

// p4Req builds a canonical request whose assistant turn optionally carries a
// reasoning block with the given (variable) thinking text. Everything else is
// held constant so the only difference between two requests is the reasoning.
func p4Req(thinking string) *provider.CanonicalRequest {
	assistant := []provider.Block{}
	if thinking != "" {
		assistant = append(assistant, provider.Block{Kind: provider.BlockReasoning, Text: thinking})
	}
	assistant = append(assistant, provider.Block{Kind: provider.BlockText, Text: "the capital is Paris"})
	return &provider.CanonicalRequest{
		Provider: provider.Anthropic,
		Model:    "claude-opus-4-8",
		Tenant:   "t1",
		System:   []provider.Block{{Kind: provider.BlockText, Text: "be concise"}},
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: "capital of France?"}}},
			{Role: provider.RoleAssistant, Content: assistant},
		},
	}
}

// TestPattern4ReasoningOnlyDiffStillMatches is the M7 P4 acceptance: two requests
// that differ ONLY in their reasoning content must produce the same keying
// canonical hash (so the lane treats them as the same request) — reasoning is
// stripped from the key, while the full request is preserved for replay.
func TestPattern4ReasoningOnlyDiffStillMatches(t *testing.T) {
	a := p4Req("Let me think step by step about European capitals...")
	b := p4Req("Actually, France's capital — recalling geography — is Paris.")
	none := p4Req("")

	ha, err := keying.CanonicalHash(a)
	if err != nil {
		t.Fatal(err)
	}
	hb, err := keying.CanonicalHash(b)
	if err != nil {
		t.Fatal(err)
	}
	hn, err := keying.CanonicalHash(none)
	if err != nil {
		t.Fatal(err)
	}
	if ha != hb {
		t.Fatalf("reasoning-only diff changed the canonical hash:\n a=%s\n b=%s", ha, hb)
	}
	if ha != hn {
		t.Fatalf("presence of a reasoning block changed the canonical hash vs none:\n with=%s\n none=%s", ha, hn)
	}

	// A genuine answer difference MUST change the hash (the normalization is not
	// over-broad).
	c := p4Req("")
	c.Messages[1].Content[len(c.Messages[1].Content)-1].Text = "the capital is Lyon"
	hc, err := keying.CanonicalHash(c)
	if err != nil {
		t.Fatal(err)
	}
	if hc == ha {
		t.Fatalf("a real answer-text change did not change the hash (normalization too aggressive)")
	}
}

// TestStripReasoningRemovesAndPreserves verifies StripReasoning drops reasoning
// blocks from System and messages, leaves other blocks and value fields intact,
// and never mutates the input.
func TestStripReasoningRemovesAndPreserves(t *testing.T) {
	req := &provider.CanonicalRequest{
		Provider: provider.OpenAIChat,
		Model:    "gpt-4o",
		Tenant:   "t1",
		Raw:      json.RawMessage(`{"x":1}`),
		System: []provider.Block{
			{Kind: provider.BlockReasoning, Text: "sys reasoning"},
			{Kind: provider.BlockText, Text: "system prompt"},
		},
		Messages: []provider.Message{
			{Role: provider.RoleAssistant, Content: []provider.Block{
				{Kind: provider.BlockReasoning, Text: "scratch"},
				{Kind: provider.BlockToolUse, ToolName: "f", Input: json.RawMessage(`{"a":1}`)},
			}},
		},
	}
	out := StripReasoning(req)

	if len(out.System) != 1 || out.System[0].Kind != provider.BlockText {
		t.Fatalf("system reasoning not stripped: %+v", out.System)
	}
	if len(out.Messages[0].Content) != 1 || out.Messages[0].Content[0].Kind != provider.BlockToolUse {
		t.Fatalf("message reasoning not stripped: %+v", out.Messages[0].Content)
	}
	if out.Model != "gpt-4o" || out.Tenant != "t1" || string(out.Raw) != `{"x":1}` {
		t.Fatalf("value fields not preserved: %+v", out)
	}
	// Input untouched: original still has both blocks.
	if len(req.System) != 2 || len(req.Messages[0].Content) != 2 {
		t.Fatalf("StripReasoning mutated its input")
	}

	// nil-safe.
	if StripReasoning(nil) != nil {
		t.Fatalf("StripReasoning(nil) should be nil")
	}
}
