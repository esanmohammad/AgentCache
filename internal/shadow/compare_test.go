package shadow

import (
	"encoding/json"
	"testing"

	"agentcache/internal/provider"
)

// cmpC is the comparator under test. A single shared value is safe because
// CanonicalComparator is stateless.
var cmpC = CanonicalComparator{}

// cmpText builds an assistant text block.
func cmpText(s string) provider.Block {
	return provider.Block{Kind: provider.BlockText, Text: s}
}

// cmpReason builds a reasoning block, which Match must ignore entirely.
func cmpReason(s string) provider.Block {
	return provider.Block{Kind: provider.BlockReasoning, Text: s}
}

// cmpTool builds a tool_use block with a given name, id and raw JSON input.
func cmpTool(name, id, input string) provider.Block {
	return provider.Block{
		Kind:     provider.BlockToolUse,
		ToolName: name,
		ToolID:   id,
		Input:    json.RawMessage(input),
	}
}

// cmpResult builds a tool_result block.
func cmpResult(content string, isErr bool) provider.Block {
	return provider.Block{Kind: provider.BlockToolResult, Content: content, IsError: isErr}
}

// cmpResp builds a CanonicalResponse from a stop reason and blocks.
func cmpResp(stop string, blocks ...provider.Block) *provider.CanonicalResponse {
	return &provider.CanonicalResponse{StopReason: stop, Content: blocks}
}

func TestMatchIdenticalResponses(t *testing.T) {
	a := cmpResp("stop", cmpText("Hello there"), cmpTool("search", "id1", `{"q":"go"}`))
	b := cmpResp("stop", cmpText("Hello there"), cmpTool("search", "id1", `{"q":"go"}`))
	if !cmpC.Match(a, b) {
		t.Fatal("identical responses should match")
	}
}

func TestMatchIgnoresReasoningBlocks(t *testing.T) {
	// real upstream exposed a reasoning trace; cached did not. The answer is
	// identical, so it must still match (Pattern 4).
	cached := cmpResp("stop", cmpText("The answer is 42"))
	real := cmpResp("stop", cmpReason("let me think step by step..."), cmpText("The answer is 42"))
	if !cmpC.Match(cached, real) {
		t.Fatal("reasoning-only difference should match")
	}
	// Reasoning text itself must never affect the result either.
	a := cmpResp("stop", cmpReason("path A"), cmpText("done"))
	b := cmpResp("stop", cmpReason("a totally different chain of thought"), cmpText("done"))
	if !cmpC.Match(a, b) {
		t.Fatal("differing reasoning text should still match")
	}
}

func TestMatchDifferentAssistantText(t *testing.T) {
	a := cmpResp("stop", cmpText("The capital is Paris"))
	b := cmpResp("stop", cmpText("The capital is London"))
	if cmpC.Match(a, b) {
		t.Fatal("meaningfully different text must not match")
	}
}

func TestMatchToolInputKeyOrder(t *testing.T) {
	// Same arguments, reordered keys plus whitespace: JCS must make these equal.
	a := cmpResp("tool_use", cmpTool("lookup", "x", `{"a":1,"b":2}`))
	b := cmpResp("tool_use", cmpTool("lookup", "y", `{ "b": 2, "a": 1 }`))
	if !cmpC.Match(a, b) {
		t.Fatal("reordered JSON keys in tool input should match via jcs")
	}
}

func TestMatchToolInputValueChanged(t *testing.T) {
	a := cmpResp("tool_use", cmpTool("lookup", "x", `{"a":1}`))
	b := cmpResp("tool_use", cmpTool("lookup", "x", `{"a":2}`))
	if cmpC.Match(a, b) {
		t.Fatal("changed tool input value must not match")
	}
}

func TestMatchToolDifferentName(t *testing.T) {
	a := cmpResp("tool_use", cmpTool("search", "x", `{"q":"a"}`))
	b := cmpResp("tool_use", cmpTool("lookup", "x", `{"q":"a"}`))
	if cmpC.Match(a, b) {
		t.Fatal("different tool name must not match")
	}
}

func TestMatchToolInputMalformedFallsBackToBytes(t *testing.T) {
	// Non-JSON inputs cannot be canonicalized; the comparator must fall back to
	// raw byte equality rather than erroring or falsely matching.
	equal := cmpC.Match(
		cmpResp("tool_use", cmpTool("t", "x", `not json`)),
		cmpResp("tool_use", cmpTool("t", "y", `not json`)),
	)
	if !equal {
		t.Fatal("identical non-JSON inputs should match via byte fallback")
	}
	diff := cmpC.Match(
		cmpResp("tool_use", cmpTool("t", "x", `not json`)),
		cmpResp("tool_use", cmpTool("t", "y", `other junk`)),
	)
	if diff {
		t.Fatal("differing non-JSON inputs must not match")
	}
}

func TestMatchIgnoresNonSemanticFields(t *testing.T) {
	cached := &provider.CanonicalResponse{
		Model:        "gpt-4o",
		StopReason:   "tool_use",
		Content:      []provider.Block{cmpTool("search", "call_aaa", `{"q":"x"}`)},
		Usage:        provider.Usage{InputTokens: 10, OutputTokens: 5},
		Raw:          []byte(`{"raw":"A"}`),
		StreamChunks: [][]byte{[]byte("chunk-a")},
		CreatedUnix:  111,
	}
	real := &provider.CanonicalResponse{
		Model:        "gpt-4o-2026-05-01", // different echoed model
		StopReason:   "tool_use",
		Content:      []provider.Block{cmpTool("search", "call_zzz", `{"q":"x"}`)}, // different ToolID
		Usage:        provider.Usage{InputTokens: 999, OutputTokens: 42},           // different usage
		Raw:          []byte(`{"raw":"B-different"}`),                              // different raw
		StreamChunks: [][]byte{[]byte("chunk-b-different")},
		CreatedUnix:  222, // different timestamp
	}
	if !cmpC.Match(cached, real) {
		t.Fatal("responses differing only in usage/model/created/raw/toolID must match")
	}
}

func TestMatchDifferentStopReason(t *testing.T) {
	a := cmpResp("stop", cmpText("done"))
	b := cmpResp("length", cmpText("done"))
	if cmpC.Match(a, b) {
		t.Fatal("different stop reason must not match")
	}
}

func TestMatchDifferentBlockCount(t *testing.T) {
	// b has an extra (non-reasoning) block, so the answer structure differs.
	a := cmpResp("stop", cmpText("part one"))
	b := cmpResp("stop", cmpText("part one"), cmpText("part two"))
	if cmpC.Match(a, b) {
		t.Fatal("differing non-reasoning block count must not match")
	}
	// Adding a reasoning block does NOT change the count that matters.
	c := cmpResp("stop", cmpReason("thinking"), cmpText("part one"))
	if !cmpC.Match(a, c) {
		t.Fatal("a trailing/leading reasoning block must not affect the count")
	}
}

func TestMatchNilHandling(t *testing.T) {
	if !cmpC.Match(nil, nil) {
		t.Fatal("nil/nil should match")
	}
	present := cmpResp("stop", cmpText("hi"))
	if cmpC.Match(nil, present) {
		t.Fatal("nil/non-nil must not match")
	}
	if cmpC.Match(present, nil) {
		t.Fatal("non-nil/nil must not match")
	}
}

func TestMatchWhitespaceOnlyTextDifference(t *testing.T) {
	a := cmpResp("stop", cmpText("hello   world\n"))
	b := cmpResp("stop", cmpText("hello world"))
	if !cmpC.Match(a, b) {
		t.Fatal("whitespace-only text difference should match")
	}
}

func TestMatchToolResultContentAndError(t *testing.T) {
	// Same content with collapsed whitespace and same error flag -> match.
	if !cmpC.Match(
		cmpResp("stop", cmpResult("ok  result\n", false)),
		cmpResp("stop", cmpResult("ok result", false)),
	) {
		t.Fatal("tool_result with whitespace-only content drift should match")
	}
	// Differing error flag -> no match.
	if cmpC.Match(
		cmpResp("stop", cmpResult("boom", true)),
		cmpResp("stop", cmpResult("boom", false)),
	) {
		t.Fatal("tool_result with differing IsError must not match")
	}
	// Differing content -> no match.
	if cmpC.Match(
		cmpResp("stop", cmpResult("result one", false)),
		cmpResp("stop", cmpResult("result two", false)),
	) {
		t.Fatal("tool_result with differing content must not match")
	}
}
