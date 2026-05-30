package validity

import (
	"testing"

	"agentcache/internal/provider"
)

func text(s string) []provider.Block { return []provider.Block{{Kind: provider.BlockText, Text: s}} }
func toolUse() []provider.Block {
	return []provider.Block{{Kind: provider.BlockToolUse, ToolName: "f"}}
}
func resp(blocks []provider.Block, stop string, raw string) *provider.CanonicalResponse {
	return &provider.CanonicalResponse{Content: blocks, StopReason: stop, Raw: []byte(raw)}
}

func TestGateCacheable(t *testing.T) {
	all := New(true, true, true, true)
	tests := []struct {
		name    string
		gate    *Gate
		resp    *provider.CanonicalResponse
		wantOK  bool
		wantWhy string
	}{
		{"normal answer caches", all, resp(text("hello there"), "stop", `{"choices":[{"finish_reason":"stop"}]}`), true, ""},
		{"empty content", all, resp(nil, "stop", `{}`), false, "empty_content"},
		{"whitespace-only text", all, resp(text("   \n  "), "stop", `{}`), false, "empty_content"},
		{"tool_use only is content", all, resp(toolUse(), "tool_use", `{}`), true, ""},
		{"truncated", all, resp(text("partial"), "length", `{}`), false, "truncated"},
		{"safety refusal", all, resp(text("I can't help"), "safety", `{}`), false, "safety"},
		{"soft error object", all, resp(text("x"), "stop", `{"error":{"message":"rate limited"}}`), false, "soft_error"},
		{"soft error string", all, resp(text("x"), "stop", `{"error":"bad"}`), false, "soft_error"},
		{"prompt_feedback block", all, resp(text("x"), "stop", `{"promptFeedback":{"blockReason":"SAFETY"}}`), false, "soft_error"},
		{"legit text containing the word error caches", all, resp(text("to handle the error, retry"), "stop", `{"choices":[{"message":{"content":"to handle the error, retry"}}]}`), true, ""},
		{"all flags off admits everything", New(false, false, false, false), resp(nil, "length", `{"error":{}}`), true, ""},
		{"nil response", all, nil, false, "nil"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ok, why := tt.gate.Cacheable(tt.resp)
			if ok != tt.wantOK || why != tt.wantWhy {
				t.Errorf("Cacheable = (%v, %q), want (%v, %q)", ok, why, tt.wantOK, tt.wantWhy)
			}
		})
	}
}
