package classifier

import (
	"testing"

	"agentcache/internal/cache"
	"agentcache/internal/provider"
)

// liveModes is a fully-populated mode registry used by tests that care about the
// mode being propagated rather than defaulted.
func liveModes() *cache.Modes {
	return cache.NewModes(map[cache.Name]cache.Mode{
		cache.PathTool:     cache.ModeLive,
		cache.PathSemantic: cache.ModeShadow,
	})
}

// toolUseMsg builds a minimal assistant message containing a tool_use block.
func toolUseMsg() provider.Message {
	return provider.Message{
		Role: provider.RoleAssistant,
		Content: []provider.Block{
			{Kind: provider.BlockToolUse, ToolID: "call_1", ToolName: "get_weather"},
		},
	}
}

// toolResultMsg builds a minimal user/tool message containing a tool_result block.
func toolResultMsg() provider.Message {
	return provider.Message{
		Role: provider.RoleTool,
		Content: []provider.Block{
			{Kind: provider.BlockToolResult, ToolID: "call_1", Content: "sunny"},
		},
	}
}

// textMsg builds a plain text message for the given role.
func textMsg(role provider.Role, text string) provider.Message {
	return provider.Message{
		Role:    role,
		Content: []provider.Block{{Kind: provider.BlockText, Text: text}},
	}
}

// sampleTool is a non-empty tool declaration.
func sampleTool() provider.Tool {
	return provider.Tool{Name: "get_weather", Description: "look up weather"}
}

// TestClassify_ToolPath covers the primary tool-path branch: the request both
// declares tools and ends with a tool-bearing message. It also asserts the
// configured mode is propagated.
func TestClassify_ToolPath(t *testing.T) {
	cases := []struct {
		name    string
		trailer provider.Message
	}{
		{name: "trailing tool_result", trailer: toolResultMsg()},
		{name: "trailing tool_use", trailer: toolUseMsg()},
	}

	c := New(liveModes())

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := &provider.CanonicalRequest{
				Provider: provider.OpenAIChat,
				Model:    "gpt-x",
				Tools:    []provider.Tool{sampleTool()},
				Messages: []provider.Message{
					textMsg(provider.RoleUser, "what's the weather?"),
					toolUseMsg(),
					tc.trailer,
				},
			}

			got := c.Classify(req)
			if got.Path != cache.PathTool {
				t.Errorf("Path = %q, want %q", got.Path, cache.PathTool)
			}
			if got.Mode != cache.ModeLive {
				t.Errorf("Mode = %q, want %q", got.Mode, cache.ModeLive)
			}
			if got.Key != "" {
				t.Errorf("Key = %q, want empty", got.Key)
			}
		})
	}
}

// TestClassify_SemanticPath_PlainChat covers a plain text conversation with no
// tools: it must route to the semantic path with the semantic mode.
func TestClassify_SemanticPath_PlainChat(t *testing.T) {
	c := New(liveModes())

	req := &provider.CanonicalRequest{
		Provider: provider.Anthropic,
		Model:    "claude-x",
		Messages: []provider.Message{
			textMsg(provider.RoleUser, "hello"),
			textMsg(provider.RoleAssistant, "hi there"),
			textMsg(provider.RoleUser, "tell me a joke"),
		},
	}

	got := c.Classify(req)
	if got.Path != cache.PathSemantic {
		t.Errorf("Path = %q, want %q", got.Path, cache.PathSemantic)
	}
	if got.Mode != cache.ModeShadow {
		t.Errorf("Mode = %q, want %q", got.Mode, cache.ModeShadow)
	}
	if got.Key != "" {
		t.Errorf("Key = %q, want empty", got.Key)
	}
}

// TestClassify_SemanticPath_ToolsButNoRecentToolUse verifies that declaring
// tools is not sufficient: without a trailing tool-bearing message the request
// falls through to the semantic path.
func TestClassify_SemanticPath_ToolsButNoRecentToolUse(t *testing.T) {
	c := New(liveModes())

	req := &provider.CanonicalRequest{
		Provider: provider.OpenAIChat,
		Model:    "gpt-x",
		Tools:    []provider.Tool{sampleTool()},
		Messages: []provider.Message{
			toolUseMsg(),                           // earlier tool activity...
			textMsg(provider.RoleUser, "and now?"), // ...but the LAST message is plain text
		},
	}

	got := c.Classify(req)
	if got.Path != cache.PathSemantic {
		t.Errorf("Path = %q, want %q (tools alone must not select the tool path)", got.Path, cache.PathSemantic)
	}
}

// TestClassify_SemanticPath_RecentToolUseButNoTools verifies the symmetric case:
// a trailing tool block with no declared tools also falls through to semantic.
func TestClassify_SemanticPath_RecentToolUseButNoTools(t *testing.T) {
	c := New(liveModes())

	req := &provider.CanonicalRequest{
		Provider: provider.Anthropic,
		Model:    "claude-x",
		// No Tools declared.
		Messages: []provider.Message{
			textMsg(provider.RoleUser, "go"),
			toolResultMsg(),
		},
	}

	got := c.Classify(req)
	if got.Path != cache.PathSemantic {
		t.Errorf("Path = %q, want %q (recent tool use alone must not select the tool path)", got.Path, cache.PathSemantic)
	}
}

// TestClassify_TrailingSystemIgnored confirms that a trailing system message is
// skipped when locating the "last non-system message": the tool-bearing message
// just before it is what counts, so the tool path is selected.
func TestClassify_TrailingSystemIgnored(t *testing.T) {
	c := New(liveModes())

	req := &provider.CanonicalRequest{
		Provider: provider.OpenAIChat,
		Model:    "gpt-x",
		Tools:    []provider.Tool{sampleTool()},
		Messages: []provider.Message{
			textMsg(provider.RoleUser, "weather?"),
			toolResultMsg(),                              // last non-system message
			textMsg(provider.RoleSystem, "stay concise"), // trailing system, must be skipped
		},
	}

	got := c.Classify(req)
	if got.Path != cache.PathTool {
		t.Errorf("Path = %q, want %q (trailing system message must be skipped)", got.Path, cache.PathTool)
	}
}

// TestClassify_ModeMapRespected exercises the mode lookup across both paths with
// distinct configured modes.
func TestClassify_ModeMapRespected(t *testing.T) {
	modes := map[cache.Name]cache.Mode{
		cache.PathTool:     cache.ModeShadow,
		cache.PathSemantic: cache.ModeLive,
	}
	c := New(cache.NewModes(modes))

	toolReq := &provider.CanonicalRequest{
		Tools:    []provider.Tool{sampleTool()},
		Messages: []provider.Message{toolResultMsg()},
	}
	if got := c.Classify(toolReq); got.Mode != cache.ModeShadow {
		t.Errorf("tool path Mode = %q, want %q", got.Mode, cache.ModeShadow)
	}

	semReq := &provider.CanonicalRequest{
		Messages: []provider.Message{textMsg(provider.RoleUser, "hi")},
	}
	if got := c.Classify(semReq); got.Mode != cache.ModeLive {
		t.Errorf("semantic path Mode = %q, want %q", got.Mode, cache.ModeLive)
	}
}

// TestClassify_EmptyModesDefaultsToOff verifies that a path missing from the
// mode map yields cache.ModeOff. Both an empty map and a nil map are covered.
func TestClassify_EmptyModesDefaultsToOff(t *testing.T) {
	maps := []struct {
		name  string
		modes map[cache.Name]cache.Mode
	}{
		{name: "empty map", modes: map[cache.Name]cache.Mode{}},
		{name: "nil map", modes: nil},
		{name: "partial map missing chosen path", modes: map[cache.Name]cache.Mode{cache.PathPrefix: cache.ModeLive}},
	}

	for _, m := range maps {
		t.Run(m.name, func(t *testing.T) {
			c := New(cache.NewModes(m.modes))

			toolReq := &provider.CanonicalRequest{
				Tools:    []provider.Tool{sampleTool()},
				Messages: []provider.Message{toolUseMsg()},
			}
			if got := c.Classify(toolReq); got.Mode != cache.ModeOff {
				t.Errorf("tool path Mode = %q, want %q", got.Mode, cache.ModeOff)
			}

			semReq := &provider.CanonicalRequest{
				Messages: []provider.Message{textMsg(provider.RoleUser, "hi")},
			}
			if got := c.Classify(semReq); got.Mode != cache.ModeOff {
				t.Errorf("semantic path Mode = %q, want %q", got.Mode, cache.ModeOff)
			}
		})
	}
}

// TestClassify_NoMessages confirms an empty (or message-less) request defaults
// to the semantic path: there is no trailing tool-bearing message.
func TestClassify_NoMessages(t *testing.T) {
	c := New(liveModes())

	req := &provider.CanonicalRequest{
		Tools: []provider.Tool{sampleTool()}, // tools present, but no messages at all
	}
	if got := c.Classify(req); got.Path != cache.PathSemantic {
		t.Errorf("Path = %q, want %q", got.Path, cache.PathSemantic)
	}
}

// TestClassify_AllSystemMessages confirms a conversation consisting solely of
// system messages routes to the semantic path (no non-system trailing message).
func TestClassify_AllSystemMessages(t *testing.T) {
	c := New(liveModes())

	req := &provider.CanonicalRequest{
		Tools: []provider.Tool{sampleTool()},
		Messages: []provider.Message{
			textMsg(provider.RoleSystem, "rule one"),
			textMsg(provider.RoleSystem, "rule two"),
		},
	}
	if got := c.Classify(req); got.Path != cache.PathSemantic {
		t.Errorf("Path = %q, want %q", got.Path, cache.PathSemantic)
	}
}
