package provider

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestNewOpenAIChatUpstreamDefault(t *testing.T) {
	if got := NewOpenAIChat("").Upstream(); got != "https://api.openai.com" {
		t.Fatalf("empty upstream: got %q, want default", got)
	}
	if got := NewOpenAIChat("http://localhost:9000").Upstream(); got != "http://localhost:9000" {
		t.Fatalf("explicit upstream: got %q", got)
	}
}

func TestOpenAIChatNameAndRoutes(t *testing.T) {
	a := NewOpenAIChat("")
	if a.Name() != OpenAIChat {
		t.Fatalf("Name: got %q, want %q", a.Name(), OpenAIChat)
	}
	routes := a.Routes()
	if len(routes) != 1 {
		t.Fatalf("Routes: got %d, want 1", len(routes))
	}
	if routes[0].Method != "POST" || routes[0].Path != "/v1/chat/completions" {
		t.Fatalf("Routes: got %+v", routes[0])
	}
}

func TestParseRequest(t *testing.T) {
	body := []byte(`{
		"model": "gpt-4o",
		"temperature": 0.2,
		"top_p": 0.9,
		"max_tokens": 256,
		"stream": true,
		"stop": ["\n\n", "END"],
		"messages": [
			{"role": "system", "content": "You are helpful."},
			{"role": "user", "content": "What is the weather in Paris?"},
			{"role": "assistant", "content": "", "tool_calls": [
				{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
			]},
			{"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"}
		],
		"tools": [
			{"type": "function", "function": {
				"name": "get_weather",
				"description": "Get current weather",
				"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
			}}
		]
	}`)

	a := NewOpenAIChat("")
	req, err := a.ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}

	if req.Provider != OpenAIChat {
		t.Errorf("Provider: got %q", req.Provider)
	}
	if req.Model != "gpt-4o" {
		t.Errorf("Model: got %q", req.Model)
	}

	// System.
	if len(req.System) != 1 || req.System[0].Kind != BlockText || req.System[0].Text != "You are helpful." {
		t.Errorf("System: got %+v", req.System)
	}

	// Messages: user, assistant(tool_use), tool(tool_result).
	if len(req.Messages) != 3 {
		t.Fatalf("Messages: got %d, want 3", len(req.Messages))
	}

	user := req.Messages[0]
	if user.Role != RoleUser || len(user.Content) != 1 || user.Content[0].Text != "What is the weather in Paris?" {
		t.Errorf("user message: got %+v", user)
	}

	asst := req.Messages[1]
	if asst.Role != RoleAssistant {
		t.Errorf("assistant role: got %q", asst.Role)
	}
	// Empty content yields no text block; only the tool_use block remains.
	if len(asst.Content) != 1 {
		t.Fatalf("assistant blocks: got %d, want 1", len(asst.Content))
	}
	tu := asst.Content[0]
	if tu.Kind != BlockToolUse || tu.ToolID != "call_1" || tu.ToolName != "get_weather" {
		t.Errorf("tool_use block: got %+v", tu)
	}
	if string(tu.Input) != `{"city":"Paris"}` {
		t.Errorf("tool_use input: got %s", tu.Input)
	}

	tool := req.Messages[2]
	if tool.Role != RoleTool || len(tool.Content) != 1 {
		t.Fatalf("tool message: got %+v", tool)
	}
	tr := tool.Content[0]
	if tr.Kind != BlockToolResult || tr.ToolID != "call_1" || tr.Content != "18C and sunny" {
		t.Errorf("tool_result block: got %+v", tr)
	}

	// Tools.
	if len(req.Tools) != 1 {
		t.Fatalf("Tools: got %d, want 1", len(req.Tools))
	}
	if req.Tools[0].Name != "get_weather" || req.Tools[0].Description != "Get current weather" {
		t.Errorf("tool def: got %+v", req.Tools[0])
	}
	if !json.Valid(req.Tools[0].Schema) || !strings.Contains(string(req.Tools[0].Schema), `"city"`) {
		t.Errorf("tool schema: got %s", req.Tools[0].Schema)
	}

	// Params.
	if req.Params.Temperature == nil || *req.Params.Temperature != 0.2 {
		t.Errorf("Temperature: got %v", req.Params.Temperature)
	}
	if req.Params.TopP == nil || *req.Params.TopP != 0.9 {
		t.Errorf("TopP: got %v", req.Params.TopP)
	}
	if req.Params.MaxTokens != 256 {
		t.Errorf("MaxTokens: got %d", req.Params.MaxTokens)
	}
	if !req.Params.Stream {
		t.Errorf("Stream: got false")
	}
	if len(req.Params.Stop) != 2 || req.Params.Stop[0] != "\n\n" || req.Params.Stop[1] != "END" {
		t.Errorf("Stop: got %#v", req.Params.Stop)
	}

	// Raw preserved.
	if len(req.Raw) != len(body) {
		t.Errorf("Raw not preserved: got %d bytes", len(req.Raw))
	}
}

func TestParseRequestMaxCompletionTokensFallbackAndStringStop(t *testing.T) {
	body := []byte(`{
		"model": "o3",
		"max_completion_tokens": 1000,
		"stop": "STOP",
		"messages": [{"role": "user", "content": "hi"}]
	}`)

	req, err := NewOpenAIChat("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}
	if req.Params.MaxTokens != 1000 {
		t.Errorf("MaxTokens from max_completion_tokens: got %d", req.Params.MaxTokens)
	}
	if len(req.Params.Stop) != 1 || req.Params.Stop[0] != "STOP" {
		t.Errorf("string stop: got %#v", req.Params.Stop)
	}
}

func TestParseResponse(t *testing.T) {
	body := []byte(`{
		"id": "chatcmpl-abc",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "gpt-4o-2024-08-06",
		"choices": [
			{"index": 0, "message": {"role": "assistant", "content": "Hello there!"}, "finish_reason": "stop"}
		],
		"usage": {
			"prompt_tokens": 12,
			"completion_tokens": 5,
			"total_tokens": 17,
			"prompt_tokens_details": {"cached_tokens": 8},
			"completion_tokens_details": {"reasoning_tokens": 3}
		}
	}`)

	resp, err := NewOpenAIChat("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}

	if resp.Model != "gpt-4o-2024-08-06" {
		t.Errorf("Model: got %q", resp.Model)
	}
	if resp.CreatedUnix != 1700000000 {
		t.Errorf("CreatedUnix: got %d", resp.CreatedUnix)
	}
	if len(resp.Content) != 1 || resp.Content[0].Kind != BlockText || resp.Content[0].Text != "Hello there!" {
		t.Errorf("Content: got %+v", resp.Content)
	}
	if resp.StopReason != "stop" {
		t.Errorf("StopReason: got %q", resp.StopReason)
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 5 {
		t.Errorf("Usage tokens: got %+v", resp.Usage)
	}
	if resp.Usage.CacheReadTokens != 8 {
		t.Errorf("CacheReadTokens: got %d", resp.Usage.CacheReadTokens)
	}
	if resp.Usage.ReasoningTokens != 3 {
		t.Errorf("ReasoningTokens: got %d", resp.Usage.ReasoningTokens)
	}
}

func TestParseResponseToolCallsAndFinishReasonMapping(t *testing.T) {
	body := []byte(`{
		"id": "chatcmpl-xyz",
		"object": "chat.completion",
		"created": 1,
		"model": "gpt-4o",
		"choices": [
			{"index": 0, "message": {
				"role": "assistant",
				"content": "",
				"tool_calls": [
					{"id": "call_9", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}
				]
			}, "finish_reason": "tool_calls"}
		]
	}`)

	resp, err := NewOpenAIChat("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}
	if resp.StopReason != "tool_use" {
		t.Errorf("StopReason: got %q, want tool_use", resp.StopReason)
	}
	if len(resp.Content) != 1 || resp.Content[0].Kind != BlockToolUse {
		t.Fatalf("Content: got %+v", resp.Content)
	}
	b := resp.Content[0]
	if b.ToolID != "call_9" || b.ToolName != "lookup" || string(b.Input) != `{"q":"x"}` {
		t.Errorf("tool_use block: got %+v", b)
	}
}

func TestFinishReasonMappings(t *testing.T) {
	cases := map[string]string{
		"stop":           "stop",
		"length":         "length",
		"tool_calls":     "tool_use",
		"function_call":  "tool_use",
		"content_filter": "safety",
		"weird":          "weird",
	}
	for in, want := range cases {
		if got := normalizeFinishReason(in); got != want {
			t.Errorf("normalize(%q): got %q, want %q", in, got, want)
		}
	}
	round := map[string]string{
		"stop":     "stop",
		"length":   "length",
		"tool_use": "tool_calls",
		"safety":   "content_filter",
		"":         "stop",
	}
	for in, want := range round {
		if got := denormalizeFinishReason(in); got != want {
			t.Errorf("denormalize(%q): got %q, want %q", in, got, want)
		}
	}
}

func TestEncodeResponseReparses(t *testing.T) {
	resp := &CanonicalResponse{
		Model:       "gpt-4o",
		CreatedUnix: 1700000123,
		StopReason:  "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Calling a tool now."},
			{Kind: BlockToolUse, ToolID: "call_1", ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 10, OutputTokens: 4, CacheReadTokens: 2, ReasoningTokens: 1},
	}

	out, err := NewOpenAIChat("").EncodeResponse(resp)
	if err != nil {
		t.Fatalf("EncodeResponse: %v", err)
	}

	// Must be valid JSON.
	if !json.Valid(out) {
		t.Fatalf("EncodeResponse output is not valid JSON: %s", out)
	}

	var got struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		Model   string `json:"model"`
		Choices []struct {
			Index   int `json:"index"`
			Message struct {
				Role      string `json:"role"`
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("re-parse: %v", err)
	}

	if got.ID != "chatcmpl-cache" {
		t.Errorf("id: got %q", got.ID)
	}
	if got.Object != "chat.completion" {
		t.Errorf("object: got %q", got.Object)
	}
	if got.Created != 1700000123 {
		t.Errorf("created: got %d", got.Created)
	}
	if got.Model != "gpt-4o" {
		t.Errorf("model: got %q", got.Model)
	}
	if len(got.Choices) != 1 {
		t.Fatalf("choices: got %d", len(got.Choices))
	}
	ch := got.Choices[0]
	if ch.Message.Role != "assistant" {
		t.Errorf("role: got %q", ch.Message.Role)
	}
	if ch.Message.Content != "Calling a tool now." {
		t.Errorf("content: got %q", ch.Message.Content)
	}
	if ch.FinishReason != "tool_calls" {
		t.Errorf("finish_reason: got %q, want tool_calls", ch.FinishReason)
	}
	if len(ch.Message.ToolCalls) != 1 {
		t.Fatalf("tool_calls: got %d", len(ch.Message.ToolCalls))
	}
	tc := ch.Message.ToolCalls[0]
	if tc.ID != "call_1" || tc.Type != "function" || tc.Function.Name != "get_weather" {
		t.Errorf("tool_call: got %+v", tc)
	}
	if tc.Function.Arguments != `{"city":"Paris"}` {
		t.Errorf("tool_call args: got %q", tc.Function.Arguments)
	}
	if got.Usage.PromptTokens != 10 || got.Usage.CompletionTokens != 4 {
		t.Errorf("usage: got %+v", got.Usage)
	}
}

func TestEncodeResponseEmptyToolArgsDefaultsToObject(t *testing.T) {
	resp := &CanonicalResponse{
		Model: "gpt-4o",
		Content: []Block{
			{Kind: BlockToolUse, ToolID: "c1", ToolName: "noargs"},
		},
		StopReason: "tool_use",
	}
	out, err := NewOpenAIChat("").EncodeResponse(resp)
	if err != nil {
		t.Fatalf("EncodeResponse: %v", err)
	}
	if !json.Valid(out) {
		t.Fatalf("not valid JSON: %s", out)
	}
	if !strings.Contains(string(out), `"arguments":"{}"`) {
		t.Errorf("expected empty args to default to {}, got %s", out)
	}
}

func TestDecodeStream(t *testing.T) {
	// 4 data chunks plus DONE: role, two content fragments, then a tool call
	// split across chunks (name first, args appended), then finish + usage.
	sse := strings.Join([]string{
		`data: {"id":"x","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"}}]}`,
		`data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}`,
		`data: {"choices":[{"index":0,"delta":{"content":", world"}}]}`,
		`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}`,
		`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"Paris\"}"}}]}}]}`,
		`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":4}}}`,
		`data: [DONE]`,
	}, "\n") + "\n"

	var textFrags []string
	var argFrags []string
	var sawName string
	sink := func(d Delta) {
		switch d.Kind {
		case BlockText:
			textFrags = append(textFrags, d.Text)
		case BlockToolUse:
			if d.ToolName != "" {
				sawName = d.ToolName
			}
			if d.ArgsJSON != "" {
				argFrags = append(argFrags, d.ArgsJSON)
			}
		}
	}

	resp, err := NewOpenAIChat("").DecodeStream(strings.NewReader(sse), sink)
	if err != nil {
		t.Fatalf("DecodeStream: %v", err)
	}

	// Sink saw fragments incrementally.
	if strings.Join(textFrags, "") != "Hello, world" {
		t.Errorf("text fragments: got %q", textFrags)
	}
	if sawName != "get_weather" {
		t.Errorf("sink tool name: got %q", sawName)
	}
	if strings.Join(argFrags, "") != `{"city":"Paris"}` {
		t.Errorf("arg fragments: got %q", argFrags)
	}

	// Assembled response.
	if resp.Model != "gpt-4o" {
		t.Errorf("model: got %q", resp.Model)
	}
	if resp.StopReason != "tool_use" {
		t.Errorf("stop reason: got %q", resp.StopReason)
	}
	if len(resp.Content) != 2 {
		t.Fatalf("content blocks: got %d, want 2", len(resp.Content))
	}
	if resp.Content[0].Kind != BlockText || resp.Content[0].Text != "Hello, world" {
		t.Errorf("text block: got %+v", resp.Content[0])
	}
	tb := resp.Content[1]
	if tb.Kind != BlockToolUse || tb.ToolID != "call_1" || tb.ToolName != "get_weather" {
		t.Errorf("tool block: got %+v", tb)
	}
	if string(tb.Input) != `{"city":"Paris"}` {
		t.Errorf("assembled tool args: got %s", tb.Input)
	}
	if !json.Valid(tb.Input) {
		t.Errorf("assembled tool args not valid JSON: %s", tb.Input)
	}
	if resp.Usage.InputTokens != 7 || resp.Usage.OutputTokens != 9 || resp.Usage.CacheReadTokens != 4 {
		t.Errorf("usage: got %+v", resp.Usage)
	}
}

func TestEncodeStreamRoundTrips(t *testing.T) {
	orig := &CanonicalResponse{
		Model:       "gpt-4o",
		CreatedUnix: 1700000000,
		StopReason:  "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Working on it."},
			{Kind: BlockToolUse, ToolID: "call_1", ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 5, OutputTokens: 6},
	}

	var buf strings.Builder
	if err := NewOpenAIChat("").EncodeStream(orig, &buf, PacePolicy{Instant: true}); err != nil {
		t.Fatalf("EncodeStream: %v", err)
	}
	out := buf.String()

	if !strings.Contains(out, `"role":"assistant"`) {
		t.Errorf("missing opening role chunk: %s", out)
	}
	if !strings.HasSuffix(out, "data: [DONE]\n\n") {
		t.Errorf("missing terminal [DONE]: %s", out)
	}

	// Feed the synthetic stream back through DecodeStream; it must reconstruct
	// an equivalent response.
	got, err := NewOpenAIChat("").DecodeStream(strings.NewReader(out), func(Delta) {})
	if err != nil {
		t.Fatalf("DecodeStream(EncodeStream): %v", err)
	}
	if got.StopReason != "tool_use" {
		t.Errorf("round-trip stop reason: got %q", got.StopReason)
	}
	if len(got.Content) != 2 {
		t.Fatalf("round-trip content: got %d blocks", len(got.Content))
	}
	if got.Content[0].Text != "Working on it." {
		t.Errorf("round-trip text: got %q", got.Content[0].Text)
	}
	if string(got.Content[1].Input) != `{"city":"Paris"}` {
		t.Errorf("round-trip tool args: got %s", got.Content[1].Input)
	}
	if got.Usage.InputTokens != 5 || got.Usage.OutputTokens != 6 {
		t.Errorf("round-trip usage: got %+v", got.Usage)
	}
}

func TestInjectPrefixCacheReturnsRaw(t *testing.T) {
	raw := []byte(`{"model":"gpt-4o","messages":[]}`)
	req := &CanonicalRequest{Raw: raw}
	got := NewOpenAIChat("").InjectPrefixCache(req, 3)
	if string(got) != string(raw) {
		t.Errorf("InjectPrefixCache: got %s, want raw passthrough", got)
	}
	if NewOpenAIChat("").InjectPrefixCache(nil, 0) != nil {
		t.Errorf("InjectPrefixCache(nil): expected nil")
	}
}

func TestPricingUnknown(t *testing.T) {
	in, out, cr, cw, ok := NewOpenAIChat("").Pricing("gpt-4o")
	if ok {
		t.Errorf("Pricing ok: got true, want false")
	}
	if in != 0 || out != 0 || cr != 0 || cw != 0 {
		t.Errorf("Pricing values: got %v %v %v %v", in, out, cr, cw)
	}
}

func TestAdapterInterfaceSatisfied(t *testing.T) {
	var _ Adapter = NewOpenAIChat("")
}
