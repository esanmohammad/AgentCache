package provider

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestNewAnthropicUpstreamDefault(t *testing.T) {
	if got := NewAnthropic("").Upstream(); got != "https://api.anthropic.com" {
		t.Fatalf("empty upstream: got %q, want default", got)
	}
	if got := NewAnthropic("http://localhost:9000").Upstream(); got != "http://localhost:9000" {
		t.Fatalf("explicit upstream: got %q", got)
	}
}

func TestAnthropicNameAndRoutes(t *testing.T) {
	a := NewAnthropic("")
	if a.Name() != Anthropic {
		t.Fatalf("Name: got %q, want %q", a.Name(), Anthropic)
	}
	routes := a.Routes()
	if len(routes) != 1 {
		t.Fatalf("Routes: got %d, want 1", len(routes))
	}
	if routes[0].Method != "POST" || routes[0].Path != "/v1/messages" {
		t.Fatalf("Routes: got %+v", routes[0])
	}
	if a.ModelFromPath("/v1/messages") != "" {
		t.Fatalf("ModelFromPath: expected empty")
	}
}

func TestAnthropicParseRequest(t *testing.T) {
	body := []byte(`{
		"model": "claude-3-5-sonnet-20241022",
		"max_tokens": 512,
		"temperature": 0.3,
		"top_p": 0.8,
		"stop_sequences": ["\n\nHuman:", "END"],
		"stream": true,
		"system": "You are a helpful assistant.",
		"messages": [
			{"role": "user", "content": "What is the weather in Paris?"},
			{"role": "assistant", "content": [
				{"type": "text", "text": "Let me check."},
				{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C and sunny", "is_error": false}
			]}
		],
		"tools": [
			{"name": "get_weather", "description": "Get current weather",
			 "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
		]
	}`)

	req, err := NewAnthropic("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}

	if req.Provider != Anthropic {
		t.Errorf("Provider: got %q", req.Provider)
	}
	if req.Model != "claude-3-5-sonnet-20241022" {
		t.Errorf("Model: got %q", req.Model)
	}

	// System (string form).
	if len(req.System) != 1 || req.System[0].Kind != BlockText || req.System[0].Text != "You are a helpful assistant." {
		t.Errorf("System: got %+v", req.System)
	}

	if len(req.Messages) != 3 {
		t.Fatalf("Messages: got %d, want 3", len(req.Messages))
	}

	// user (string content).
	user := req.Messages[0]
	if user.Role != RoleUser || len(user.Content) != 1 || user.Content[0].Text != "What is the weather in Paris?" {
		t.Errorf("user message: got %+v", user)
	}

	// assistant (text + tool_use).
	asst := req.Messages[1]
	if asst.Role != RoleAssistant || len(asst.Content) != 2 {
		t.Fatalf("assistant message: got %+v", asst)
	}
	if asst.Content[0].Kind != BlockText || asst.Content[0].Text != "Let me check." {
		t.Errorf("assistant text block: got %+v", asst.Content[0])
	}
	tu := asst.Content[1]
	if tu.Kind != BlockToolUse || tu.ToolID != "toolu_1" || tu.ToolName != "get_weather" {
		t.Errorf("tool_use block: got %+v", tu)
	}
	if !json.Valid(tu.Input) || !strings.Contains(string(tu.Input), `"Paris"`) {
		t.Errorf("tool_use input: got %s", tu.Input)
	}

	// user (tool_result).
	tr := req.Messages[2]
	if tr.Role != RoleUser || len(tr.Content) != 1 {
		t.Fatalf("tool_result message: got %+v", tr)
	}
	res := tr.Content[0]
	if res.Kind != BlockToolResult || res.ToolID != "toolu_1" || res.Content != "18C and sunny" || res.IsError {
		t.Errorf("tool_result block: got %+v", res)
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
	if req.Params.Temperature == nil || *req.Params.Temperature != 0.3 {
		t.Errorf("Temperature: got %v", req.Params.Temperature)
	}
	if req.Params.TopP == nil || *req.Params.TopP != 0.8 {
		t.Errorf("TopP: got %v", req.Params.TopP)
	}
	if req.Params.MaxTokens != 512 {
		t.Errorf("MaxTokens: got %d", req.Params.MaxTokens)
	}
	if !req.Params.Stream {
		t.Errorf("Stream: got false")
	}
	if len(req.Params.Stop) != 2 || req.Params.Stop[0] != "\n\nHuman:" || req.Params.Stop[1] != "END" {
		t.Errorf("Stop: got %#v", req.Params.Stop)
	}

	// Raw preserved.
	if len(req.Raw) != len(body) {
		t.Errorf("Raw not preserved: got %d bytes", len(req.Raw))
	}
}

func TestAnthropicParseRequestSystemAsBlockArray(t *testing.T) {
	body := []byte(`{
		"model": "claude-3-5-haiku-20241022",
		"max_tokens": 64,
		"system": [
			{"type": "text", "text": "First instruction."},
			{"type": "text", "text": " Second instruction."}
		],
		"messages": [{"role": "user", "content": "hi"}]
	}`)

	req, err := NewAnthropic("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}
	if len(req.System) != 2 {
		t.Fatalf("System blocks: got %d, want 2", len(req.System))
	}
	if req.System[0].Text != "First instruction." || req.System[1].Text != " Second instruction." {
		t.Errorf("System content: got %+v", req.System)
	}
	if req.Params.MaxTokens != 64 {
		t.Errorf("MaxTokens: got %d", req.Params.MaxTokens)
	}
}

func TestAnthropicParseResponse(t *testing.T) {
	body := []byte(`{
		"id": "msg_01abc",
		"type": "message",
		"role": "assistant",
		"model": "claude-3-5-sonnet-20241022",
		"content": [
			{"type": "text", "text": "Hello there!"}
		],
		"stop_reason": "end_turn",
		"usage": {
			"input_tokens": 12,
			"output_tokens": 5,
			"cache_read_input_tokens": 8,
			"cache_creation_input_tokens": 3
		}
	}`)

	resp, err := NewAnthropic("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}

	if resp.Model != "claude-3-5-sonnet-20241022" {
		t.Errorf("Model: got %q", resp.Model)
	}
	if len(resp.Content) != 1 || resp.Content[0].Kind != BlockText || resp.Content[0].Text != "Hello there!" {
		t.Errorf("Content: got %+v", resp.Content)
	}
	if resp.StopReason != "stop" {
		t.Errorf("StopReason: got %q, want stop", resp.StopReason)
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 5 {
		t.Errorf("Usage tokens: got %+v", resp.Usage)
	}
	if resp.Usage.CacheReadTokens != 8 {
		t.Errorf("CacheReadTokens: got %d", resp.Usage.CacheReadTokens)
	}
	if resp.Usage.CacheWriteTokens != 3 {
		t.Errorf("CacheWriteTokens: got %d", resp.Usage.CacheWriteTokens)
	}
}

func TestAnthropicParseResponseToolUseAndStopReason(t *testing.T) {
	body := []byte(`{
		"id": "msg_02xyz",
		"type": "message",
		"role": "assistant",
		"model": "claude-3-5-sonnet-20241022",
		"content": [
			{"type": "text", "text": "Looking that up."},
			{"type": "tool_use", "id": "toolu_9", "name": "lookup", "input": {"q": "x"}}
		],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 20, "output_tokens": 7}
	}`)

	resp, err := NewAnthropic("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}
	if resp.StopReason != "tool_use" {
		t.Errorf("StopReason: got %q, want tool_use", resp.StopReason)
	}
	if len(resp.Content) != 2 {
		t.Fatalf("Content: got %d, want 2", len(resp.Content))
	}
	b := resp.Content[1]
	if b.Kind != BlockToolUse || b.ToolID != "toolu_9" || b.ToolName != "lookup" {
		t.Errorf("tool_use block: got %+v", b)
	}
	if !json.Valid(b.Input) || !strings.Contains(string(b.Input), `"x"`) {
		t.Errorf("tool_use input: got %s", b.Input)
	}
}

func TestAnthropicStopReasonMappings(t *testing.T) {
	cases := map[string]string{
		"end_turn":      "stop",
		"stop_sequence": "stop",
		"max_tokens":    "length",
		"tool_use":      "tool_use",
		"weird":         "weird",
	}
	for in, want := range cases {
		if got := anNormalizeStopReason(in); got != want {
			t.Errorf("normalize(%q): got %q, want %q", in, got, want)
		}
	}
	round := map[string]string{
		"stop":     "end_turn",
		"length":   "max_tokens",
		"tool_use": "tool_use",
		"":         "end_turn",
	}
	for in, want := range round {
		if got := anDenormalizeStopReason(in); got != want {
			t.Errorf("denormalize(%q): got %q, want %q", in, got, want)
		}
	}
}

func TestAnthropicEncodeResponseReparses(t *testing.T) {
	resp := &CanonicalResponse{
		Model:      "claude-3-5-sonnet-20241022",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Calling a tool now."},
			{Kind: BlockToolUse, ToolID: "toolu_1", ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 10, OutputTokens: 4, CacheReadTokens: 2, CacheWriteTokens: 1},
	}

	out, err := NewAnthropic("").EncodeResponse(resp)
	if err != nil {
		t.Fatalf("EncodeResponse: %v", err)
	}
	if !json.Valid(out) {
		t.Fatalf("EncodeResponse output is not valid JSON: %s", out)
	}

	// Re-parse via the adapter to confirm a clean round trip.
	got, err := NewAnthropic("").ParseResponse(out)
	if err != nil {
		t.Fatalf("re-parse: %v", err)
	}
	if got.Model != "claude-3-5-sonnet-20241022" {
		t.Errorf("model: got %q", got.Model)
	}
	if got.StopReason != "tool_use" {
		t.Errorf("stop reason: got %q", got.StopReason)
	}
	if len(got.Content) != 2 {
		t.Fatalf("content: got %d, want 2", len(got.Content))
	}
	if got.Content[0].Kind != BlockText || got.Content[0].Text != "Calling a tool now." {
		t.Errorf("text block: got %+v", got.Content[0])
	}
	tu := got.Content[1]
	if tu.Kind != BlockToolUse || tu.ToolID != "toolu_1" || tu.ToolName != "get_weather" {
		t.Errorf("tool_use block: got %+v", tu)
	}
	if string(tu.Input) != `{"city":"Paris"}` {
		t.Errorf("tool_use input: got %s", tu.Input)
	}
	if got.Usage.InputTokens != 10 || got.Usage.OutputTokens != 4 ||
		got.Usage.CacheReadTokens != 2 || got.Usage.CacheWriteTokens != 1 {
		t.Errorf("usage: got %+v", got.Usage)
	}

	// Confirm the wire-level shape (type/role/id and reverse-mapped stop_reason).
	var shape struct {
		ID         string `json:"id"`
		Type       string `json:"type"`
		Role       string `json:"role"`
		StopReason string `json:"stop_reason"`
	}
	if err := json.Unmarshal(out, &shape); err != nil {
		t.Fatalf("shape unmarshal: %v", err)
	}
	if shape.ID != "msg_cache" || shape.Type != "message" || shape.Role != "assistant" {
		t.Errorf("wire envelope: got %+v", shape)
	}
	if shape.StopReason != "tool_use" {
		t.Errorf("wire stop_reason: got %q", shape.StopReason)
	}
}

func TestAnthropicEncodeResponseEmptyToolInputDefaultsToObject(t *testing.T) {
	resp := &CanonicalResponse{
		Model:      "claude-3-5-sonnet-20241022",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockToolUse, ToolID: "toolu_1", ToolName: "noargs"},
		},
	}
	out, err := NewAnthropic("").EncodeResponse(resp)
	if err != nil {
		t.Fatalf("EncodeResponse: %v", err)
	}
	if !json.Valid(out) {
		t.Fatalf("not valid JSON: %s", out)
	}
	if !strings.Contains(string(out), `"input":{}`) {
		t.Errorf("expected empty tool input to default to {}, got %s", out)
	}
}

func TestAnthropicDecodeStream(t *testing.T) {
	// A representative event sequence: message_start (with input usage), a text
	// block streamed in two text_deltas, a tool_use block whose input arrives as
	// two input_json_delta fragments, then message_delta (stop_reason + output
	// usage) and message_stop.
	sse := strings.Join([]string{
		`event: message_start`,
		`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-3-5-sonnet-20241022","content":[],"stop_reason":null,"usage":{"input_tokens":7,"output_tokens":0,"cache_read_input_tokens":4}}}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":", world"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"ci"}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"ty\":\"Paris\"}"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":1}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":9}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	}, "\n")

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

	resp, err := NewAnthropic("").DecodeStream(strings.NewReader(sse), sink)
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
	if resp.Model != "claude-3-5-sonnet-20241022" {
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
	if tb.Kind != BlockToolUse || tb.ToolID != "toolu_1" || tb.ToolName != "get_weather" {
		t.Errorf("tool block: got %+v", tb)
	}
	if string(tb.Input) != `{"city":"Paris"}` {
		t.Errorf("assembled tool args: got %s", tb.Input)
	}
	if !json.Valid(tb.Input) {
		t.Errorf("assembled tool args not valid JSON: %s", tb.Input)
	}
	// input usage from message_start, output usage from message_delta.
	if resp.Usage.InputTokens != 7 || resp.Usage.OutputTokens != 9 || resp.Usage.CacheReadTokens != 4 {
		t.Errorf("usage: got %+v", resp.Usage)
	}
}

func TestAnthropicEncodeStreamRoundTrips(t *testing.T) {
	orig := &CanonicalResponse{
		Model:      "claude-3-5-sonnet-20241022",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Working on it."},
			{Kind: BlockToolUse, ToolID: "toolu_1", ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 5, OutputTokens: 6, CacheReadTokens: 2, CacheWriteTokens: 1},
	}

	var buf strings.Builder
	if err := NewAnthropic("").EncodeStream(orig, &buf, PacePolicy{Instant: true}); err != nil {
		t.Fatalf("EncodeStream: %v", err)
	}
	out := buf.String()

	if !strings.Contains(out, "event: message_start") {
		t.Errorf("missing message_start event: %s", out)
	}
	if !strings.Contains(out, "event: message_stop") {
		t.Errorf("missing message_stop event: %s", out)
	}
	if !strings.HasSuffix(out, "\n\n") {
		t.Errorf("stream not terminated by blank line: %q", out)
	}

	// Feed the synthetic stream back through DecodeStream; it must reconstruct an
	// equivalent response.
	got, err := NewAnthropic("").DecodeStream(strings.NewReader(out), func(Delta) {})
	if err != nil {
		t.Fatalf("DecodeStream(EncodeStream): %v", err)
	}
	if got.Model != "claude-3-5-sonnet-20241022" {
		t.Errorf("round-trip model: got %q", got.Model)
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
	// input usage from message_start, output usage from message_delta.
	if got.Usage.InputTokens != 5 || got.Usage.OutputTokens != 6 || got.Usage.CacheReadTokens != 2 {
		t.Errorf("round-trip usage: got %+v", got.Usage)
	}
}

// TestAnthropicInjectPrefixCacheGuards covers the no-op guards: nil req, a
// non-positive boundary (no stable prefix yet), and an empty Raw all forward the
// body unchanged without attempting injection.
func TestAnthropicInjectPrefixCacheGuards(t *testing.T) {
	raw := []byte(`{"model":"claude-3-5-sonnet-20241022","system":"you are helpful","messages":[]}`)
	req := &CanonicalRequest{Raw: raw}

	if NewAnthropic("").InjectPrefixCache(nil, 1) != nil {
		t.Errorf("InjectPrefixCache(nil): expected nil")
	}
	if got := NewAnthropic("").InjectPrefixCache(req, 0); string(got) != string(raw) {
		t.Errorf("InjectPrefixCache(boundary=0): got %s, want raw passthrough", got)
	}
	if got := NewAnthropic("").InjectPrefixCache(req, -5); string(got) != string(raw) {
		t.Errorf("InjectPrefixCache(boundary<0): got %s, want raw passthrough", got)
	}
	empty := &CanonicalRequest{Raw: nil}
	if got := NewAnthropic("").InjectPrefixCache(empty, 9); got != nil {
		t.Errorf("InjectPrefixCache(empty Raw): got %s, want nil/raw", got)
	}
}

func TestAnthropicPricingUnknown(t *testing.T) {
	in, out, cr, cw, ok := NewAnthropic("").Pricing("claude-3-5-sonnet-20241022")
	if ok {
		t.Errorf("Pricing ok: got true, want false")
	}
	if in != 0 || out != 0 || cr != 0 || cw != 0 {
		t.Errorf("Pricing values: got %v %v %v %v", in, out, cr, cw)
	}
}

func TestAnthropicAdapterInterfaceSatisfied(t *testing.T) {
	var _ Adapter = NewAnthropic("")
}
