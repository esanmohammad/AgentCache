package provider

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestNewOpenAIResponsesUpstreamDefault(t *testing.T) {
	if got := NewOpenAIResponses("").Upstream(); got != "https://api.openai.com" {
		t.Fatalf("empty upstream: got %q, want default", got)
	}
	if got := NewOpenAIResponses("http://localhost:9000").Upstream(); got != "http://localhost:9000" {
		t.Fatalf("explicit upstream: got %q", got)
	}
}

func TestOpenAIResponsesNameRoutesModelFromPath(t *testing.T) {
	a := NewOpenAIResponses("")
	if a.Name() != OpenAIResponses {
		t.Fatalf("Name: got %q, want %q", a.Name(), OpenAIResponses)
	}
	routes := a.Routes()
	if len(routes) != 1 {
		t.Fatalf("Routes: got %d, want 1", len(routes))
	}
	if routes[0].Method != "POST" || routes[0].Path != "/v1/responses" {
		t.Fatalf("Routes: got %+v", routes[0])
	}
	if mp := a.ModelFromPath("/v1/responses"); mp != "" {
		t.Fatalf("ModelFromPath: got %q, want empty", mp)
	}
}

// Golden request: instructions -> system, an array input mixing a message,
// a function_call, and a function_call_output, plus a flat tool definition and
// generation params.
func TestResponsesParseRequestArrayInput(t *testing.T) {
	body := []byte(`{
		"model": "gpt-5",
		"instructions": "You are helpful.",
		"temperature": 0.3,
		"top_p": 0.8,
		"max_output_tokens": 512,
		"stream": true,
		"input": [
			{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]},
			{"type": "function_call", "name": "get_weather", "call_id": "call_1", "arguments": "{\"city\":\"Paris\"}"},
			{"type": "function_call_output", "call_id": "call_1", "output": "18C and sunny"}
		],
		"tools": [
			{"type": "function", "name": "get_weather", "description": "Get current weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
		]
	}`)

	req, err := NewOpenAIResponses("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}

	if req.Provider != OpenAIResponses {
		t.Errorf("Provider: got %q", req.Provider)
	}
	if req.Model != "gpt-5" {
		t.Errorf("Model: got %q", req.Model)
	}

	// instructions -> system (no previous_response_id here).
	if len(req.System) != 1 || req.System[0].Kind != BlockText || req.System[0].Text != "You are helpful." {
		t.Fatalf("System: got %+v", req.System)
	}

	if len(req.Messages) != 3 {
		t.Fatalf("Messages: got %d, want 3", len(req.Messages))
	}

	user := req.Messages[0]
	if user.Role != RoleUser || len(user.Content) != 1 || user.Content[0].Text != "Weather in Paris?" {
		t.Errorf("user message: got %+v", user)
	}

	fc := req.Messages[1]
	if fc.Role != RoleAssistant || len(fc.Content) != 1 {
		t.Fatalf("function_call message: got %+v", fc)
	}
	tu := fc.Content[0]
	if tu.Kind != BlockToolUse || tu.ToolID != "call_1" || tu.ToolName != "get_weather" {
		t.Errorf("tool_use block: got %+v", tu)
	}
	if string(tu.Input) != `{"city":"Paris"}` {
		t.Errorf("tool_use input (inner JSON): got %s", tu.Input)
	}
	if !json.Valid(tu.Input) {
		t.Errorf("tool_use input not valid JSON: %s", tu.Input)
	}

	fco := req.Messages[2]
	if fco.Role != RoleTool || len(fco.Content) != 1 {
		t.Fatalf("function_call_output message: got %+v", fco)
	}
	tr := fco.Content[0]
	if tr.Kind != BlockToolResult || tr.ToolID != "call_1" || tr.Content != "18C and sunny" {
		t.Errorf("tool_result block: got %+v", tr)
	}

	if len(req.Tools) != 1 {
		t.Fatalf("Tools: got %d, want 1", len(req.Tools))
	}
	if req.Tools[0].Name != "get_weather" || req.Tools[0].Description != "Get current weather" {
		t.Errorf("tool def: got %+v", req.Tools[0])
	}
	if !json.Valid(req.Tools[0].Schema) || !strings.Contains(string(req.Tools[0].Schema), `"city"`) {
		t.Errorf("tool schema: got %s", req.Tools[0].Schema)
	}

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
	if len(req.Raw) != len(body) {
		t.Errorf("Raw not preserved: got %d bytes", len(req.Raw))
	}
}

// input as a bare string yields one user text block.
func TestResponsesParseRequestStringInput(t *testing.T) {
	body := []byte(`{"model": "gpt-5", "input": "hello there"}`)
	req, err := NewOpenAIResponses("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}
	if len(req.Messages) != 1 {
		t.Fatalf("Messages: got %d, want 1", len(req.Messages))
	}
	m := req.Messages[0]
	if m.Role != RoleUser || len(m.Content) != 1 || m.Content[0].Text != "hello there" {
		t.Errorf("string-input message: got %+v", m)
	}
}

// previous_response_id must be folded into the keying surface as a System
// marker so distinct server-side states don't collide.
func TestResponsesParseRequestPreviousResponseID(t *testing.T) {
	body := []byte(`{"model": "gpt-5", "instructions": "Be brief.", "previous_response_id": "resp_abc", "input": "continue"}`)
	req, err := NewOpenAIResponses("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}
	if len(req.System) != 2 {
		t.Fatalf("System: got %d blocks, want 2", len(req.System))
	}
	if req.System[0].Text != "[previous_response_id:resp_abc]" {
		t.Errorf("previous_response_id marker: got %q", req.System[0].Text)
	}
	if req.System[1].Text != "Be brief." {
		t.Errorf("instructions block: got %q", req.System[1].Text)
	}
}

// Nested chat-style tool shape ({function:{...}}) is also accepted.
func TestResponsesParseRequestNestedToolShape(t *testing.T) {
	body := []byte(`{
		"model": "gpt-5",
		"input": "hi",
		"tools": [{"type": "function", "function": {"name": "lookup", "description": "find", "parameters": {"type": "object"}}}]
	}`)
	req, err := NewOpenAIResponses("").ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}
	if len(req.Tools) != 1 || req.Tools[0].Name != "lookup" || req.Tools[0].Description != "find" {
		t.Errorf("nested tool: got %+v", req.Tools)
	}
}

// Golden response: a Response object with an output_text message and usage.
func TestResponsesParseResponse(t *testing.T) {
	body := []byte(`{
		"id": "resp_123",
		"object": "response",
		"model": "gpt-5-2026",
		"status": "completed",
		"output": [
			{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello there!"}]}
		],
		"usage": {
			"input_tokens": 12,
			"output_tokens": 5,
			"total_tokens": 17,
			"input_tokens_details": {"cached_tokens": 8},
			"output_tokens_details": {"reasoning_tokens": 3}
		}
	}`)

	resp, err := NewOpenAIResponses("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}
	if resp.Model != "gpt-5-2026" {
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
	if resp.Usage.ReasoningTokens != 3 {
		t.Errorf("ReasoningTokens: got %d", resp.Usage.ReasoningTokens)
	}
}

// function_call output item -> tool_use, StopReason tool_use.
func TestResponsesParseResponseFunctionCall(t *testing.T) {
	body := []byte(`{
		"id": "resp_xyz",
		"object": "response",
		"model": "gpt-5",
		"status": "completed",
		"output": [
			{"type": "function_call", "name": "lookup", "call_id": "call_9", "arguments": "{\"q\":\"x\"}"}
		]
	}`)
	resp, err := NewOpenAIResponses("").ParseResponse(body)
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

// status "incomplete" (max output reached, no tool call) -> length.
func TestResponsesStopReasonIncompleteMapsToLength(t *testing.T) {
	body := []byte(`{
		"id": "resp_inc",
		"object": "response",
		"model": "gpt-5",
		"status": "incomplete",
		"output": [
			{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "partial..."}]}
		]
	}`)
	resp, err := NewOpenAIResponses("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}
	if resp.StopReason != "length" {
		t.Errorf("StopReason: got %q, want length", resp.StopReason)
	}
}

func TestResponsesStopReasonHelper(t *testing.T) {
	cases := []struct {
		status string
		tool   bool
		want   string
	}{
		{"completed", false, "stop"},
		{"completed", true, "tool_use"},
		{"incomplete", false, "length"},
		{"incomplete", true, "tool_use"}, // tool call dominates
		{"", false, "stop"},
	}
	for _, c := range cases {
		if got := responsesStopReason(c.status, c.tool); got != c.want {
			t.Errorf("responsesStopReason(%q,%v): got %q, want %q", c.status, c.tool, got, c.want)
		}
	}
}

// Round-trip: EncodeResponse must produce a valid /v1/responses document that
// re-parses back to the same canonical content.
func TestResponsesEncodeResponseRoundTrips(t *testing.T) {
	resp := &CanonicalResponse{
		Model:      "gpt-5",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Calling a tool now."},
			{Kind: BlockToolUse, ToolID: "call_1", ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 10, OutputTokens: 4, CacheReadTokens: 2, ReasoningTokens: 1},
	}

	out, err := NewOpenAIResponses("").EncodeResponse(resp)
	if err != nil {
		t.Fatalf("EncodeResponse: %v", err)
	}
	if !json.Valid(out) {
		t.Fatalf("EncodeResponse output is not valid JSON: %s", out)
	}

	// Surface check on the wire shape.
	var shape struct {
		ID     string `json:"id"`
		Object string `json:"object"`
		Status string `json:"status"`
		Model  string `json:"model"`
	}
	if err := json.Unmarshal(out, &shape); err != nil {
		t.Fatalf("re-parse shape: %v", err)
	}
	if shape.ID != "resp_cache" || shape.Object != "response" || shape.Status != "completed" {
		t.Errorf("envelope: got %+v", shape)
	}
	if shape.Model != "gpt-5" {
		t.Errorf("model: got %q", shape.Model)
	}

	// Re-parse through the adapter; content and usage must survive.
	got, err := NewOpenAIResponses("").ParseResponse(out)
	if err != nil {
		t.Fatalf("ParseResponse(EncodeResponse): %v", err)
	}
	if len(got.Content) != 2 {
		t.Fatalf("round-trip content: got %d blocks", len(got.Content))
	}
	if got.Content[0].Kind != BlockText || got.Content[0].Text != "Calling a tool now." {
		t.Errorf("round-trip text: got %+v", got.Content[0])
	}
	if got.Content[1].Kind != BlockToolUse || got.Content[1].ToolName != "get_weather" ||
		string(got.Content[1].Input) != `{"city":"Paris"}` {
		t.Errorf("round-trip tool_use: got %+v", got.Content[1])
	}
	if got.StopReason != "tool_use" {
		t.Errorf("round-trip stop reason: got %q", got.StopReason)
	}
	if got.Usage.InputTokens != 10 || got.Usage.OutputTokens != 4 || got.Usage.CacheReadTokens != 2 {
		t.Errorf("round-trip usage: got %+v", got.Usage)
	}
}

func TestResponsesEncodeResponseEmptyToolArgsDefaultsToObject(t *testing.T) {
	resp := &CanonicalResponse{
		Model:      "gpt-5",
		StopReason: "tool_use",
		Content:    []Block{{Kind: BlockToolUse, ToolID: "c1", ToolName: "noargs"}},
	}
	out, err := NewOpenAIResponses("").EncodeResponse(resp)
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

// DecodeStream over the documented event sequence: created, output_item.added,
// output_text.delta (x2), output_item.done, then a function call split across
// added -> arguments.delta -> done, then completed with usage.
func TestResponsesDecodeStream(t *testing.T) {
	sse := strings.Join([]string{
		`event: response.created`,
		`data: {"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","model":"gpt-5","status":"in_progress"}}`,
		``,
		`event: response.output_item.added`,
		`data: {"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"message","role":"assistant","id":"msg_1"}}`,
		``,
		`event: response.output_text.delta`,
		`data: {"type":"response.output_text.delta","sequence_number":2,"output_index":0,"item_id":"msg_1","delta":"Hello"}`,
		``,
		`event: response.output_text.delta`,
		`data: {"type":"response.output_text.delta","sequence_number":3,"output_index":0,"item_id":"msg_1","delta":", world"}`,
		``,
		`event: response.output_item.done`,
		`data: {"type":"response.output_item.done","sequence_number":4,"output_index":0,"item":{"type":"message","role":"assistant","id":"msg_1"}}`,
		``,
		`event: response.output_item.added`,
		`data: {"type":"response.output_item.added","sequence_number":5,"output_index":1,"item":{"type":"function_call","id":"fc_1","name":"get_weather","call_id":"call_1"}}`,
		``,
		`event: response.function_call_arguments.delta`,
		`data: {"type":"response.function_call_arguments.delta","sequence_number":6,"output_index":1,"item_id":"fc_1","delta":"{\"ci"}`,
		``,
		`event: response.function_call_arguments.delta`,
		`data: {"type":"response.function_call_arguments.delta","sequence_number":7,"output_index":1,"item_id":"fc_1","delta":"ty\":\"Paris\"}"}`,
		``,
		`event: response.output_item.done`,
		`data: {"type":"response.output_item.done","sequence_number":8,"output_index":1,"item":{"type":"function_call","id":"fc_1","name":"get_weather","call_id":"call_1"}}`,
		``,
		`event: response.completed`,
		`data: {"type":"response.completed","sequence_number":9,"response":{"id":"resp_1","object":"response","model":"gpt-5","status":"completed","output":[{"type":"function_call","name":"get_weather","call_id":"call_1","arguments":"{\"city\":\"Paris\"}"}],"usage":{"input_tokens":7,"output_tokens":9,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":2}}}}`,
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

	resp, err := NewOpenAIResponses("").DecodeStream(strings.NewReader(sse), sink)
	if err != nil {
		t.Fatalf("DecodeStream: %v", err)
	}

	if strings.Join(textFrags, "") != "Hello, world" {
		t.Errorf("text fragments: got %q", textFrags)
	}
	if sawName != "get_weather" {
		t.Errorf("sink tool name: got %q", sawName)
	}
	if strings.Join(argFrags, "") != `{"city":"Paris"}` {
		t.Errorf("arg fragments: got %q", argFrags)
	}

	if resp.Model != "gpt-5" {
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
	if string(tb.Input) != `{"city":"Paris"}` || !json.Valid(tb.Input) {
		t.Errorf("assembled tool args: got %s", tb.Input)
	}
	if resp.Usage.InputTokens != 7 || resp.Usage.OutputTokens != 9 ||
		resp.Usage.CacheReadTokens != 4 || resp.Usage.ReasoningTokens != 2 {
		t.Errorf("usage: got %+v", resp.Usage)
	}
}

// EncodeStream must emit the documented event sequence and round-trip back
// through DecodeStream to an equivalent response.
func TestResponsesEncodeStreamRoundTrips(t *testing.T) {
	orig := &CanonicalResponse{
		Model:      "gpt-5",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Working on it."},
			{Kind: BlockToolUse, ToolID: "call_1", ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 5, OutputTokens: 6},
	}

	var buf strings.Builder
	if err := NewOpenAIResponses("").EncodeStream(orig, &buf, PacePolicy{Instant: true}); err != nil {
		t.Fatalf("EncodeStream: %v", err)
	}
	out := buf.String()

	for _, want := range []string{
		"event: response.created",
		"event: response.output_item.added",
		"event: response.output_text.delta",
		"event: response.function_call_arguments.delta",
		"event: response.completed",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in stream:\n%s", want, out)
		}
	}

	got, err := NewOpenAIResponses("").DecodeStream(strings.NewReader(out), func(Delta) {})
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

func TestResponsesInjectPrefixCacheReturnsRaw(t *testing.T) {
	raw := []byte(`{"model":"gpt-5","input":"hi"}`)
	req := &CanonicalRequest{Raw: raw}
	got := NewOpenAIResponses("").InjectPrefixCache(req, 3)
	if string(got) != string(raw) {
		t.Errorf("InjectPrefixCache: got %s, want raw passthrough", got)
	}
	if NewOpenAIResponses("").InjectPrefixCache(nil, 0) != nil {
		t.Errorf("InjectPrefixCache(nil): expected nil")
	}
}

func TestResponsesPricingUnknown(t *testing.T) {
	in, out, cr, cw, ok := NewOpenAIResponses("").Pricing("gpt-5")
	if ok {
		t.Errorf("Pricing ok: got true, want false")
	}
	if in != 0 || out != 0 || cr != 0 || cw != 0 {
		t.Errorf("Pricing values: got %v %v %v %v", in, out, cr, cw)
	}
}

func TestResponsesAdapterInterfaceSatisfied(t *testing.T) {
	var _ Adapter = NewOpenAIResponses("")
}
