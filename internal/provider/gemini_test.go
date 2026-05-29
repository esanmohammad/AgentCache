package provider

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestNewGeminiUpstreamDefault(t *testing.T) {
	if got := NewGemini("").Upstream(); got != "https://generativelanguage.googleapis.com" {
		t.Fatalf("empty upstream: got %q, want default", got)
	}
	if got := NewGemini("http://localhost:9000").Upstream(); got != "http://localhost:9000" {
		t.Fatalf("explicit upstream: got %q", got)
	}
}

func TestGeminiNameAndRoutes(t *testing.T) {
	a := NewGemini("")
	if a.Name() != Gemini {
		t.Fatalf("Name: got %q, want %q", a.Name(), Gemini)
	}
	routes := a.Routes()
	if len(routes) != 1 {
		t.Fatalf("Routes: got %d, want 1", len(routes))
	}
	if routes[0].Method != "POST" || routes[0].Path != "/v1beta/models/*" {
		t.Fatalf("Routes: got %+v", routes[0])
	}
}

func TestGeminiModelFromPath(t *testing.T) {
	cases := map[string]string{
		"/v1beta/models/gemini-3-flash:generateContent":               "gemini-3-flash",
		"/v1beta/models/gemini-3.1-pro-preview:generateContent":       "gemini-3.1-pro-preview",
		"/v1beta/models/gemini-3-flash:streamGenerateContent":         "gemini-3-flash",
		"/v1beta/models/gemini-2.5-flash":                             "gemini-2.5-flash",
		"/v1beta/models/gemini-3-flash:streamGenerateContent?alt=sse": "gemini-3-flash",
		"/v1/completions": "",
		"":                "",
	}
	a := NewGemini("")
	for path, want := range cases {
		if got := a.ModelFromPath(path); got != want {
			t.Errorf("ModelFromPath(%q): got %q, want %q", path, got, want)
		}
	}
}

func TestGeminiParseRequest(t *testing.T) {
	body := []byte(`{
		"systemInstruction": {"parts": [{"text": "You are helpful."}]},
		"contents": [
			{"role": "user", "parts": [{"text": "What is the weather in Paris?"}]},
			{"role": "model", "parts": [
				{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
			]},
			{"role": "user", "parts": [
				{"functionResponse": {"name": "get_weather", "response": {"temp": "18C", "sky": "sunny"}}}
			]}
		],
		"tools": [
			{"functionDeclarations": [
				{"name": "get_weather", "description": "Get current weather",
				 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
			]}
		],
		"generationConfig": {
			"temperature": 0.2,
			"topP": 0.9,
			"maxOutputTokens": 256,
			"stopSequences": ["\n\n", "END"]
		}
	}`)

	a := NewGemini("")
	req, err := a.ParseRequest(body)
	if err != nil {
		t.Fatalf("ParseRequest: %v", err)
	}

	if req.Provider != Gemini {
		t.Errorf("Provider: got %q", req.Provider)
	}
	// Model must NOT be set from the body (it lives in the URL).
	if req.Model != "" {
		t.Errorf("Model: got %q, want empty (set by ModelFromPath)", req.Model)
	}
	// Stream must stay false (signaled by URL action, not body).
	if req.Params.Stream {
		t.Errorf("Stream: got true, want false")
	}

	// System.
	if len(req.System) != 1 || req.System[0].Kind != BlockText || req.System[0].Text != "You are helpful." {
		t.Errorf("System: got %+v", req.System)
	}

	// Messages: user, model(tool_use), user(tool_result).
	if len(req.Messages) != 3 {
		t.Fatalf("Messages: got %d, want 3", len(req.Messages))
	}

	user := req.Messages[0]
	if user.Role != RoleUser || len(user.Content) != 1 || user.Content[0].Text != "What is the weather in Paris?" {
		t.Errorf("user message: got %+v", user)
	}

	asst := req.Messages[1]
	if asst.Role != RoleAssistant {
		t.Errorf("assistant role: got %q (model -> assistant)", asst.Role)
	}
	if len(asst.Content) != 1 {
		t.Fatalf("assistant blocks: got %d, want 1", len(asst.Content))
	}
	tu := asst.Content[0]
	if tu.Kind != BlockToolUse || tu.ToolName != "get_weather" {
		t.Errorf("tool_use block: got %+v", tu)
	}
	if string(tu.Input) != `{"city":"Paris"}` {
		t.Errorf("tool_use input: got %s", tu.Input)
	}

	toolMsg := req.Messages[2]
	if toolMsg.Role != RoleUser || len(toolMsg.Content) != 1 {
		t.Fatalf("tool_result message: got %+v", toolMsg)
	}
	tr := toolMsg.Content[0]
	if tr.Kind != BlockToolResult || tr.ToolName != "get_weather" {
		t.Errorf("tool_result block: got %+v", tr)
	}
	if !strings.Contains(tr.Content, `"temp":"18C"`) || !strings.Contains(tr.Content, `"sky":"sunny"`) {
		t.Errorf("tool_result content: got %q", tr.Content)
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
	if len(req.Params.Stop) != 2 || req.Params.Stop[0] != "\n\n" || req.Params.Stop[1] != "END" {
		t.Errorf("Stop: got %#v", req.Params.Stop)
	}

	// Raw preserved.
	if len(req.Raw) != len(body) {
		t.Errorf("Raw not preserved: got %d bytes", len(req.Raw))
	}
}

func TestGeminiParseResponse(t *testing.T) {
	body := []byte(`{
		"candidates": [
			{"content": {"role": "model", "parts": [{"text": "Hello there!"}]}, "finishReason": "STOP", "index": 0}
		],
		"usageMetadata": {
			"promptTokenCount": 12,
			"candidatesTokenCount": 5,
			"cachedContentTokenCount": 8,
			"thoughtsTokenCount": 3,
			"totalTokenCount": 17
		},
		"modelVersion": "gemini-3-flash"
	}`)

	resp, err := NewGemini("").ParseResponse(body)
	if err != nil {
		t.Fatalf("ParseResponse: %v", err)
	}

	if resp.Model != "gemini-3-flash" {
		t.Errorf("Model: got %q", resp.Model)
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

func TestGeminiParseResponseFunctionCallForcesToolUse(t *testing.T) {
	// Gemini reports finishReason STOP even when the turn ends in a functionCall;
	// the presence of a tool_use block must override to "tool_use".
	body := []byte(`{
		"candidates": [
			{"content": {"role": "model", "parts": [
				{"functionCall": {"name": "lookup", "args": {"q": "x"}}}
			]}, "finishReason": "STOP"}
		],
		"modelVersion": "gemini-3-flash"
	}`)

	resp, err := NewGemini("").ParseResponse(body)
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
	if b.ToolName != "lookup" || string(b.Input) != `{"q":"x"}` {
		t.Errorf("tool_use block: got %+v", b)
	}
}

func TestGeminiParseResponseRejectsStreamingForms(t *testing.T) {
	// A JSON array of chunks (top-level array) must be rejected so the proxy
	// falls back to verbatim passthrough.
	arr := []byte(`[{"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}]`)
	if _, err := NewGemini("").ParseResponse(arr); err == nil {
		t.Errorf("ParseResponse(array): expected error, got nil")
	}
	// SSE "data:" text must also be rejected.
	sse := []byte("data: {\"candidates\":[]}\r\n\r\n")
	if _, err := NewGemini("").ParseResponse(sse); err == nil {
		t.Errorf("ParseResponse(SSE): expected error, got nil")
	}
}

func TestGeminiFinishReasonMappings(t *testing.T) {
	cases := map[string]string{
		"STOP":               "stop",
		"MAX_TOKENS":         "length",
		"SAFETY":             "safety",
		"RECITATION":         "safety",
		"PROHIBITED_CONTENT": "safety",
		"":                   "",
		"WEIRD":              "WEIRD",
	}
	for in, want := range cases {
		if got := normalizeGeminiFinishReason(in, nil); got != want {
			t.Errorf("normalize(%q): got %q, want %q", in, got, want)
		}
	}
	round := map[string]string{
		"stop":     "STOP",
		"tool_use": "STOP",
		"length":   "MAX_TOKENS",
		"safety":   "SAFETY",
		"":         "STOP",
	}
	for in, want := range round {
		if got := denormalizeGeminiFinishReason(in); got != want {
			t.Errorf("denormalize(%q): got %q, want %q", in, got, want)
		}
	}
}

func TestGeminiEncodeResponseReparses(t *testing.T) {
	resp := &CanonicalResponse{
		Model:      "gemini-3-flash",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Calling a tool now."},
			{Kind: BlockToolUse, ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 10, OutputTokens: 4, CacheReadTokens: 2, ReasoningTokens: 1},
	}

	out, err := NewGemini("").EncodeResponse(resp)
	if err != nil {
		t.Fatalf("EncodeResponse: %v", err)
	}
	if !json.Valid(out) {
		t.Fatalf("EncodeResponse output is not valid JSON: %s", out)
	}

	// Re-parse via the adapter for a true round-trip.
	got, err := NewGemini("").ParseResponse(out)
	if err != nil {
		t.Fatalf("re-parse: %v", err)
	}
	if got.Model != "gemini-3-flash" {
		t.Errorf("model: got %q", got.Model)
	}
	if got.StopReason != "tool_use" {
		t.Errorf("stop reason: got %q", got.StopReason)
	}
	if len(got.Content) != 2 {
		t.Fatalf("content: got %d blocks", len(got.Content))
	}
	if got.Content[0].Kind != BlockText || got.Content[0].Text != "Calling a tool now." {
		t.Errorf("text block: got %+v", got.Content[0])
	}
	tb := got.Content[1]
	if tb.Kind != BlockToolUse || tb.ToolName != "get_weather" || string(tb.Input) != `{"city":"Paris"}` {
		t.Errorf("tool block: got %+v", tb)
	}
	if got.Usage.InputTokens != 10 || got.Usage.OutputTokens != 4 || got.Usage.CacheReadTokens != 2 || got.Usage.ReasoningTokens != 1 {
		t.Errorf("usage: got %+v", got.Usage)
	}

	// finishReason on the wire must be the Gemini vocabulary.
	if !strings.Contains(string(out), `"finishReason":"STOP"`) {
		t.Errorf("expected wire finishReason STOP, got %s", out)
	}
}

func TestGeminiDecodeStreamSSE(t *testing.T) {
	// SSE "data:" framing with \r\n\r\n separators: two text chunks, then a
	// functionCall chunk, then a final chunk with finishReason + usage.
	sse := strings.Join([]string{
		`data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]}}],"modelVersion":"gemini-3-flash"}`,
		``,
		`data: {"candidates":[{"content":{"role":"model","parts":[{"text":", world"}]}}]}`,
		``,
		`data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"Paris"}}}]}}]}`,
		``,
		`data: {"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":9,"cachedContentTokenCount":4,"thoughtsTokenCount":2}}`,
		``,
	}, "\r\n")

	var textFrags []string
	var sawName string
	var argFrags []string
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

	resp, err := NewGemini("").DecodeStream(strings.NewReader(sse), sink)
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

	if resp.Model != "gemini-3-flash" {
		t.Errorf("model: got %q", resp.Model)
	}
	// functionCall present -> tool_use overrides STOP.
	if resp.StopReason != "tool_use" {
		t.Errorf("stop reason: got %q, want tool_use", resp.StopReason)
	}
	if len(resp.Content) != 2 {
		t.Fatalf("content blocks: got %d, want 2", len(resp.Content))
	}
	if resp.Content[0].Kind != BlockText || resp.Content[0].Text != "Hello, world" {
		t.Errorf("text block: got %+v", resp.Content[0])
	}
	tb := resp.Content[1]
	if tb.Kind != BlockToolUse || tb.ToolName != "get_weather" || string(tb.Input) != `{"city":"Paris"}` {
		t.Errorf("tool block: got %+v", tb)
	}
	// Last usageMetadata wins.
	if resp.Usage.InputTokens != 7 || resp.Usage.OutputTokens != 9 || resp.Usage.CacheReadTokens != 4 || resp.Usage.ReasoningTokens != 2 {
		t.Errorf("usage: got %+v", resp.Usage)
	}
}

func TestGeminiDecodeStreamJSONArray(t *testing.T) {
	// Top-level JSON array form (no SSE framing).
	arr := `[
		{"candidates":[{"content":{"role":"model","parts":[{"text":"Hi "}]}}],"modelVersion":"gemini-3-flash"},
		{"candidates":[{"content":{"role":"model","parts":[{"text":"there"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}
	]`

	resp, err := NewGemini("").DecodeStream(strings.NewReader(arr), func(Delta) {})
	if err != nil {
		t.Fatalf("DecodeStream(array): %v", err)
	}
	if resp.Model != "gemini-3-flash" {
		t.Errorf("model: got %q", resp.Model)
	}
	if resp.StopReason != "stop" {
		t.Errorf("stop reason: got %q", resp.StopReason)
	}
	if len(resp.Content) != 1 || resp.Content[0].Text != "Hi there" {
		t.Errorf("content: got %+v", resp.Content)
	}
	if resp.Usage.InputTokens != 3 || resp.Usage.OutputTokens != 2 {
		t.Errorf("usage: got %+v", resp.Usage)
	}
}

func TestGeminiEncodeStreamRoundTrips(t *testing.T) {
	orig := &CanonicalResponse{
		Model:      "gemini-3-flash",
		StopReason: "tool_use",
		Content: []Block{
			{Kind: BlockText, Text: "Working on it."},
			{Kind: BlockToolUse, ToolName: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)},
		},
		Usage: Usage{InputTokens: 5, OutputTokens: 6},
	}

	var buf strings.Builder
	if err := NewGemini("").EncodeStream(orig, &buf, PacePolicy{Instant: true}); err != nil {
		t.Fatalf("EncodeStream: %v", err)
	}
	out := buf.String()

	if !strings.HasPrefix(out, "data: ") {
		t.Errorf("missing SSE data: prefix: %s", out)
	}
	if !strings.HasSuffix(out, "\r\n\r\n") {
		t.Errorf("missing SSE chunk terminator: %q", out)
	}

	// Feed the synthetic stream back through DecodeStream; it must reconstruct an
	// equivalent response.
	got, err := NewGemini("").DecodeStream(strings.NewReader(out), func(Delta) {})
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

func TestGeminiInjectPrefixCacheReturnsRaw(t *testing.T) {
	raw := []byte(`{"contents":[]}`)
	req := &CanonicalRequest{Raw: raw}
	got := NewGemini("").InjectPrefixCache(req, 3)
	if string(got) != string(raw) {
		t.Errorf("InjectPrefixCache: got %s, want raw passthrough", got)
	}
	if NewGemini("").InjectPrefixCache(nil, 0) != nil {
		t.Errorf("InjectPrefixCache(nil): expected nil")
	}
}

func TestGeminiPricingUnknown(t *testing.T) {
	in, out, cr, cw, ok := NewGemini("").Pricing("gemini-3-flash")
	if ok {
		t.Errorf("Pricing ok: got true, want false")
	}
	if in != 0 || out != 0 || cr != 0 || cw != 0 {
		t.Errorf("Pricing values: got %v %v %v %v", in, out, cr, cw)
	}
}

func TestGeminiAdapterInterfaceSatisfied(t *testing.T) {
	var _ Adapter = NewGemini("")
}
