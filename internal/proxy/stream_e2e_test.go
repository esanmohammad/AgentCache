package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// ---- streaming request bodies (tool-bearing -> routed to the live tool lane) ----
//
// openai-chat/responses/anthropic carry "stream":true in the body; gemini omits
// it and instead uses the :streamGenerateContent URL action.

const oaiChatStreamReq = `{"model":"gpt-4o","stream":true,"tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object"}}}],"messages":[
{"role":"user","content":"weather in Paris?"},
{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
{"role":"tool","tool_call_id":"c1","content":"18C"}]}`

const anthStreamReq = `{"model":"claude-opus-4-8","stream":true,"max_tokens":100,"tools":[{"name":"get_weather","description":"d","input_schema":{"type":"object"}}],"messages":[
{"role":"user","content":"weather in Paris?"},
{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"get_weather","input":{"city":"Paris"}}]},
{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"18C"}]}]}`

const gemStreamReq = `{"contents":[
{"role":"user","parts":[{"text":"weather in Paris?"}]},
{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"Paris"}}}]},
{"role":"user","parts":[{"functionResponse":{"name":"get_weather","response":{"temp":"18C"}}}]}],
"tools":[{"functionDeclarations":[{"name":"get_weather","description":"d","parameters":{"type":"object"}}]}]}`

const respStreamReq = `{"model":"gpt-4o","stream":true,"tools":[{"type":"function","name":"get_weather","description":"d","parameters":{"type":"object"}}],"input":[
{"type":"message","role":"user","content":[{"type":"input_text","text":"weather in Paris?"}]},
{"type":"function_call","name":"get_weather","arguments":"{\"city\":\"Paris\"}","call_id":"c1"},
{"type":"function_call_output","call_id":"c1","output":"18C"}]}`

// ---- upstream SSE fixtures (mirrors the adapter DecodeStream tests) ----

var oaiChatSSE = strings.Join([]string{
	`data: {"id":"x","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"}}]}`,
	`data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}`,
	`data: {"choices":[{"index":0,"delta":{"content":", world"}}]}`,
	`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}`,
	`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"Paris\"}"}}]}}]}`,
	`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":4}}}`,
	`data: [DONE]`,
}, "\n") + "\n"

var anthSSE = strings.Join([]string{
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

var gemSSE = strings.Join([]string{
	`data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]}}],"modelVersion":"gemini-3-flash"}`,
	``,
	`data: {"candidates":[{"content":{"role":"model","parts":[{"text":", world"}]}}]}`,
	``,
	`data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"Paris"}}}]}}]}`,
	``,
	`data: {"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":9,"cachedContentTokenCount":4,"thoughtsTokenCount":2}}`,
	``,
}, "\r\n")

var respSSE = strings.Join([]string{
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

// streamSummary is the client-visible, framing-independent content of a stream:
// what a consumer reconstructs by decoding it. Two streams are "content
// byte-equivalent" iff their summaries are equal.
type streamSummary struct {
	Model      string
	Text       string
	StopReason string
	ToolName   string
	ToolArgs   string
	Usage      provider.Usage
}

// summarize decodes an SSE body through the adapter and folds it to a summary.
func summarize(t *testing.T, ad provider.Adapter, body string) streamSummary {
	t.Helper()
	cr, err := ad.DecodeStream(strings.NewReader(body), func(provider.Delta) {})
	if err != nil {
		t.Fatalf("decode stream for summary: %v\nbody:\n%s", err, body)
	}
	s := streamSummary{Model: cr.Model, StopReason: cr.StopReason, Usage: cr.Usage}
	for _, b := range cr.Content {
		switch b.Kind {
		case provider.BlockText:
			s.Text += b.Text
		case provider.BlockToolUse:
			s.ToolName = b.ToolName
			s.ToolArgs = string(b.Input)
		}
	}
	return s
}

type streamCase struct {
	name    string
	make    func(u string) provider.Adapter
	path    string
	reqBody string
	setCred func(*http.Request)
	sse     string
}

// TestStreamingCaptureReplayAllProviders is the M8 acceptance test (PLAN.md §11,
// §19 M8 AC): for every wire format, a streaming miss is forwarded from upstream
// and captured, and a second identical request is served from cache by replaying
// a synthetic, provider-correct SSE stream whose client-visible content is
// byte-equivalent to the original — with no second upstream call.
func TestStreamingCaptureReplayAllProviders(t *testing.T) {
	cases := []streamCase{
		{"openai-chat", func(u string) provider.Adapter { return provider.NewOpenAIChat(u) },
			"/v1/chat/completions", oaiChatStreamReq, bearer, oaiChatSSE},
		{"anthropic", func(u string) provider.Adapter { return provider.NewAnthropic(u) },
			"/v1/messages", anthStreamReq, xAPIKey, anthSSE},
		{"gemini (URL-action stream)", func(u string) provider.Adapter { return provider.NewGemini(u) },
			"/v1beta/models/gemini-3-flash:streamGenerateContent?alt=sse&key=AIzaTEST", gemStreamReq, noCred, gemSSE},
		{"openai-responses", func(u string) provider.Adapter { return provider.NewOpenAIResponses(u) },
			"/v1/responses", respStreamReq, bearer, respSSE},
	}

	reg := provider.NewRegistry()
	counts := make(map[string]*int64, len(cases))
	for i := range cases {
		c := &cases[i]
		var n int64
		counts[c.name] = &n
		sse := c.sse
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			atomic.AddInt64(&n, 1)
			w.Header().Set("Content-Type", "text/event-stream")
			fl, _ := w.(http.Flusher)
			// Emit the stream in two writes with a flush between, so a non-streaming
			// proxy (one that buffered the whole body) would be observably wrong.
			half := len(sse) / 2
			_, _ = io.WriteString(w, sse[:half])
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(5 * time.Millisecond)
			_, _ = io.WriteString(w, sse[half:])
		}))
		t.Cleanup(up.Close)
		reg.Register(c.make(up.URL))
	}

	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	do := func(t *testing.T, c streamCase) *http.Response {
		t.Helper()
		req, err := http.NewRequest(http.MethodPost, srv.URL+c.path, strings.NewReader(c.reqBody))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		c.setCred(req)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ad := c.make("") // adapter for client-side decoding (no upstream needed)

			// 1) Miss: forwarded from upstream and captured.
			r1 := do(t, c)
			b1 := readBody(t, r1)
			if r1.StatusCode != http.StatusOK {
				t.Fatalf("miss: status=%d body=%s", r1.StatusCode, b1)
			}
			if got := r1.Header.Get("X-AgentCache"); got == "hit" {
				t.Fatalf("first streaming request unexpectedly a cache hit")
			}
			if ct := r1.Header.Get("Content-Type"); !strings.Contains(ct, "event-stream") {
				t.Fatalf("miss content-type = %q, want text/event-stream", ct)
			}
			missSummary := summarize(t, ad, b1)
			if missSummary.Text != "Hello, world" {
				t.Fatalf("miss assembled text = %q, want %q", missSummary.Text, "Hello, world")
			}
			if missSummary.ToolName != "get_weather" || missSummary.ToolArgs != `{"city":"Paris"}` {
				t.Fatalf("miss tool = %q args = %q", missSummary.ToolName, missSummary.ToolArgs)
			}

			// 2) Hit: replayed from cache as synthetic SSE; no second upstream call.
			r2 := do(t, c)
			b2 := readBody(t, r2)
			if r2.StatusCode != http.StatusOK {
				t.Fatalf("hit: status=%d body=%s", r2.StatusCode, b2)
			}
			if got := r2.Header.Get("X-AgentCache"); got != "hit" {
				t.Fatalf("second streaming request not a cache hit (X-AgentCache=%q); body=%s", got, b2)
			}
			if ct := r2.Header.Get("Content-Type"); !strings.Contains(ct, "event-stream") {
				t.Fatalf("hit content-type = %q, want text/event-stream", ct)
			}
			if got := atomic.LoadInt64(counts[c.name]); got != 1 {
				t.Fatalf("upstream calls = %d, want 1 (replay served from cache)", got)
			}

			// AC: client-visible content byte-equivalent between capture and replay.
			hitSummary := summarize(t, ad, b2)
			if hitSummary != missSummary {
				t.Fatalf("replay content differs from capture:\n miss=%+v\n hit =%+v", missSummary, hitSummary)
			}
		})
	}
}

// TestGeminiStreamKind verifies the URL-action stream classification: only
// :streamGenerateContent streams, and only ?alt=sse makes it SSE (the form the
// capture/replay lane reproduces); the default JSON-array form is isStream but
// not isSSE so the proxy passes it through uncached.
func TestGeminiStreamKind(t *testing.T) {
	var gem provider.Adapter = provider.NewGemini("")
	ad, ok := gem.(provider.StreamPath)
	if !ok {
		t.Fatal("Gemini adapter must implement provider.StreamPath")
	}
	cases := []struct {
		path, query         string
		wantStream, wantSSE bool
	}{
		{"/v1beta/models/gemini-3-flash:streamGenerateContent", "alt=sse", true, true},
		{"/v1beta/models/gemini-3.1-pro:streamGenerateContent", "alt=sse&key=x", true, true},
		{"/v1beta/models/gemini-3-flash:streamGenerateContent", "", true, false}, // default array form
		{"/v1beta/models/gemini-3-flash:streamGenerateContent", "key=x", true, false},
		{"/v1beta/models/gemini-3-flash:generateContent", "", false, false},
		{"/v1beta/models/gemini-3-flash:generateContent", "alt=sse", false, false}, // unary, alt irrelevant
		{"/v1beta/models/gemini-3-flash", "", false, false},
		{"/v1/chat/completions", "", false, false},
		{"/v1beta/models/streamGenerateContent-model:generateContent", "", false, false},
	}
	for _, c := range cases {
		gotStream, gotSSE := ad.StreamKind(c.path, c.query)
		if gotStream != c.wantStream || gotSSE != c.wantSSE {
			t.Errorf("StreamKind(%q,%q) = (%v,%v), want (%v,%v)", c.path, c.query, gotStream, gotSSE, c.wantStream, c.wantSSE)
		}
	}
}

// TestStreamMissForwardsBytesAfterDone is a regression test for the truncation
// defect found in M8 review: openai-chat's DecodeStream stops reading at
// `data: [DONE]`, so without a final drain the client would lose any frames the
// upstream emits afterward. The upstream here flushes in tiny fragments and
// emits a trailing comment line after [DONE]; the client must receive every byte.
func TestStreamMissForwardsBytesAfterDone(t *testing.T) {
	const afterDone = ": keep-alive trailing comment\n\n"
	body := oaiChatSSE + afterDone

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		for i := 0; i < len(body); i += 7 { // tiny fragments across many Reads
			end := i + 7
			if end > len(body) {
				end = len(body)
			}
			_, _ = io.WriteString(w, body[i:end])
			if fl != nil {
				fl.Flush()
			}
		}
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(oaiChatStreamReq))
	req.Header.Set("Content-Type", "application/json")
	bearer(req)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	got := readBody(t, resp)
	if got != body {
		t.Fatalf("client did not receive the full upstream stream: got %d bytes, want %d bytes\n--- got ---\n%q\n--- want ---\n%q", len(got), len(body), got, body)
	}
}

// TestGeminiArrayStreamPassthrough verifies that a Gemini :streamGenerateContent
// request WITHOUT ?alt=sse (the default JSON-array transport) is passed straight
// through uncached, rather than captured and replayed as SSE (which would
// mis-frame the response on a cache hit). Two identical requests must both reach
// upstream and both return the array verbatim.
func TestGeminiArrayStreamPassthrough(t *testing.T) {
	const arrayBody = `[{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello, world"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2},"modelVersion":"gemini-3-flash"}]`

	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, arrayBody)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewGemini(up.URL))
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeLive}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	// Default array transport: no alt=sse. Tool-bearing body routes to the (live)
	// tool lane, proving even a live lane does not capture/replay this form.
	path := "/v1beta/models/gemini-3-flash:streamGenerateContent?key=AIzaTEST"
	do := func() *http.Response {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+path, strings.NewReader(gemStreamReq))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	for i := 0; i < 2; i++ {
		resp := do()
		got := readBody(t, resp)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("req %d: status=%d body=%s", i, resp.StatusCode, got)
		}
		if got != arrayBody {
			t.Fatalf("req %d: array body not passed through verbatim:\n got %q\nwant %q", i, got, arrayBody)
		}
		if cs := resp.Header.Get("X-AgentCache"); cs == "hit" {
			t.Fatalf("req %d: array stream must never be served from cache (X-AgentCache=%q)", i, cs)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "application/json") {
			t.Fatalf("req %d: content-type = %q, want application/json (verbatim)", i, ct)
		}
	}
	if n := atomic.LoadInt64(&calls); n != 2 {
		t.Fatalf("upstream calls = %d, want 2 (array streams are never cached)", n)
	}
}
