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

// Tool-bearing requests (tools defined + a trailing tool result) so the
// classifier routes each to the live tool path. Each is in its provider's
// native wire format. Backtick literals keep the embedded \" escapes intact
// (function-call arguments are themselves JSON strings on the wire).

const oaiChatReq = `{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object"}}}],"messages":[
{"role":"user","content":"weather in Paris?"},
{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
{"role":"tool","tool_call_id":"c1","content":"18C"}]}`

const oaiChatResp = `{"id":"chatcmpl-x","object":"chat.completion","created":1,"model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"openai-chat ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`

const anthReq = `{"model":"claude-opus-4-8","max_tokens":100,"tools":[{"name":"get_weather","description":"d","input_schema":{"type":"object"}}],"messages":[
{"role":"user","content":"weather in Paris?"},
{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"get_weather","input":{"city":"Paris"}}]},
{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"18C"}]}]}`

const anthResp = `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-4-8","content":[{"type":"text","text":"anthropic ok"}],"stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":3}}`

const gemReq = `{"contents":[
{"role":"user","parts":[{"text":"weather in Paris?"}]},
{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"Paris"}}}]},
{"role":"user","parts":[{"functionResponse":{"name":"get_weather","response":{"temp":"18C"}}}]}],
"tools":[{"functionDeclarations":[{"name":"get_weather","description":"d","parameters":{"type":"object"}}]}]}`

const gemResp = `{"candidates":[{"content":{"role":"model","parts":[{"text":"gemini ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":2,"totalTokenCount":13},"modelVersion":"gemini-3-flash"}`

const respReq = `{"model":"gpt-4o","tools":[{"type":"function","name":"get_weather","description":"d","parameters":{"type":"object"}}],"input":[
{"type":"message","role":"user","content":[{"type":"input_text","text":"weather in Paris?"}]},
{"type":"function_call","name":"get_weather","arguments":"{\"city\":\"Paris\"}","call_id":"c1"},
{"type":"function_call_output","call_id":"c1","output":"18C"}]}`

const respResp = `{"id":"resp_1","object":"response","model":"gpt-4o","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"responses ok"}]}],"usage":{"input_tokens":12,"output_tokens":3}}`

type provCase struct {
	name         string
	make         func(upstream string) provider.Adapter
	path         string
	reqBody      string
	setCred      func(*http.Request)
	upstreamResp string
	wantContent  string
}

func bearer(r *http.Request)  { r.Header.Set("Authorization", "Bearer sk-test") }
func xAPIKey(r *http.Request) { r.Header.Set("x-api-key", "sk-ant-test") }
func noCred(*http.Request)    {}

// TestEndToEndAllProviders proves the core claim: a client that points its
// base-URL at the proxy gets transparent caching across every wire protocol —
// openai-chat (ADK via LiteLlm), anthropic (ADK via Claude), gemini (ADK
// native) and openai-responses — each authenticating in its own way. The first
// request is a miss proxied to the upstream; the second identical request is
// served from cache with byte-perfect replay and no second upstream call.
func TestEndToEndAllProviders(t *testing.T) {
	cases := []provCase{
		{"openai-chat (ADK via LiteLlm)", func(u string) provider.Adapter { return provider.NewOpenAIChat(u) },
			"/v1/chat/completions", oaiChatReq, bearer, oaiChatResp, "openai-chat ok"},
		{"anthropic (ADK via Claude)", func(u string) provider.Adapter { return provider.NewAnthropic(u) },
			"/v1/messages", anthReq, xAPIKey, anthResp, "anthropic ok"},
		{"gemini (ADK native)", func(u string) provider.Adapter { return provider.NewGemini(u) },
			"/v1beta/models/gemini-3-flash:generateContent?key=AIzaTEST", gemReq, noCred, gemResp, "gemini ok"},
		{"openai-responses", func(u string) provider.Adapter { return provider.NewOpenAIResponses(u) },
			"/v1/responses", respReq, bearer, respResp, "responses ok"},
	}

	reg := provider.NewRegistry()
	counts := make(map[string]*int64, len(cases))
	for i := range cases {
		c := &cases[i]
		var n int64
		counts[c.name] = &n
		respBody := c.upstreamResp
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			atomic.AddInt64(&n, 1)
			time.Sleep(15 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, respBody)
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

	do := func(t *testing.T, c provCase) *http.Response {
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
			r1 := do(t, c)
			b1 := readBody(t, r1)
			if r1.StatusCode != http.StatusOK {
				t.Fatalf("miss: status=%d body=%s", r1.StatusCode, b1)
			}
			if r1.Header.Get("X-AgentCache") == "hit" {
				t.Fatalf("first request unexpectedly served from cache")
			}

			r2 := do(t, c)
			b2 := readBody(t, r2)
			if r2.StatusCode != http.StatusOK {
				t.Fatalf("hit: status=%d body=%s", r2.StatusCode, b2)
			}
			if got := r2.Header.Get("X-AgentCache"); got != "hit" {
				t.Fatalf("second request not a cache hit (X-AgentCache=%q); body=%s", got, b2)
			}
			if !strings.Contains(b2, c.wantContent) {
				t.Fatalf("hit body missing %q:\n%s", c.wantContent, b2)
			}
			if got := atomic.LoadInt64(counts[c.name]); got != 1 {
				t.Fatalf("upstream calls = %d, want 1 (second served from cache)", got)
			}
		})
	}
}

// TestEndToEndMissingCredentialUnauthorized: a request with no provider
// credential anywhere is rejected before any upstream call.
func TestEndToEndMissingCredentialUnauthorized(t *testing.T) {
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		_, _ = io.WriteString(w, oaiChatResp)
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

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(oaiChatReq))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = readBody(t, resp)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("status = %d, want 401", resp.StatusCode)
	}
	if atomic.LoadInt64(&calls) != 0 {
		t.Fatalf("upstream was called %d times for an unauthorized request, want 0", calls)
	}
}
