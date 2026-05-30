package proxy

import (
	"bytes"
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
	"agentcache/internal/redact"
)

// oaiToolReqWithEmail is a tool-bearing openai-chat request (routes to the live
// tool lane) whose user content carries an email — the only field that varies
// between the two test calls.
func oaiToolReqWithEmail(email string) string {
	return `{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object"}}}],"messages":[` +
		`{"role":"user","content":"email me at ` + email + ` about weather in Paris?"},` +
		`{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},` +
		`{"role":"tool","tool_call_id":"c1","content":"18C"}]}`
}

const oaiRespWithEmail = `{"id":"c","object":"chat.completion","created":1,"model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"It is 18C; we will email alice@example.com"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`

// dump returns a copy of the memKV contents for assertions.
func (k *memKV) dump() map[string][]byte {
	k.mu.Lock()
	defer k.mu.Unlock()
	out := make(map[string][]byte, len(k.m))
	for key, v := range k.m {
		out[key] = append([]byte(nil), v...)
	}
	return out
}

// TestRedactionEndToEnd proves the full M18 redaction wiring:
//   - the upstream receives the TRUE (unscrubbed) request body;
//   - the client receives the TRUE upstream response on a miss;
//   - the cache stores only a SCRUBBED copy;
//   - two requests differing ONLY in PII share a cache key, so the second is a hit
//     (one upstream call) and the served (scrubbed) copy carries neither email.
func TestRedactionEndToEnd(t *testing.T) {
	var calls int64
	var lastUpstreamBody atomic.Value // string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt64(&calls, 1)
		b, _ := io.ReadAll(r.Body)
		lastUpstreamBody.Store(string(b))
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiRespWithEmail)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	red, err := redact.New(true, false, false, false, nil, "") // emails only
	if err != nil {
		t.Fatal(err)
	}
	h.SetRedactor(red)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	post := func(body string) (state, client string) {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer sk-test")
		resp, derr := http.DefaultClient.Do(req)
		if derr != nil {
			t.Fatal(derr)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.Header.Get("X-AgentCache"), string(b)
	}

	// Request 1 (alice): miss.
	state1, client1 := post(oaiToolReqWithEmail("alice@example.com"))
	if state1 != "miss" {
		t.Fatalf("first request state = %q, want miss", state1)
	}
	// Upstream got the TRUE request (the real email), not a scrubbed one.
	if ub, _ := lastUpstreamBody.Load().(string); !strings.Contains(ub, "alice@example.com") {
		t.Errorf("upstream must receive the true request body; got: %s", ub)
	}
	// Client got the TRUE upstream response on the miss.
	if !strings.Contains(client1, "alice@example.com") {
		t.Errorf("client must receive the true upstream response on a miss; got: %s", client1)
	}
	// The CACHE stored only a scrubbed copy — no email anywhere in the KV.
	for k, v := range kv.dump() {
		if bytes.Contains(v, []byte("alice@example.com")) {
			t.Errorf("cache stored PII under %q: %s", k, v)
		}
	}

	// Request 2 (bob) — differs ONLY in the email. After scrubbing it keys the same
	// as request 1, so it must be a HIT served from cache (no second upstream call).
	state2, client2 := post(oaiToolReqWithEmail("bob@elsewhere.org"))
	if state2 != "hit" {
		t.Errorf("second (PII-only-different) request state = %q, want hit (shared key)", state2)
	}
	if n := atomic.LoadInt64(&calls); n != 1 {
		t.Errorf("upstream calls = %d, want 1 (the second request must hit the cache)", n)
	}
	// The hit serves the scrubbed stored copy: neither caller's email appears.
	if strings.Contains(client2, "alice@example.com") || strings.Contains(client2, "bob@elsewhere.org") {
		t.Errorf("a cache hit under redaction must serve the scrubbed copy; got: %s", client2)
	}
}
