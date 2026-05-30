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
	"agentcache/internal/cache/validity"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// truncated / soft-error / normal openai-chat responses to the same tool-bearing
// request (oaiChatReq, routed to the live tool lane).
const oaiChatRespTruncated = `{"id":"c","object":"chat.completion","created":1,"model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"partial..."},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`

const oaiChatRespSoftErr = `{"error":{"message":"upstream overloaded","type":"server_error"}}`

// validityHarness builds a proxy with the tool lane live and a gate, in front of
// a fake upstream returning respBody. It returns the test server + upstream call counter.
func validityHarness(t *testing.T, respBody string, gate *validity.Gate) (*httptest.Server, *int64) {
	t.Helper()
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, respBody)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	if gate != nil {
		h.SetCacheGate(gate)
	}
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv, &calls
}

func postOAI(t *testing.T, url string) (string, string) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(oaiChatReq))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer sk-test")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.Header.Get("X-AgentCache"), string(b)
}

// TestValidityGateBlocksPoisoning: a truncated / soft-error response is served to
// the client but NEVER cached, so an identical second request re-hits upstream.
func TestValidityGateBlocksPoisoning(t *testing.T) {
	gate := validity.New(true, true, true, true)

	for _, tc := range []struct {
		name string
		body string
	}{
		{"truncated", oaiChatRespTruncated},
		{"soft_error", oaiChatRespSoftErr},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := validityHarness(t, tc.body, gate)
			// First request: forwarded to the client, not cached.
			_, b1 := postOAI(t, srv.URL)
			if !strings.Contains(b1, "partial") && !strings.Contains(b1, "overloaded") {
				t.Fatalf("client did not receive the upstream body: %q", b1)
			}
			// Second identical request: must re-hit upstream (proves not cached).
			postOAI(t, srv.URL)
			if n := atomic.LoadInt64(calls); n != 2 {
				t.Errorf("upstream calls = %d, want 2 (the unsafe response must not be cached/replayed)", n)
			}
		})
	}
}

// TestValidityGateDoesNotOverReject: a normal (finish_reason=stop) response caches,
// so the second identical request is a hit with exactly one upstream call.
func TestValidityGateDoesNotOverReject(t *testing.T) {
	gate := validity.New(true, true, true, true)
	srv, calls := validityHarness(t, oaiChatResp, gate)

	state1, _ := postOAI(t, srv.URL)
	if state1 != "miss" {
		t.Fatalf("first request X-AgentCache = %q, want miss", state1)
	}
	state2, _ := postOAI(t, srv.URL)
	if state2 != "hit" {
		t.Fatalf("second request X-AgentCache = %q, want hit (normal response must cache)", state2)
	}
	if n := atomic.LoadInt64(calls); n != 1 {
		t.Errorf("upstream calls = %d, want 1 (second served from cache)", n)
	}
}
