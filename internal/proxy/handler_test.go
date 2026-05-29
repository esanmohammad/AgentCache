package proxy

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// memKV is an in-memory store.KV for tests.
type memKV struct {
	mu sync.Mutex
	m  map[string][]byte
}

func newMemKV() *memKV { return &memKV{m: map[string][]byte{}} }

var _ store.KV = (*memKV)(nil)

func (k *memKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}

func (k *memKV) Set(_ context.Context, key string, val []byte, _ time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.m[key] = append([]byte(nil), val...)
	return nil
}

func (k *memKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

const upstreamBody = `{"id":"chatcmpl-x","object":"chat.completion","created":1,"model":"gpt-4o",` +
	`"choices":[{"index":0,"message":{"role":"assistant","content":"It is 18C in Paris."},"finish_reason":"stop"}],` +
	`"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`

// toolRequest is a tool-bearing request (tools defined + trailing tool_result),
// which the classifier routes to the live tool path.
const toolRequest = `{"model":"gpt-4o","messages":[
	{"role":"user","content":"weather in Paris?"},
	{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
	{"role":"tool","tool_call_id":"call_1","content":"18C"}
],"tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object"}}}]}`

// plainRequest has no tools, so the classifier routes it to the (unregistered,
// shadow) semantic path — it must pass straight through.
const plainRequest = `{"model":"gpt-4o","messages":[{"role":"user","content":"just say hi"}]}`

// testProxy spins up a fake upstream and a proxy in front of it, returning the
// proxy URL and a pointer to the upstream call counter.
func testProxy(t *testing.T) (proxyURL string, upstreamCalls *int64) {
	t.Helper()

	var calls int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt64(&calls, 1)
		time.Sleep(30 * time.Millisecond) // widen the window so coalescing is observable
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(upstream.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(upstream.URL))

	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	cls := classifier.New(modes)

	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, auth.NewPassthrough(), cls, paths, coalesce.New(), obs.NewMetrics(), log)

	r := chi.NewRouter()
	h.Mount(r)
	srv := httptest.NewServer(r)
	t.Cleanup(srv.Close)

	return srv.URL, &calls
}

func post(t *testing.T, url, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer sk-test")
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func readBody(t *testing.T, resp *http.Response) string {
	t.Helper()
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestMissPassthroughFidelity: a request that does not hit a live path is
// proxied and the upstream bytes are returned verbatim ("proxied == direct").
func TestMissPassthroughFidelity(t *testing.T) {
	url, calls := testProxy(t)

	resp := post(t, url, plainRequest)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got := resp.Header.Get("X-AgentCache"); got == "hit" {
		t.Fatalf("X-AgentCache = %q, want miss/passthrough", got)
	}
	if body := readBody(t, resp); body != upstreamBody {
		t.Fatalf("passthrough body not byte-identical to upstream:\n got=%s\nwant=%s", body, upstreamBody)
	}
	if n := atomic.LoadInt64(calls); n != 1 {
		t.Fatalf("upstream calls = %d, want 1", n)
	}
}

// TestToolExactHit: the second identical tool-bearing request is served from
// cache without a second upstream call.
func TestToolExactHit(t *testing.T) {
	url, calls := testProxy(t)

	r1 := post(t, url, toolRequest)
	if r1.StatusCode != http.StatusOK || r1.Header.Get("X-AgentCache") != "miss" {
		t.Fatalf("first request: status=%d cache=%q, want 200 miss", r1.StatusCode, r1.Header.Get("X-AgentCache"))
	}
	_ = readBody(t, r1)

	r2 := post(t, url, toolRequest)
	if r2.StatusCode != http.StatusOK {
		t.Fatalf("second request status = %d, want 200", r2.StatusCode)
	}
	if got := r2.Header.Get("X-AgentCache"); got != "hit" {
		t.Fatalf("second request X-AgentCache = %q, want hit", got)
	}
	// The hit is the canonical response re-encoded; assert the content survives.
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(readBody(t, r2)), &parsed); err != nil {
		t.Fatalf("hit body not valid completion JSON: %v", err)
	}
	if len(parsed.Choices) == 0 || parsed.Choices[0].Message.Content != "It is 18C in Paris." {
		t.Fatalf("hit content mismatch: %+v", parsed)
	}
	if n := atomic.LoadInt64(calls); n != 1 {
		t.Fatalf("upstream calls = %d, want 1 (second served from cache)", n)
	}
}

// TestCoalesce: N concurrent identical requests collapse to one upstream call.
func TestCoalesce(t *testing.T) {
	url, calls := testProxy(t)

	const n = 20
	var wg sync.WaitGroup
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func() {
			defer wg.Done()
			resp := post(t, url, toolRequest)
			_ = readBody(t, resp)
		}()
	}
	wg.Wait()

	if got := atomic.LoadInt64(calls); got != 1 {
		t.Fatalf("upstream calls = %d, want 1 (coalesced)", got)
	}
}
