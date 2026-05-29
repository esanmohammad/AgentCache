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
	"agentcache/internal/cache/semantic"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/embed"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// A plain (tool-less) chat request routes to the semantic lane.
const plainChat = `{"model":"gpt-4o","messages":[{"role":"user","content":"what is the capital of France"}]}`

// TestSemanticLiveHitThroughProxy drives a non-tool request through the full
// proxy with the semantic lane in LIVE mode: the first call misses and is
// stored; the identical second call is served from the semantic cache without a
// second upstream round-trip.
func TestSemanticLiveHitThroughProxy(t *testing.T) {
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		time.Sleep(15 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp) // "openai-chat ok"
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))

	dim := 384
	kv := newMemKV()
	semPath := semantic.New(embed.NewBag(dim),
		func() store.VectorIndex { return store.NewBrute(dim) }, kv, 0.9, time.Minute)
	paths := map[cache.Name]cache.Path{
		cache.PathTool:     tool.New(kv, time.Minute),
		cache.PathSemantic: semPath,
	}
	modes := map[cache.Name]cache.Mode{
		cache.PathTool:     cache.ModeLive,
		cache.PathSemantic: cache.ModeLive, // promoted to live for this test
	}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	do := func() *http.Response {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(plainChat))
		req.Header.Set("Authorization", "Bearer sk-test")
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	r1 := do()
	_ = readBody(t, r1)
	if r1.Header.Get("X-AgentCache") == "hit" {
		t.Fatalf("first request unexpectedly a hit")
	}

	r2 := do()
	b2 := readBody(t, r2)
	if got := r2.Header.Get("X-AgentCache"); got != "hit" {
		t.Fatalf("second request not a semantic hit (X-AgentCache=%q); body=%s", got, b2)
	}
	if !strings.Contains(b2, "openai-chat ok") {
		t.Fatalf("hit body missing content: %s", b2)
	}
	if n := atomic.LoadInt64(&calls); n != 1 {
		t.Fatalf("upstream calls = %d, want 1 (second served from semantic cache)", n)
	}
}
