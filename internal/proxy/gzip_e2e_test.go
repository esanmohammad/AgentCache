package proxy

import (
	"compress/gzip"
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

// TestUpstreamGzipResponseIsDecodedAndCached is the regression for a real bug the
// live benchmark surfaced: when the inbound request carries Accept-Encoding: gzip
// (Go's own http transport adds it, as do many SDKs), the proxy must NOT forward
// that header upstream — otherwise its transport declines to auto-decompress the
// gzip body it gets back, the adapter parses gzip bytes, fails, and every
// response degrades to an uncached passthrough. buildUpstream strips
// Accept-Encoding so the transport negotiates + decompresses and the adapter
// always sees JSON. Here the upstream gzips whenever the request asks for it; the
// proxy must still parse, cache, and serve a hit.
func TestUpstreamGzipResponseIsDecodedAndCached(t *testing.T) {
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			w.Header().Set("Content-Encoding", "gzip")
			gz := gzip.NewWriter(w)
			_, _ = io.WriteString(gz, oaiChatResp)
			_ = gz.Close()
			return
		}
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

	do := func() *http.Response {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(oaiChatReq))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept-Encoding", "gzip") // the trigger: client explicitly negotiates gzip
		bearer(req)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	// Miss: the proxy decoded the gzip upstream body and served clean JSON.
	r1 := do()
	b1 := readBody(t, r1)
	if !strings.Contains(b1, "openai-chat ok") {
		t.Fatalf("miss body not decoded JSON (gzip leaked through?): %q", b1)
	}
	if r1.Header.Get("X-AgentCache") == "hit" {
		t.Fatal("first request unexpectedly a hit")
	}

	// Hit: the gzip response was parseable, so it was cached.
	r2 := do()
	b2 := readBody(t, r2)
	if r2.Header.Get("X-AgentCache") != "hit" {
		t.Fatalf("second request not a hit — gzip upstream response was not cached (X-AgentCache=%q)", r2.Header.Get("X-AgentCache"))
	}
	if !strings.Contains(b2, "openai-chat ok") {
		t.Fatalf("hit body wrong: %q", b2)
	}
	if n := atomic.LoadInt64(&calls); n != 1 {
		t.Fatalf("upstream calls = %d, want 1 (gzip response must cache)", n)
	}
}
