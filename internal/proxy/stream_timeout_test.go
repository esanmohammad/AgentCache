package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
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

// TestStreamSurvivesServerTimeouts proves the M11 timeout profile does NOT
// truncate a slow SSE stream: the front *http.Server is configured exactly like
// buildServer (ReadHeaderTimeout/ReadTimeout/IdleTimeout set, NO WriteTimeout,
// StreamWriteTimeout 0), and the fake upstream emits SSE chunks with gaps longer
// than ReadTimeout/IdleTimeout. The client must still receive every chunk,
// including the [DONE] sentinel. A global WriteTimeout (the obvious "hardening"
// default we forbid) would cut this stream short.
func TestStreamSurvivesServerTimeouts(t *testing.T) {
	const chunkGap = 120 * time.Millisecond
	lines := strings.Split(strings.TrimRight(oaiChatSSE, "\n"), "\n")

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl, _ := w.(http.Flusher)
		for _, line := range lines {
			_, _ = io.WriteString(w, line+"\n")
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(chunkGap) // gaps exceed the front server's ReadTimeout/IdleTimeout
		}
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	// StreamWriteTimeout 0 (default) — no per-chunk deadline.
	h.SetLimits(32<<20, 0)

	router := chi.NewRouter()
	h.Mount(router)

	// Front the handler with the production timeout profile — crucially NO
	// WriteTimeout — using a real *http.Server via httptest.
	ts := httptest.NewUnstartedServer(router)
	ts.Config.ReadHeaderTimeout = 100 * time.Millisecond
	ts.Config.ReadTimeout = 200 * time.Millisecond
	ts.Config.IdleTimeout = 200 * time.Millisecond
	// No WriteTimeout set on purpose.
	ts.Start()
	t.Cleanup(ts.Close)

	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(oaiChatStreamReq))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer sk-test")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("stream request: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if resp.Header.Get("X-AgentCache") != "miss" {
		t.Errorf("X-AgentCache = %q, want miss", resp.Header.Get("X-AgentCache"))
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read streamed body (truncated by a timeout?): %v", err)
	}
	got := string(body)
	for _, want := range []string{"Hello", ", world", "[DONE]"} {
		if !strings.Contains(got, want) {
			t.Errorf("streamed body missing %q (truncated?); got %d bytes", want, len(body))
		}
	}
}
