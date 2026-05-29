package proxy

import (
	"encoding/json"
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
	"agentcache/internal/cost"
	"agentcache/internal/dashboard"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// TestDashboardLiveModeToggleChangesServing is the M10 acceptance test: flipping
// a route's mode through the dashboard takes effect immediately on the live proxy
// (the classifier and the dashboard share one mode registry), and the cost engine
// populates the dashboard's tokens/$ saved on hits.
func TestDashboardLiveModeToggleChangesServing(t *testing.T) {
	var calls int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))

	// One mode registry shared by the classifier (proxy) and the dashboard.
	modesReg := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive})
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	stats := dashboard.NewStats(50)
	h := New(reg, classifier.New(modesReg), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	h.SetObservers(stats, cost.NewEngine())

	ds := dashboard.NewServer(stats, modesReg, dashboard.OpenAuthorizer)
	router := chi.NewRouter()
	h.Mount(router)
	// Same mount shape as cmd/proxy/main.go: bare base redirects to base+"/".
	router.Get("/_ac", func(w http.ResponseWriter, req *http.Request) {
		http.Redirect(w, req, "/_ac/", http.StatusMovedPermanently)
	})
	router.Handle("/_ac/*", http.StripPrefix("/_ac", ds.Handler()))
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	// The bare base path (no trailing slash) must reach the SPA (via redirect),
	// not bounce to the proxy root.
	rIdx, err := http.Get(srv.URL + "/_ac")
	if err != nil {
		t.Fatal(err)
	}
	idxBody := readBody(t, rIdx)
	if rIdx.StatusCode != 200 || !strings.Contains(idxBody, "AgentCache") {
		t.Fatalf("GET /_ac (no slash): status=%d, expected the SPA", rIdx.StatusCode)
	}

	chat := func() *http.Response {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(oaiChatReq))
		req.Header.Set("Content-Type", "application/json")
		bearer(req)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	// tool=live: first miss, second is a cache hit (no second upstream call).
	_ = readBody(t, chat())
	r2 := chat()
	_ = readBody(t, r2)
	if r2.Header.Get("X-AgentCache") != "hit" {
		t.Fatalf("with tool=live, repeat should hit; got %q", r2.Header.Get("X-AgentCache"))
	}
	if n := atomic.LoadInt64(&calls); n != 1 {
		t.Fatalf("upstream calls = %d, want 1 (second served from cache)", n)
	}

	// The dashboard sees the hit and a non-zero $ saved (cost engine wired, gpt-4o
	// is in the seed table).
	var snap dashboard.Snapshot
	if err := json.Unmarshal([]byte(httpGet(t, srv.URL+"/_ac/api/stats")), &snap); err != nil {
		t.Fatal(err)
	}
	if snap.TotalHits < 1 {
		t.Fatalf("dashboard total_hits = %d, want >=1", snap.TotalHits)
	}
	if snap.USDSaved <= 0 || snap.TokensSaved <= 0 {
		t.Fatalf("cost not wired: usd_saved=%v tokens_saved=%d", snap.USDSaved, snap.TokensSaved)
	}

	// Flip tool -> off through the dashboard.
	body := `{"path":"tool","mode":"off"}`
	rp, err := http.Post(srv.URL+"/_ac/api/modes", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	_ = readBody(t, rp)
	if rp.StatusCode != 200 {
		t.Fatalf("toggle: status=%d", rp.StatusCode)
	}

	// Same request again: tool is now off, so it is NOT served from cache — the
	// toggle changed serving behavior live, without a restart.
	r3 := chat()
	_ = readBody(t, r3)
	if r3.Header.Get("X-AgentCache") == "hit" {
		t.Fatalf("after toggling tool=off, request must not be served from cache")
	}
	if n := atomic.LoadInt64(&calls); n != 2 {
		t.Fatalf("upstream calls = %d, want 2 (cache disabled by live toggle)", n)
	}
}

func httpGet(t *testing.T, url string) string {
	t.Helper()
	r, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	return readBody(t, r)
}
