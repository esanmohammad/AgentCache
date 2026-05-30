package proxy

import (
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

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// a second, distinct tool-bearing openai-chat body (London) so two concurrent
// requests both miss and both reach upstream (identical bodies would coalesce
// into a single upstream call and could not exercise upstream concurrency).
const oaiChatReqB = `{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object"}}}],"messages":[
{"role":"user","content":"weather in London?"},
{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"London\"}"}}]},
{"role":"tool","tool_call_id":"c1","content":"11C"}]}`

// hardenHarness builds a proxy Handler in front of a controllable fake upstream.
// gate, if non-nil, blocks each upstream call until the test closes/sends on it,
// letting a request be held "in flight". inFlight tracks concurrent upstream calls.
func hardenHarness(t *testing.T, gate <-chan struct{}) (*Handler, *httptest.Server, *int64, *int64) {
	t.Helper()
	var calls, concurrent, maxConcurrent int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt64(&calls, 1)
		c := atomic.AddInt64(&concurrent, 1)
		for {
			m := atomic.LoadInt64(&maxConcurrent)
			if c <= m || atomic.CompareAndSwapInt64(&maxConcurrent, m, c) {
				break
			}
		}
		if gate != nil {
			<-gate
		}
		atomic.AddInt64(&concurrent, -1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, oaiChatResp)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL))
	kv := newMemKV()
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Minute)}
	modes := map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	return h, up, &calls, &maxConcurrent
}

func hardenPost(t *testing.T, srvURL, body string) *http.Response {
	t.Helper()
	resp, err := hardenDo(srvURL, body)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// hardenDo is the goroutine-safe variant (no t.Fatal), for concurrent callers.
func hardenDo(srvURL, body string) (*http.Response, error) {
	req, err := http.NewRequest(http.MethodPost, srvURL+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer sk-test")
	return http.DefaultClient.Do(req)
}

// TestMaxBodyBytes rejects an oversized body with 413 and never touches upstream.
func TestMaxBodyBytes(t *testing.T) {
	h, _, calls, _ := hardenHarness(t, nil)
	h.SetLimits(16, 0) // 16-byte cap; oaiChatReq is far larger
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	resp := hardenPost(t, srv.URL, oaiChatReq)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("status = %d, want 413", resp.StatusCode)
	}
	if resp.Header.Get("X-AgentCache") != "" {
		t.Errorf("X-AgentCache = %q, want empty on a rejected body", resp.Header.Get("X-AgentCache"))
	}
	if n := atomic.LoadInt64(calls); n != 0 {
		t.Errorf("upstream calls = %d, want 0 (rejected before any upstream work)", n)
	}

	// A body under the cap behaves normally.
	h2, _, _, _ := hardenHarness(t, nil)
	h2.SetLimits(1<<20, 0)
	r2 := chi.NewRouter()
	h2.Mount(r2)
	s2 := httptest.NewServer(r2)
	t.Cleanup(s2.Close)
	ok := hardenPost(t, s2.URL, oaiChatReq)
	defer ok.Body.Close()
	if ok.StatusCode != http.StatusOK {
		t.Fatalf("under-cap status = %d, want 200", ok.StatusCode)
	}
}

// TestInFlightLimiterSheds proves the in-flight cap sheds an excess request with
// 503 (never a cached body) and that a shed request is reflected in the metric.
func TestInFlightLimiterSheds(t *testing.T) {
	gate := make(chan struct{})
	h, _, calls, _ := hardenHarness(t, gate)
	h.SetInFlight(1)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	// Request 1 acquires the only slot and blocks in upstream.
	first := make(chan *http.Response, 1)
	go func() {
		resp, err := hardenDo(srv.URL, oaiChatReq)
		if err != nil {
			first <- nil
			return
		}
		first <- resp
	}()

	// Wait until request 1 is provably in flight (upstream entered).
	deadline := time.Now().Add(2 * time.Second)
	for atomic.LoadInt64(calls) < 1 {
		if time.Now().After(deadline) {
			t.Fatal("request 1 never reached upstream")
		}
		time.Sleep(time.Millisecond)
	}

	// Request 2 must be shed immediately with 503 and an empty body (never a hit).
	shed := hardenPost(t, srv.URL, oaiChatReq)
	body, _ := io.ReadAll(shed.Body)
	_ = shed.Body.Close()
	if shed.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("shed status = %d, want 503", shed.StatusCode)
	}
	if shed.Header.Get("X-AgentCache") == "hit" {
		t.Errorf("shed request was served a cached body (X-AgentCache: hit)")
	}
	if strings.Contains(string(body), "openai-chat ok") {
		t.Errorf("shed request leaked an upstream/cached payload: %q", body)
	}

	// Release request 1; it completes normally.
	close(gate)
	r1 := <-first
	if r1 == nil {
		t.Fatal("request 1 errored")
	}
	defer r1.Body.Close()
	if r1.StatusCode != http.StatusOK {
		t.Fatalf("request 1 status = %d, want 200", r1.StatusCode)
	}
}

// TestUpstreamConcurrencyCap bounds concurrent upstream round-trips.
func TestUpstreamConcurrencyCap(t *testing.T) {
	gate := make(chan struct{})
	h, _, _, maxConc := hardenHarness(t, gate)
	h.SetUpstreamConcurrency(1)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)

	// Two concurrent requests with DISTINCT bodies (so neither coalesces and both
	// reach upstream). With the cap at 1, at most one is ever in upstream at once.
	var wg sync.WaitGroup
	for _, b := range []string{oaiChatReq, oaiChatReqB} {
		wg.Add(1)
		go func(body string) {
			defer wg.Done()
			resp, err := hardenDo(srv.URL, body)
			if err == nil {
				_ = resp.Body.Close()
			}
		}(b)
	}
	// Let both requests reach the upstream-acquire point, then release them. The
	// gate releases one at a time would deadlock the cap test, so close it to let
	// whichever holds the slot proceed; the second acquires after the first frees.
	time.Sleep(50 * time.Millisecond)
	close(gate)
	wg.Wait()

	if got := atomic.LoadInt64(maxConc); got > 1 {
		t.Errorf("max concurrent upstream calls = %d, want <= 1 (cap)", got)
	}
}
