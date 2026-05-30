package proxy

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"net"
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

// distinctBody makes a unique (uncoalesced) tool-lane request so each reaches the
// upstream and holds its own in-flight slot.
func distinctBody(i int) string {
	return fmt.Sprintf(`{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"lookup","description":"d","parameters":{"type":"object"}}}],"messages":[`+
		`{"role":"user","content":"req-%d weather?"},`+
		`{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"k\":\"%d\"}"}}]},`+
		`{"role":"tool","tool_call_id":"c1","content":"r%d"}]}`, i, i, i)
}

// TestSoakInFlightShedAndSlotRelease (M22.3): under overload the in-flight
// semaphore sheds excess requests with 503 (never blocking, never exceeding the
// cap), and — the leak check — once the burst drains, every slot is released so a
// fresh full-capacity batch all succeed. A leaked slot would permanently 503 the
// follow-up batch.
func TestSoakInFlightShedAndSlotRelease(t *testing.T) {
	const cap = 3
	var inflight, maxInflight int64
	release := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		cur := atomic.AddInt64(&inflight, 1)
		for { // record the high-water mark
			m := atomic.LoadInt64(&maxInflight)
			if cur <= m || atomic.CompareAndSwapInt64(&maxInflight, m, cur) {
				break
			}
		}
		<-release // hold the slot until the test releases the burst
		atomic.AddInt64(&inflight, -1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(up.Close)

	h := newSoakHandler(t, up.URL)
	h.SetInFlight(cap)
	srv := httptest.NewServer(mountSoak(h))
	t.Cleanup(srv.Close)

	const burst = 30
	var served, shed int64
	var wg sync.WaitGroup
	for i := 0; i < burst; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(distinctBody(i)))
			req.Header.Set("Authorization", "Bearer sk-soak")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()
			_, _ = io.ReadAll(resp.Body)
			if resp.StatusCode == http.StatusServiceUnavailable {
				atomic.AddInt64(&shed, 1)
			} else if resp.StatusCode == http.StatusOK {
				atomic.AddInt64(&served, 1)
			}
		}(i)
	}
	// Let the burst hit the gate, then release all held upstream calls.
	time.Sleep(150 * time.Millisecond)
	close(release)
	wg.Wait()

	if m := atomic.LoadInt64(&maxInflight); m > cap {
		t.Errorf("in-flight high-water mark %d exceeded the cap %d", m, cap)
	}
	if shed == 0 {
		t.Error("expected the semaphore to shed excess requests with 503 under overload")
	}
	if served+shed != burst {
		t.Errorf("served(%d)+shed(%d) != burst(%d)", served, shed, burst)
	}

	// Leak check: slots must be freed. A fresh batch of `cap` requests (upstream no
	// longer blocking — release is already closed) must ALL succeed.
	var ok2 int64
	var wg2 sync.WaitGroup
	for i := 0; i < cap; i++ {
		wg2.Add(1)
		go func(i int) {
			defer wg2.Done()
			req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(distinctBody(1000+i)))
			req.Header.Set("Authorization", "Bearer sk-soak")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()
			_, _ = io.ReadAll(resp.Body)
			if resp.StatusCode == http.StatusOK {
				atomic.AddInt64(&ok2, 1)
			}
		}(i)
	}
	wg2.Wait()
	if ok2 != cap {
		t.Errorf("after the burst drained, %d/%d follow-up requests succeeded — a slot leaked", ok2, cap)
	}
}

// TestSoakStreamDrainsOnShutdown (M22.3): a streaming request in flight when the
// server begins graceful shutdown is DRAINED to completion (the client receives
// the full stream, not a truncated one) and Shutdown returns within the grace
// window. Validates the M11 no-WriteTimeout + graceful-drain design under a real
// http.Server (httptest.Close does not drain).
func TestSoakStreamDrainsOnShutdown(t *testing.T) {
	// SSE upstream that drips chunks with small gaps so the stream is genuinely
	// in flight when Shutdown is called.
	chunks := []string{
		`data: {"id":"x","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"}}]}`,
		`data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}`,
		`data: {"choices":[{"index":0,"delta":{"content":", world"}}]}`,
		`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}`,
		`data: [DONE]`,
	}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl, _ := w.(http.Flusher)
		for _, c := range chunks {
			_, _ = io.WriteString(w, c+"\n\n")
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(30 * time.Millisecond)
		}
	}))
	t.Cleanup(up.Close)

	h := newSoakHandler(t, up.URL)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: mountSoak(h)} // no WriteTimeout (would truncate SSE)
	go func() { _ = srv.Serve(ln) }()

	// Open the streaming request.
	body := `{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	req, _ := http.NewRequest(http.MethodPost, "http://"+ln.Addr().String()+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer sk-soak")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("open stream: %v", err)
	}
	defer resp.Body.Close()

	// Begin graceful shutdown WHILE the stream is in flight.
	shutErr := make(chan error, 1)
	go func() {
		time.Sleep(40 * time.Millisecond) // ensure the stream is mid-flight
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		shutErr <- srv.Shutdown(ctx)
	}()

	// The client must still receive the COMPLETE stream (terminator present).
	got, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(got), "[DONE]") {
		t.Errorf("stream was truncated on shutdown; got %d bytes without terminator:\n%s", len(got), got)
	}
	if !strings.Contains(string(got), "world") {
		t.Error("stream missing later chunks — drained early")
	}
	if err := <-shutErr; err != nil {
		t.Errorf("graceful Shutdown did not complete within grace: %v", err)
	}
}

// ---- soak harness ----

func newSoakHandler(t *testing.T, upURL string) *Handler {
	t.Helper()
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(upURL))
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(newMemKV(), time.Minute)}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	return New(reg, classifier.New(modes), paths, coalesce.New(), obs.NewMetrics(), log, nil)
}

func mountSoak(h *Handler) http.Handler {
	r := chi.NewRouter()
	h.Mount(r)
	return r
}
