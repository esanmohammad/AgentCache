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

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/classifier"
	"agentcache/internal/embed"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/shadow"
	"agentcache/internal/store"
)

// shadowChatReq is a plain (tool-less) chat request, so the classifier routes it
// to the semantic path.
const shadowChatReq = `{"model":"gpt-4o","messages":[{"role":"user","content":"tell me a joke about cats"}]}`

// shadowChatResp builds a valid openai-chat response whose assistant text is the
// given marker, so successive upstream calls can be made to diverge.
func shadowChatResp(text string) string {
	return `{"id":"chatcmpl-x","object":"chat.completion","created":1,"model":"gpt-4o",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"` + text + `"},"finish_reason":"stop"}],` +
		`"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`
}

// divergingUpstream returns an httptest server that answers each call with a
// distinct assistant text ("resp-1", "resp-2", ...), so an identical request
// served from cache will not match a fresh upstream fetch.
func divergingUpstream(t *testing.T) (*httptest.Server, *int64) {
	t.Helper()
	var n int64
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		i := atomic.AddInt64(&n, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, shadowChatResp("resp-"+itoa(i)))
	}))
	t.Cleanup(up.Close)
	return up, &n
}

func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func semanticHandler(t *testing.T, upURL string, modesReg *cache.Modes, eng *shadow.Engine, metrics *obs.Metrics) *httptest.Server {
	t.Helper()
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(upURL))
	kv := newMemKV()
	sem := semantic.New(embed.NewBag(384), func() store.VectorIndex { return store.NewBrute(384) }, kv, 0.9, time.Minute)
	paths := map[cache.Name]cache.Path{cache.PathSemantic: sem}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := New(reg, classifier.New(modesReg), paths, coalesce.New(), metrics, log, eng)
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv
}

func postChat(t *testing.T, url string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(shadowChatReq))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	bearer(req)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// TestShadowMode_RecordsDivergence proves the shadow-mode learning hook: on a
// shadow route, an identical repeat request (which the lane WOULD have served
// from cache) is compared against the real, now-diverged upstream answer, and
// the mismatch is recorded as a calibration sample. The first request finds no
// candidate (empty corpus) and records nothing; the second records exactly one
// mismatch.
func TestShadowMode_RecordsDivergence(t *testing.T) {
	up, _ := divergingUpstream(t)

	modesReg := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeShadow})
	eng := shadow.NewEngine(shadow.Config{
		TargetMatchRate: 0.995, MinSupport: 1, FPBudget: 0.01, DriftBar: 0.98,
		LiveSampleRate: 0, Window: 500, TTLMin: time.Minute, TTLMax: time.Hour,
	}, modesReg, obs.NewMetrics(), nil)
	srv := semanticHandler(t, up.URL, modesReg, eng, obs.NewMetrics())

	tenant := auth.TenantFromKey("sk-test")
	route := shadow.Route{Path: cache.PathSemantic, Provider: string(provider.OpenAIChat), Model: "gpt-4o", Tenant: tenant}

	// First request: empty corpus -> no candidate -> no sample recorded.
	_ = readBody(t, postChat(t, srv.URL))
	if _, n := eng.MatchRate(route); n != 0 {
		t.Fatalf("after first request, samples = %d, want 0 (no candidate yet)", n)
	}

	// Second identical request: lane would have served the first response, but
	// upstream now diverges -> one mismatch sample.
	_ = readBody(t, postChat(t, srv.URL))
	rate, n := eng.MatchRate(route)
	if n != 1 {
		t.Fatalf("after second request, samples = %d, want 1", n)
	}
	if rate != 0 {
		t.Fatalf("match-rate = %v, want 0 (responses diverged)", rate)
	}
}

// TestLiveMode_DriftAutoDemotes proves the end-to-end safety net: a live route
// whose sampled hits keep diverging from upstream is automatically reverted to
// shadow. With LiveSampleRate=1 every hit is re-checked; the served-vs-real
// comparison fails (diverging upstream), and once support is met the route is
// demoted live -> shadow.
func TestLiveMode_DriftAutoDemotes(t *testing.T) {
	up, _ := divergingUpstream(t)

	modesReg := cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: cache.ModeLive})
	eng := shadow.NewEngine(shadow.Config{
		TargetMatchRate: 0.995, MinSupport: 1, FPBudget: 0.01, DriftBar: 0.99,
		LiveSampleRate: 1.0, Window: 500, TTLMin: time.Minute, TTLMax: time.Hour,
	}, modesReg, obs.NewMetrics(), nil)
	srv := semanticHandler(t, up.URL, modesReg, eng, obs.NewMetrics())

	tenant := auth.TenantFromKey("sk-test")

	if got := modesReg.Mode(cache.PathSemantic, string(provider.OpenAIChat), tenant); got != cache.ModeLive {
		t.Fatalf("precondition: semantic route mode = %q, want live", got)
	}

	// Prime the cache (miss, stores resp-1).
	_ = readBody(t, postChat(t, srv.URL))
	// Identical request -> live hit (serves resp-1) -> async shadow sample fetches
	// a fresh, diverging upstream answer -> drift -> auto-demote.
	r2 := postChat(t, srv.URL)
	if got := r2.Header.Get("X-AgentCache"); got != "hit" {
		t.Fatalf("second request X-AgentCache = %q, want hit", got)
	}
	_ = readBody(t, r2)

	// Drift sampling + demotion happen asynchronously; poll for the demotion.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if modesReg.Mode(cache.PathSemantic, string(provider.OpenAIChat), tenant) == cache.ModeShadow {
			return // demoted: success
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("route was not auto-demoted to shadow within deadline (mode=%q)",
		modesReg.Mode(cache.PathSemantic, string(provider.OpenAIChat), tenant))
}
