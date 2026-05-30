package bench

import (
	"bytes"
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"sync"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/cost"
	"agentcache/internal/dashboard"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/proxy"
	"agentcache/internal/store"
)

const benchPath = "/v1/chat/completions"

// Outcome is the per-request result the harness scores.
type Outcome struct {
	Hit     bool
	Answer  string
	Latency time.Duration
}

// Runner replays a workload and reports per-request outcomes.
type Runner interface {
	Name() string
	Run(samples []Sample) []Outcome
	Close()
}

// ---- in-memory KV (no eviction / no TTL expiry within a run, for determinism) ----

type benchKV struct {
	mu sync.RWMutex
	m  map[string][]byte
}

func newBenchKV() *benchKV { return &benchKV{m: map[string][]byte{}} }
func (k *benchKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.RLock()
	defer k.mu.RUnlock()
	v, ok := k.m[key]
	return v, ok, nil
}
func (k *benchKV) Set(_ context.Context, key string, val []byte, _ time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.m[key] = append([]byte(nil), val...)
	return nil
}
func (k *benchKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

var _ store.KV = (*benchKV)(nil)

// ---- no-cache baseline ----

// NoCacheRunner sends every request straight to the upstream (the floor: 0%
// hit-rate, 0 token reduction, 0 FP — what you pay without a cache).
type NoCacheRunner struct {
	up     *Upstream
	client *http.Client
}

func NewNoCache(up *Upstream) *NoCacheRunner {
	return &NoCacheRunner{up: up, client: &http.Client{Timeout: time.Minute}}
}
func (r *NoCacheRunner) Name() string { return "no-cache" }
func (r *NoCacheRunner) Close()       {}
func (r *NoCacheRunner) Run(samples []Sample) []Outcome {
	out := make([]Outcome, len(samples))
	for i, s := range samples {
		start := time.Now()
		body := post(r.client, r.up.URL()+benchPath, s.Body)
		out[i] = Outcome{Hit: false, Answer: answerOf(body), Latency: time.Since(start)}
	}
	return out
}

// ---- AgentCache (the real proxy, in-process) ----

// AgentCacheRunner runs requests through the actual proxy.Handler with the tool
// and semantic lanes live, pointed at the fake upstream.
type AgentCacheRunner struct {
	srv       *httptest.Server
	client    *http.Client
	stats     *dashboard.Stats
	buildTime time.Duration
	semantic  bool // true when the embedder is a real semantic model (onnx); labels DIAGNOSTIC vs MEASURED
}

// NewAgentCache builds a cold proxy over up with the given semantic serve
// threshold (tool + semantic lanes live). The semantic embedder is the
// build-tagged defaultBenchEmbedder: the lexical bag baseline by default (so a
// reworded run is a DIAGNOSTIC) or the real ONNX model under -tags onnx (MEASURED).
func NewAgentCache(up *Upstream, threshold float64) *AgentCacheRunner {
	start := time.Now()
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(up.URL()))

	kv := newBenchKV()
	const dim = 256
	emb, isSemantic := defaultBenchEmbedder(dim)
	idxDim := emb.Dim() // the real embedder reports its own dim (e.g. 384), not the bag's 256
	newIndex := func() store.VectorIndex { return store.NewBrute(idxDim) }
	semPath := semantic.NewHybrid(emb, newIndex, kv, threshold, time.Hour, semantic.DefaultReranker(), 0)
	paths := map[cache.Name]cache.Path{
		cache.PathTool:     tool.New(kv, time.Hour),
		cache.PathSemantic: semPath,
	}
	modes := cache.NewModes(map[cache.Name]cache.Mode{
		cache.PathTool:     cache.ModeLive,
		cache.PathSemantic: cache.ModeLive,
	})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	stats := dashboard.NewStats(0)
	h := proxy.New(reg, classifier.New(modes), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	h.SetObservers(stats, cost.NewEngine())
	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	return &AgentCacheRunner{srv: srv, client: &http.Client{Timeout: time.Minute}, stats: stats, buildTime: time.Since(start), semantic: isSemantic}
}

func (r *AgentCacheRunner) Name() string              { return "agentcache" }
func (r *AgentCacheRunner) Close()                    { r.srv.Close() }
func (r *AgentCacheRunner) Stats() dashboard.Snapshot { return r.stats.Snapshot() }
func (r *AgentCacheRunner) BuildTime() time.Duration  { return r.buildTime }

// SemanticEmbedder reports whether the runner uses a real semantic embedder
// (onnx) versus the lexical bag baseline. It labels reworded-workload report rows
// DIAGNOSTIC (bag) vs MEASURED (semantic) per R4.
func (r *AgentCacheRunner) SemanticEmbedder() bool { return r.semantic }

func (r *AgentCacheRunner) do(body []byte) (*http.Response, []byte) {
	return r.doAs("sk-bench", body) // single tenant for the run
}

// doAs sends a request authenticated as a specific credential, so a test can
// drive two distinct tenants through one runner (the tenant is derived from the
// credential by passthrough auth). Used by the reworded tenant-isolation test.
func (r *AgentCacheRunner) doAs(cred string, body []byte) (*http.Response, []byte) {
	req, _ := http.NewRequest(http.MethodPost, r.srv.URL+benchPath, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+cred)
	resp, err := r.client.Do(req)
	if err != nil {
		return nil, nil
	}
	return resp, readAndClose(resp)
}

// HitAs sends body as tenant cred and reports whether it was served from cache.
// Exported for the reworded tenant-isolation test.
func (r *AgentCacheRunner) HitAs(cred string, body []byte) bool {
	resp, _ := r.doAs(cred, body)
	return resp != nil && resp.Header.Get("X-AgentCache") == "hit"
}

func (r *AgentCacheRunner) Run(samples []Sample) []Outcome {
	out := make([]Outcome, len(samples))
	for i, s := range samples {
		start := time.Now()
		resp, body := r.do(s.Body)
		lat := time.Since(start)
		hit := resp != nil && resp.Header.Get("X-AgentCache") == "hit"
		out[i] = Outcome{Hit: hit, Answer: answerOf(body), Latency: lat}
	}
	return out
}

// RunConcurrentSame fires n byte-identical requests concurrently to exercise the
// coalescing lane; the caller reads the upstream call count to confirm the
// collapse to a single in-flight upstream call.
func (r *AgentCacheRunner) RunConcurrentSame(body []byte, n int) int {
	var wg sync.WaitGroup
	hits := make([]bool, n)
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func(i int) {
			defer wg.Done()
			resp, _ := r.do(body)
			if resp != nil && resp.Header.Get("X-AgentCache") == "hit" {
				hits[i] = true
			}
		}(i)
	}
	wg.Wait()
	return n
}

// ---- helpers ----

func post(client *http.Client, url string, body []byte) []byte {
	req, _ := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return nil
	}
	return readAndClose(resp)
}

func readAndClose(resp *http.Response) []byte {
	if resp == nil {
		return nil
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return b
}
