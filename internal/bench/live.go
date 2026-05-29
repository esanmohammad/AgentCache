package bench

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/cost"
	"agentcache/internal/embed"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/proxy"
	"agentcache/internal/store"
)

// This file is the LIVE benchmark: it runs the real proxy against a real provider
// using keys from an env file, so the numbers (token reduction, latency, and an
// LLM-judged false-positive rate) are measured against actual model traffic
// rather than a deterministic fake. Keys are read but never logged.

// LoadEnv parses a .env file into a map. Lines are `KEY=VALUE` (optionally
// `export KEY=VALUE`), `#` comments and blanks are skipped, surrounding quotes
// are stripped. Values are returned but MUST NOT be logged by callers.
func LoadEnv(path string) (map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := map[string]string{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		line = strings.TrimPrefix(line, "export ")
		eq := strings.IndexByte(line, '=')
		if eq < 0 {
			continue
		}
		k := strings.TrimSpace(line[:eq])
		v := strings.TrimSpace(line[eq+1:])
		v = strings.Trim(v, `"'`)
		out[k] = v
	}
	return out, sc.Err()
}

// LiveTarget is a real provider endpoint plus how to authenticate and shape a
// plain user query for it.
type LiveTarget struct {
	Provider    provider.Provider
	Label       string // friendly name for the report (e.g. "opencode"); defaults to Provider
	Upstream    string
	Model       string
	path        string
	makeAdapter func(upstream string) provider.Adapter
	setAuth     func(r *http.Request, key string)
	body        func(model, query string) []byte
	key         string // the real credential (never logged)
}

// AnthropicTarget builds a live target for Claude (/v1/messages).
func AnthropicTarget(key, model string) LiveTarget {
	return LiveTarget{
		Provider:    provider.Anthropic,
		Label:       "anthropic",
		Upstream:    "https://api.anthropic.com",
		Model:       model,
		path:        "/v1/messages",
		makeAdapter: func(u string) provider.Adapter { return provider.NewAnthropic(u) },
		setAuth: func(r *http.Request, key string) {
			r.Header.Set("x-api-key", key)
			r.Header.Set("anthropic-version", "2023-06-01")
		},
		body: func(model, query string) []byte {
			b, _ := json.Marshal(map[string]any{
				"model": model, "max_tokens": 256,
				"messages": []map[string]string{{"role": "user", "content": query}},
			})
			return b
		},
		key: key,
	}
}

// GeminiTarget builds a live target for Gemini (/v1beta/models/{model}:generateContent).
func GeminiTarget(key, model string) LiveTarget {
	return LiveTarget{
		Provider:    provider.Gemini,
		Label:       "gemini",
		Upstream:    "https://generativelanguage.googleapis.com",
		Model:       model,
		path:        "/v1beta/models/" + model + ":generateContent",
		makeAdapter: func(u string) provider.Adapter { return provider.NewGemini(u) },
		setAuth:     func(r *http.Request, key string) { r.Header.Set("x-goog-api-key", key) },
		body: func(_, query string) []byte {
			b, _ := json.Marshal(map[string]any{
				"contents": []map[string]any{{"role": "user", "parts": []map[string]string{{"text": query}}}},
			})
			return b
		},
		key: key,
	}
}

// OpenCodeTarget builds a live target for OpenCode Zen, an OpenAI-compatible
// gateway (POST {base}/v1/chat/completions, Authorization: Bearer). It reuses the
// openai-chat adapter. base defaults to https://opencode.ai/zen/go.
func OpenCodeTarget(key, model, base string) LiveTarget {
	if base == "" {
		base = "https://opencode.ai/zen/go"
	}
	return LiveTarget{
		Provider:    provider.OpenAIChat,
		Label:       "opencode",
		Upstream:    base,
		Model:       model,
		path:        "/v1/chat/completions",
		makeAdapter: func(u string) provider.Adapter { return provider.NewOpenAIChat(u) },
		setAuth:     func(r *http.Request, key string) { r.Header.Set("Authorization", "Bearer "+key) },
		body: func(model, query string) []byte {
			b, _ := json.Marshal(map[string]any{
				"model":    model,
				"messages": []map[string]string{{"role": "user", "content": query}},
			})
			return b
		},
		key: key,
	}
}

// LiveSample is a prompt plus its intent group (same group ⇒ semantically the
// same ask, so a cache hit across the group is legitimate).
type LiveSample struct {
	Query string
	Group int
	Exact bool // true if byte-identical to the group's canonical (a guaranteed-correct hit)
}

// liveBases are the natural base prompts the live workload repeats and varies.
var liveBases = []string{
	"What is the capital of France?",
	"Explain what a hash map is in one sentence.",
	"Write a haiku about the ocean.",
	"What does the Go keyword 'defer' do?",
	"Give me a one-line definition of recursion.",
	"What is the boiling point of water at sea level in Celsius?",
	"Summarize the plot of Romeo and Juliet in one sentence.",
	"What is 17 multiplied by 23?",
}

// LiveWorkload is a small natural workload modelling agent repetition: each base
// prompt is asked once, repeated a few times verbatim, and asked again as a
// surface variant. nBases caps how many base prompts to use (<=0 uses all).
func LiveWorkload(nBases, repeats, variants int) []LiveSample {
	bases := liveBases
	if nBases > 0 && nBases < len(bases) {
		bases = bases[:nBases]
	}
	var out []LiveSample
	for g, base := range bases {
		out = append(out, LiveSample{Query: base, Group: g, Exact: true})
		for r := 0; r < repeats; r++ {
			out = append(out, LiveSample{Query: base, Group: g, Exact: true})
		}
		for v := 0; v < variants; v++ {
			out = append(out, LiveSample{Query: surfaceVariant(base, v), Group: g, Exact: false})
		}
	}
	return out
}

// surfaceVariant applies a light, meaning-preserving surface edit (the bag
// embedder matches on tokens, so whitespace/case variants stay above threshold).
func surfaceVariant(s string, v int) string {
	switch v % 3 {
	case 0:
		return strings.ToLower(s)
	case 1:
		return "  " + s + "  "
	default:
		return strings.ReplaceAll(s, " ", "  ")
	}
}

// LiveOutcome is one live request's result.
type LiveOutcome struct {
	Sample  LiveSample
	Hit     bool
	Tokens  int    // input+output tokens of the response (real usage)
	Answer  string // assistant text
	Latency time.Duration
	Status  int
	Cache   string // X-AgentCache header (hit|miss|passthrough), for debugging
	RawHead string // first bytes of the raw response, for debugging
}

// LiveResult aggregates a live run.
type LiveResult struct {
	Provider        string
	Model           string
	Threshold       float64
	Requests        int
	Hits            int
	HitRate         float64
	TokensSpent     int     // tokens that actually went upstream (misses)
	TokensSaved     int     // tokens served from cache (hits)
	TokenReduction  float64 // saved / (saved + spent)
	USDSaved        float64
	Errors          int
	P50Hit, P50Miss time.Duration
	// FP (LLM-judged) over a sample of non-exact hits.
	Judged   int
	FalsePos int
	FPRate   float64
}

// liveProxy builds the real proxy for a target (tool + semantic lanes live).
type liveProxy struct {
	srv    *httptest.Server
	client *http.Client
	costE  *cost.Engine
}

func newLiveProxy(t LiveTarget, threshold float64) *liveProxy {
	reg := provider.NewRegistry()
	reg.Register(t.makeAdapter(t.Upstream))
	kv := newBenchKV()
	const dim = 256
	emb := embed.NewBag(dim)
	newIndex := func() store.VectorIndex { return store.NewBrute(dim) }
	semPath := semantic.NewHybrid(emb, newIndex, kv, threshold, time.Hour, semantic.DefaultReranker(), 0)
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(kv, time.Hour), cache.PathSemantic: semPath}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeLive})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	h := proxy.New(reg, classifier.New(modes), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	router := chi.NewRouter()
	h.Mount(router)
	return &liveProxy{srv: httptest.NewServer(router), client: &http.Client{Timeout: 2 * time.Minute}, costE: cost.NewEngine()}
}

func (p *liveProxy) close() { p.srv.Close() }

// RunLive replays the workload through the real proxy and (optionally) judges a
// sample of cache hits with opts.Judge for false positives.
func RunLive(t LiveTarget, samples []LiveSample, opts LiveOpts) (LiveResult, []LiveOutcome) {
	lp := newLiveProxy(t, opts.Threshold)
	defer lp.close()
	ad := t.makeAdapter("")

	label := t.Label
	if label == "" {
		label = string(t.Provider)
	}
	res := LiveResult{Provider: label, Model: t.Model, Threshold: opts.Threshold}
	out := make([]LiveOutcome, 0, len(samples))
	var hitLat, missLat []time.Duration

	for _, s := range samples {
		body := t.body(t.Model, s.Query)
		req, _ := http.NewRequest(http.MethodPost, lp.srv.URL+t.path, bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		t.setAuth(req, t.key)
		start := time.Now()
		resp, err := lp.client.Do(req)
		lat := time.Since(start)
		if err != nil {
			res.Errors++
			out = append(out, LiveOutcome{Sample: s, Status: 0, Latency: lat})
			continue
		}
		rb := readAndClose(resp)
		head := string(rb)
		if len(head) > 240 {
			head = head[:240]
		}
		o := LiveOutcome{Sample: s, Status: resp.StatusCode, Latency: lat,
			Hit: resp.Header.Get("X-AgentCache") == "hit", Cache: resp.Header.Get("X-AgentCache"), RawHead: head}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			res.Errors++
			out = append(out, o)
			continue
		}
		if cr, perr := ad.ParseResponse(rb); perr == nil {
			o.Tokens = cr.Usage.InputTokens + cr.Usage.OutputTokens
			o.Answer = textOf(cr)
			if o.Hit {
				res.TokensSaved += o.Tokens
				res.USDSaved += lp.costE.SavedUSD(t.Model, cr.Usage)
				hitLat = append(hitLat, lat)
			} else {
				res.TokensSpent += o.Tokens
				missLat = append(missLat, lat)
			}
		}
		if o.Hit {
			res.Hits++
		}
		out = append(out, o)
	}

	res.Requests = len(samples)
	if res.Requests > 0 {
		res.HitRate = float64(res.Hits) / float64(res.Requests)
	}
	if tot := res.TokensSaved + res.TokensSpent; tot > 0 {
		res.TokenReduction = float64(res.TokensSaved) / float64(tot)
	}
	res.P50Hit, res.P50Miss = percentile(hitLat, 0.5), percentile(missLat, 0.5)

	// FP: judge a sample of NON-EXACT hits (exact hits are correct by construction
	// — identical request). The judge decides whether the cached answer is an
	// acceptable response to the (different-surface) query it was served for.
	if opts.Judge != nil {
		for _, o := range out {
			if res.Judged >= opts.MaxJudge {
				break
			}
			if !o.Hit || o.Sample.Exact || o.Answer == "" {
				continue
			}
			ok, jerr := opts.Judge(o.Sample.Query, o.Answer)
			if jerr != nil {
				continue
			}
			res.Judged++
			if !ok {
				res.FalsePos++
			}
		}
		if res.Judged > 0 {
			res.FPRate = float64(res.FalsePos) / float64(res.Judged)
		}
	}
	return res, out
}

// LiveOpts configures a live run.
type LiveOpts struct {
	Threshold float64
	Judge     func(query, cachedAnswer string) (acceptable bool, err error)
	MaxJudge  int
}

// textOf joins a response's text blocks.
func textOf(cr *provider.CanonicalResponse) string {
	var sb strings.Builder
	for _, b := range cr.Content {
		if b.Kind == provider.BlockText {
			sb.WriteString(b.Text)
		}
	}
	return sb.String()
}

// NewAnthropicJudge returns a judge that asks a Claude model whether a cached
// answer is an acceptable response to a query (used for live FP measurement).
func NewAnthropicJudge(key, model string) func(query, cachedAnswer string) (bool, error) {
	client := &http.Client{Timeout: time.Minute}
	return func(query, cachedAnswer string) (bool, error) {
		prompt := fmt.Sprintf(
			"You are grading a cache. A user asked:\n\nQUERY: %s\n\nThe cache returned this stored answer:\n\nANSWER: %s\n\n"+
				"Is the answer a correct and acceptable response to the query? Reply with exactly one word: YES or NO.",
			query, cachedAnswer)
		body, _ := json.Marshal(map[string]any{
			"model": model, "max_tokens": 5,
			"messages": []map[string]string{{"role": "user", "content": prompt}},
		})
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, "https://api.anthropic.com/v1/messages", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("x-api-key", key)
		req.Header.Set("anthropic-version", "2023-06-01")
		resp, err := client.Do(req)
		if err != nil {
			return false, err
		}
		rb := readAndClose(resp)
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return false, fmt.Errorf("judge status %d", resp.StatusCode)
		}
		var r struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(rb, &r); err != nil || len(r.Content) == 0 {
			return false, fmt.Errorf("judge parse")
		}
		return strings.Contains(strings.ToUpper(r.Content[0].Text), "YES"), nil
	}
}

// RenderLiveReport renders a live run as Markdown.
func RenderLiveReport(results []LiveResult, generatedAt string) string {
	var b strings.Builder
	w := func(f string, a ...any) { fmt.Fprintf(&b, f, a...) }
	w("# AgentCache — Live Benchmark (real provider APIs)\n\n")
	if generatedAt != "" {
		w("_%s_\n\n", generatedAt)
	}
	w("Real traffic through the real proxy to real provider endpoints. Token reduction\n")
	w("is the share of total token demand served from cache; the FP-rate is judged by\n")
	w("an LLM (Claude) on a sample of non-exact (surface-variant) cache hits. API keys\n")
	w("are read from the env file and never logged.\n\n")
	w("| Provider | Model | Threshold | Requests | Hit rate | Token reduction | Tokens saved | $ saved | p50 hit | p50 miss | Judged | FP rate | Errors |\n")
	w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range results {
		w("| %s | %s | %.2f | %d | %.1f%% | %.1f%% | %d | $%.4f | %s | %s | %d | %s | %d |\n",
			r.Provider, r.Model, r.Threshold, r.Requests, r.HitRate*100, r.TokenReduction*100,
			r.TokensSaved, r.USDSaved, dur(r.P50Hit), dur(r.P50Miss), r.Judged, liveFP(r), r.Errors)
	}
	w("\n_Notes: FP rate is an LLM (Claude) judgment over a bounded sample of\n")
	w("surface-variant hits — exact-repeat hits are correct by construction and not\n")
	w("judged, and a small live sample plus an imperfect judge means the FP figure is\n")
	w("indicative, not exact (the synthetic harness measures FP exactly). `Errors` are\n")
	w("transient upstream failures (e.g. free-tier rate limits), which lower the hit\n")
	w("rate because an errored miss isn't cached. p50-hit vs p50-miss is the latency\n")
	w("win (a served hit never touches the network). Token reduction is the share of\n")
	w("total token demand served from cache. Numbers vary run-to-run (live traffic)._\n")
	return b.String()
}

func liveFP(r LiveResult) string {
	if r.Judged == 0 {
		return "—"
	}
	return fmt.Sprintf("%.1f%% (%d/%d)", r.FPRate*100, r.FalsePos, r.Judged)
}
