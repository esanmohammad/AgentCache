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

// LiveRewordedWorkload builds a live workload from the gold reworded corpus
// (M21): each cluster's canonical is the Exact anchor, its disjoint-vocabulary
// paraphrases are non-exact same-group prompts (a real embedder should recall
// them; the bag must not), and each hard negative is a non-exact DIFFERENT-group
// prompt (a hit on it is a genuine FP). Use it under -tags onnx for a MEASURED
// live recall number; on the bag it is a DIAGNOSTIC (near-zero paraphrase hits).
func LiveRewordedWorkload() []LiveSample {
	corpus, err := LoadReworded()
	if err != nil {
		return nil
	}
	const hardNegBase = 1000000
	var out []LiveSample
	hn := hardNegBase
	for g, cl := range corpus.Clusters {
		out = append(out, LiveSample{Query: cl.Canonical, Group: g, Exact: true})
		for _, p := range cl.Paraphrases {
			out = append(out, LiveSample{Query: p, Group: g, Exact: false})
		}
		for _, neg := range cl.HardNegatives {
			out = append(out, LiveSample{Query: neg.Query, Group: hn, Exact: false})
			hn++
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
	// FPLo/FPHi are the Wilson 95% CI bounds on FPRate (M21): a small judged sample
	// makes a point FP-rate misleading (0/12 is not "0%" but [0%, ~25%]).
	FPLo, FPHi float64
	// JudgeAgreement is the fraction of judged hits where a second, cross-family
	// judge (LiveOpts.Judge2) agreed with the primary judge's accept/reject verdict
	// (M21). Low agreement means the FP number is judge-dependent and should be read
	// with caution. Judge2Ran distinguishes a genuine 0.0 (the two families NEVER
	// concurred — the strongest credibility warning) from "no second judge ran", so
	// a real 0% renders as "0%" rather than being hidden as "not run".
	JudgeAgreement float64
	Judge2Ran      bool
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
	emb, _ := defaultBenchEmbedder(dim) // build-tagged: bag (DIAGNOSTIC) or onnx (MEASURED)
	idxDim := emb.Dim()
	newIndex := func() store.VectorIndex { return store.NewBrute(idxDim) }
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
		var agree, agreeDenom int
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
			// Cross-family agreement: run the second judge on the same hit (FP is the
			// primary's call; this only records how often a different family concurs).
			if opts.Judge2 != nil {
				if ok2, jerr2 := opts.Judge2(o.Sample.Query, o.Answer); jerr2 == nil {
					agreeDenom++
					if ok2 == ok {
						agree++
					}
				}
			}
		}
		if res.Judged > 0 {
			res.FPRate = float64(res.FalsePos) / float64(res.Judged)
		}
		// Wilson 95% CI on the FP rate — the honest interval for a small sample.
		res.FPLo, res.FPHi = WilsonInterval(res.FalsePos, res.Judged, 1.96)
		if agreeDenom > 0 {
			res.Judge2Ran = true
			res.JudgeAgreement = float64(agree) / float64(agreeDenom)
		}
	}
	return res, out
}

// Verdict is a reference-aware judge's three-way decision (M21): the cached answer
// means the SAME as a fresh reference answer, something DIFFERENT, or it is
// UNSURE. UNSURE is treated conservatively (NOT a false positive) so a hedging
// judge never inflates the FP rate.
type Verdict int

const (
	VerdictUnsure Verdict = iota
	VerdictSame
	VerdictDifferent
)

// parseVerdict maps a judge's free-text reply to a Verdict. It is deliberate
// about precedence: an explicit DIFFERENT wins over SAME (a reply like "not the
// same, DIFFERENT" must score DIFFERENT), and anything unrecognized is UNSURE.
func parseVerdict(text string) Verdict {
	u := strings.ToUpper(text)
	switch {
	case strings.Contains(u, "DIFFERENT"):
		return VerdictDifferent
	case strings.Contains(u, "SAME"):
		return VerdictSame
	default:
		return VerdictUnsure
	}
}

// LiveOpts configures a live run.
type LiveOpts struct {
	Threshold float64
	Judge     func(query, cachedAnswer string) (acceptable bool, err error)
	// Judge2 is an optional SECOND judge from a DIFFERENT model family (e.g. Gemini
	// when Judge is Claude). FP is counted on the PRIMARY judge only; Judge2 just
	// records cross-family agreement so a judge-dependent FP number is visible (M21).
	Judge2   func(query, cachedAnswer string) (acceptable bool, err error)
	MaxJudge int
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

// NewGeminiJudge returns a judge that asks a Gemini model whether a cached answer
// is acceptable for a query — a DIFFERENT model family from the Anthropic judge,
// so the two can be cross-checked for agreement (M21). YES => acceptable.
func NewGeminiJudge(key, model string) func(query, cachedAnswer string) (bool, error) {
	client := &http.Client{Timeout: time.Minute}
	url := "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent"
	return func(query, cachedAnswer string) (bool, error) {
		prompt := fmt.Sprintf(
			"You are grading a cache. A user asked:\n\nQUERY: %s\n\nThe cache returned this stored answer:\n\nANSWER: %s\n\n"+
				"Is the answer a correct and acceptable response to the query? Reply with exactly one word: YES or NO.",
			query, cachedAnswer)
		body, _ := json.Marshal(map[string]any{
			"contents": []map[string]any{{"role": "user", "parts": []map[string]string{{"text": prompt}}}},
		})
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, url, bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("x-goog-api-key", key)
		resp, err := client.Do(req)
		if err != nil {
			return false, err
		}
		rb := readAndClose(resp)
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return false, fmt.Errorf("gemini judge status %d", resp.StatusCode)
		}
		var r struct {
			Candidates []struct {
				Content struct {
					Parts []struct {
						Text string `json:"text"`
					} `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
		}
		if err := json.Unmarshal(rb, &r); err != nil || len(r.Candidates) == 0 || len(r.Candidates[0].Content.Parts) == 0 {
			return false, fmt.Errorf("gemini judge parse")
		}
		return strings.Contains(strings.ToUpper(r.Candidates[0].Content.Parts[0].Text), "YES"), nil
	}
}

// NewReferenceAwareJudge returns a stricter judge (M21): instead of grading the
// cached answer in isolation, it fetches a FRESH reference answer to the same
// query (via genReference) and asks the model a 3-way SAME / DIFFERENT / UNSURE
// comparison of meaning. It maps SAME and UNSURE to acceptable (UNSURE is NOT
// counted as a false positive — a hedging judge must not inflate FP) and only
// DIFFERENT to a false positive. genReference is supplied by the caller (e.g. a
// fresh upstream call) so this stays provider-agnostic and testable.
func NewReferenceAwareJudge(genReference func(query string) (string, error), key, model string) func(query, cachedAnswer string) (bool, error) {
	client := &http.Client{Timeout: time.Minute}
	return func(query, cachedAnswer string) (bool, error) {
		ref, rerr := genReference(query)
		if rerr != nil {
			return false, rerr
		}
		prompt := fmt.Sprintf(
			"Two answers were given to the same question.\n\nQUESTION: %s\n\nANSWER A (served from cache): %s\n\n"+
				"ANSWER B (fresh reference): %s\n\nDo A and B convey the same essential answer to the question? "+
				"Reply with exactly one word: SAME, DIFFERENT, or UNSURE.",
			query, cachedAnswer, ref)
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
			return false, fmt.Errorf("reference judge status %d", resp.StatusCode)
		}
		var r struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(rb, &r); err != nil || len(r.Content) == 0 {
			return false, fmt.Errorf("reference judge parse")
		}
		// DIFFERENT => false positive; SAME or UNSURE => acceptable.
		return parseVerdict(r.Content[0].Text) != VerdictDifferent, nil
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
	w("| Provider | Model | Threshold | Requests | Hit rate | Token reduction | Tokens saved | $ saved | p50 hit | p50 miss | Judged | FP rate (95%% CI) | Judge agree | Errors |\n")
	w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range results {
		w("| %s | %s | %.2f | %d | %.1f%% | %.1f%% | %d | $%.4f | %s | %s | %d | %s | %s | %d |\n",
			r.Provider, r.Model, r.Threshold, r.Requests, r.HitRate*100, r.TokenReduction*100,
			r.TokensSaved, r.USDSaved, dur(r.P50Hit), dur(r.P50Miss), r.Judged, liveFP(r), liveAgree(r), r.Errors)
	}
	w("\n_Notes: the FP rate is an LLM judgment over a bounded sample of surface-variant\n")
	w("hits, reported with a **Wilson 95%% confidence interval** — a small sample makes a\n")
	w("point estimate misleading (0/12 is not \"0%%\" but roughly [0%%, 25%%]). Exact-repeat\n")
	w("hits are correct by construction and not judged. `Judge agree` is how often a\n")
	w("second, cross-family judge concurred with the primary; the synthetic harness and\n")
	w("the `-gold` human-label path measure FP without this judge dependence. `Errors`\n")
	w("are transient upstream failures (e.g. free-tier rate limits), which lower the hit\n")
	w("rate because an errored miss isn't cached. p50-hit vs p50-miss is the **memory-hit\n")
	w("vs network-round-trip** latency gap (a served hit never touches the network), not\n")
	w("an SLA. Token reduction is the share of total token demand served from cache.\n")
	w("Numbers vary run-to-run (live traffic)._\n")
	return b.String()
}

func liveFP(r LiveResult) string {
	if r.Judged == 0 {
		return "—"
	}
	return fmt.Sprintf("%.1f%% (%d/%d) [%.0f–%.0f%%]", r.FPRate*100, r.FalsePos, r.Judged, r.FPLo*100, r.FPHi*100)
}

func liveAgree(r LiveResult) string {
	if !r.Judge2Ran {
		return "—" // no second judge ran (distinct from a genuine 0% agreement)
	}
	return fmt.Sprintf("%.0f%%", r.JudgeAgreement*100)
}
