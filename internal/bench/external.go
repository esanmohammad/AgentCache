package bench

import (
	"net/http"
	"strings"
	"time"
)

// ExternalRunner benchmarks a third-party semantic cache (LiteLLM, a GPTCache
// wrapper, Helicone, …) behind the same Runner seam as AgentCache (M21), so the
// report can show a real external baseline rather than only AgentCache vs
// no-cache. It POSTs each request to an OpenAI-compatible external proxy URL and
// decides hit/miss from an EXPLICIT cache-hit response header the external proxy
// sets — never from latency heuristics.
//
// FP scoring stays EXACT only if the external proxy forwards misses to the SAME
// deterministic fake upstream the bench uses (so a served answer can be compared
// to the workload's ground truth). That wiring is the operator's responsibility
// (point the external proxy's upstream at the bench's fake-upstream URL); the
// default bench run does NOT start or contact any external service.
type ExternalRunner struct {
	name       string
	url        string
	hitHeaders []string // header names whose truthy presence marks a cache hit
	client     *http.Client
}

// knownHitHeaders are the cache-hit markers common proxies set. A configured
// header (NewExternalWithHeader) takes precedence; otherwise any of these with a
// truthy value counts as a hit.
var knownHitHeaders = []string{"X-Litellm-Cache-Hit", "X-Gptcache-Hit", "X-Cache", "X-Cache-Status"}

// NewExternal builds an external runner that auto-detects the cache-hit header
// from the known set. url is the external proxy's base URL (the bench appends the
// chat-completions path).
func NewExternal(name, url string) *ExternalRunner {
	return &ExternalRunner{name: name, url: strings.TrimRight(url, "/"), hitHeaders: knownHitHeaders, client: &http.Client{Timeout: time.Minute}}
}

// NewExternalWithHeader builds an external runner that reads exactly the named
// hit header (use when the proxy's marker is non-standard).
func NewExternalWithHeader(name, url, hitHeader string) *ExternalRunner {
	r := NewExternal(name, url)
	if hitHeader != "" {
		r.hitHeaders = []string{hitHeader}
	}
	return r
}

func (r *ExternalRunner) Name() string { return r.name }
func (r *ExternalRunner) Close()       {}

func (r *ExternalRunner) Run(samples []Sample) []Outcome {
	out := make([]Outcome, len(samples))
	for i, s := range samples {
		start := time.Now()
		req, _ := http.NewRequest(http.MethodPost, r.url+benchPath, strings.NewReader(string(s.Body)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer sk-bench")
		resp, err := r.client.Do(req)
		lat := time.Since(start)
		if err != nil || resp == nil {
			out[i] = Outcome{Hit: false, Answer: "<external error>", Latency: lat}
			continue
		}
		hit := r.isHit(resp.Header)
		body := readAndClose(resp)
		out[i] = Outcome{Hit: hit, Answer: answerOf(body), Latency: lat}
	}
	return out
}

// isHit reports whether any configured hit header is present with a truthy value.
func (r *ExternalRunner) isHit(h http.Header) bool {
	for _, name := range r.hitHeaders {
		if truthyHeader(h.Get(name)) {
			return true
		}
	}
	return false
}

// truthyHeader treats "true"/"hit"/"1"/"yes" (case-insensitive) as a cache hit.
// A "miss"/"none"/"" value is not a hit (covers X-Cache: HIT vs MISS style).
func truthyHeader(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "true", "hit", "1", "yes":
		return true
	}
	return false
}
