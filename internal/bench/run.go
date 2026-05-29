package bench

import (
	"sort"
	"time"
)

// Result is the scored outcome of one runner over one workload.
type Result struct {
	Runner         string
	Requests       int
	Hits           int
	HitRate        float64
	FalsePos       int
	FPRate         float64
	UpstreamCalls  int
	UpstreamTokens int
	TokenReduction float64 // vs the no-cache reference for the same workload
	TokensSaved    int
	USDSaved       float64
	P50, P99       time.Duration
}

// WorkloadReport pairs a workload with its per-runner results (no-cache first).
type WorkloadReport struct {
	Workload string
	Results  []Result
}

// score folds per-request outcomes into a Result. refTokens is the no-cache
// upstream token total for the same workload (the token-reduction denominator).
func score(name string, w Workload, up *Upstream, out []Outcome, refTokens int) Result {
	r := Result{Runner: name, Requests: len(out), UpstreamCalls: up.Calls(), UpstreamTokens: up.Tokens()}
	lats := make([]time.Duration, 0, len(out))
	for i, o := range out {
		lats = append(lats, o.Latency)
		if !o.Hit {
			continue
		}
		r.Hits++
		// A hit is a false positive iff it served an answer that does not match
		// this request's ground-truth intent answer.
		if o.Answer != w.Answers[w.Samples[i].Intent] {
			r.FalsePos++
		}
	}
	if r.Requests > 0 {
		r.HitRate = float64(r.Hits) / float64(r.Requests)
	}
	if r.Hits > 0 {
		r.FPRate = float64(r.FalsePos) / float64(r.Hits)
	}
	if refTokens > 0 {
		r.TokenReduction = 1 - float64(up.Tokens())/float64(refTokens)
	}
	r.P50, r.P99 = percentile(lats, 0.50), percentile(lats, 0.99)
	return r
}

// RunWorkload runs the no-cache baseline and AgentCache over w and returns both
// scored results. latency is the simulated per-call upstream latency.
func RunWorkload(w Workload, threshold float64, latency time.Duration) WorkloadReport {
	// Baseline.
	noUp := NewUpstream(w, latency)
	noRun := NewNoCache(noUp)
	noOut := noRun.Run(w.Samples)
	refTokens := noUp.Tokens()
	noRes := score("no-cache", w, noUp, noOut, refTokens)
	noRun.Close()
	noUp.Close()

	// AgentCache.
	acUp := NewUpstream(w, latency)
	acRun := NewAgentCache(acUp, threshold)
	acOut := acRun.Run(w.Samples)
	acRes := score("agentcache", w, acUp, acOut, refTokens)
	snap := acRun.Stats()
	acRes.TokensSaved = int(snap.TokensSaved)
	acRes.USDSaved = snap.USDSaved
	acRun.Close()
	acUp.Close()

	return WorkloadReport{Workload: w.Name, Results: []Result{noRes, acRes}}
}

// CoalesceResult reports the in-flight dedup win.
type CoalesceResult struct {
	Concurrent    int
	UpstreamCalls int
}

// RunCoalesce fires n byte-identical requests concurrently through a cold proxy
// and reports how many actually reached the upstream (ideal: 1).
func RunCoalesce(n int, latency time.Duration) CoalesceResult {
	body := toolBody("coalesce-key")
	w := Workload{Name: "coalesce", Samples: []Sample{{Body: body, Intent: 0}}, Answers: map[int]string{0: answerFor(0)}}
	up := NewUpstream(w, latency)
	defer up.Close()
	run := NewAgentCache(up, 0.95)
	defer run.Close()
	run.RunConcurrentSame(body, n)
	return CoalesceResult{Concurrent: n, UpstreamCalls: up.Calls()}
}

// SweepRow is one threshold point in a sweep.
type SweepRow struct {
	Threshold float64
	HitRate   float64
	FPRate    float64
}

// RunSweep replays the confusable workload at each threshold and reports the
// hit-rate / FP-rate tradeoff (each threshold gets a cold cache).
func RunSweep(w Workload, thresholds []float64, latency time.Duration) []SweepRow {
	rows := make([]SweepRow, 0, len(thresholds))
	for _, th := range thresholds {
		up := NewUpstream(w, latency)
		run := NewAgentCache(up, th)
		out := run.Run(w.Samples)
		res := score("agentcache", w, up, out, up.Tokens())
		rows = append(rows, SweepRow{Threshold: th, HitRate: res.HitRate, FPRate: res.FPRate})
		run.Close()
		up.Close()
	}
	return rows
}

func percentile(d []time.Duration, p float64) time.Duration {
	if len(d) == 0 {
		return 0
	}
	cp := append([]time.Duration(nil), d...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := int(p * float64(len(cp)-1))
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}
