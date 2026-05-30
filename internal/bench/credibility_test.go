package bench

import (
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// rewordedTestThreshold matches the cmd/bench default; the bag baseline must miss
// the disjoint paraphrases far below it.
const rewordedTestThreshold = 0.55

// TestRewordedCorpusLoads: the gold corpus parses and has the structure the
// credibility claim needs — clusters with disjoint paraphrases AND shared-vocab
// hard negatives, plus a provenance note.
func TestRewordedCorpusLoads(t *testing.T) {
	c, err := LoadReworded()
	if err != nil {
		t.Fatal(err)
	}
	if c.Provenance == "" {
		t.Error("corpus must carry a _provenance note")
	}
	var paras, negs int
	for _, cl := range c.Clusters {
		if cl.Canonical == "" || cl.Answer == "" {
			t.Errorf("cluster missing canonical/answer: %+v", cl)
		}
		paras += len(cl.Paraphrases)
		negs += len(cl.HardNegatives)
		// A hard negative must have its OWN distinct answer (else a hit on it could
		// not be scored as a false positive).
		for _, n := range cl.HardNegatives {
			if n.Answer == "" || n.Answer == cl.Answer {
				t.Errorf("hard negative must have a distinct non-empty answer: cluster=%q neg=%+v", cl.Canonical, n)
			}
		}
	}
	if paras < 5 || negs < 3 {
		t.Errorf("corpus too small to be credible: %d paraphrases, %d hard negatives", paras, negs)
	}
}

// TestRewordedDeterministic: GenReworded(seed) is reproducible and canonical-first.
func TestRewordedDeterministic(t *testing.T) {
	a, b := GenReworded(7), GenReworded(7)
	if len(a.Samples) != len(b.Samples) {
		t.Fatalf("sample counts differ: %d vs %d", len(a.Samples), len(b.Samples))
	}
	nCanon := 0
	for _, cl := range mustCorpus(t).Clusters {
		_ = cl
		nCanon++
	}
	for i := range a.Samples {
		if string(a.Samples[i].Body) != string(b.Samples[i].Body) || a.Samples[i].Intent != b.Samples[i].Intent || a.Samples[i].Kind != b.Samples[i].Kind {
			t.Fatalf("sample %d differs between identical seeds (non-deterministic)", i)
		}
	}
	// The first nCanon samples are all canonicals (so they miss and populate the corpus).
	for i := 0; i < nCanon; i++ {
		if a.Samples[i].Kind != KindCanonical {
			t.Fatalf("sample %d should be a canonical (canonical-first invariant), got %q", i, a.Samples[i].Kind)
		}
	}
}

// TestBagFailsToRecall is the central credibility assertion (DIAGNOSTIC, default
// build): the lexical bag embedder MUST NOT recall the disjoint-vocabulary
// paraphrases. If it did, the workload would not be genuinely hard. (Under -tags
// onnx the MEASURED twin in credibility_onnx_test.go asserts the opposite.)
func TestBagFailsToRecall(t *testing.T) {
	_, recall, semantic := RunReworded(7, rewordedTestThreshold, 0)
	if semantic {
		t.Skip("semantic embedder build: recall is MEASURED elsewhere, not a DIAGNOSTIC")
	}
	if recall.Paraphrases == 0 {
		t.Fatal("no paraphrase samples scored")
	}
	if recall.Recall >= 0.10 {
		t.Errorf("bag paraphrase recall = %.1f%% (%d/%d); must be < 10%% (workload not disjoint enough)",
			recall.Recall*100, recall.ParaphraseHits, recall.Paraphrases)
	}
}

// TestRewordedFPScoringExact: a hit serving a hard negative's wrong answer is
// counted as a false positive (the exact, judge-free FP the reworded workload
// provides). On the bag at this threshold the shared-vocabulary hard negatives
// false-hit a canonical, so HardNegFP must be > 0 — demonstrating the bag's
// danger and proving FP scoring works.
func TestRewordedFPScoringExact(t *testing.T) {
	_, recall, semantic := RunReworded(7, rewordedTestThreshold, 0)
	if semantic {
		t.Skip("semantic build: hard negatives should NOT false-hit; asserted in the onnx twin")
	}
	if recall.HardNegatives == 0 {
		t.Fatal("no hard-negative samples scored")
	}
	if recall.HardNegFP == 0 {
		t.Errorf("expected the bag to false-hit shared-vocabulary hard negatives (provable FP), got 0")
	}
}

// TestRewordedTenantIsolation: a canonical stored under tenant A is NEVER served
// to tenant B. An exact repeat under A hits (proving the entry exists); the same
// body under B misses (proving isolation) — independent of embedder quality.
func TestRewordedTenantIsolation(t *testing.T) {
	w := GenReworded(7)
	up := NewUpstream(w, 0)
	defer up.Close()
	run := NewAgentCache(up, rewordedTestThreshold)
	defer run.Close()

	canonical := w.Samples[0].Body           // a canonical (canonical-first)
	run.HitAs("sk-tenantA", canonical)       // miss: store under A
	if !run.HitAs("sk-tenantA", canonical) { // exact repeat under A: hit
		t.Fatal("an exact repeat under the same tenant should hit (precondition)")
	}
	if run.HitAs("sk-tenantB", canonical) { // same body, different tenant: MUST miss
		t.Error("tenant isolation breach: tenant A's stored entry was served to tenant B")
	}
}

// TestWilsonInterval: known-value checks for the small-sample CI used on live FP.
func TestWilsonInterval(t *testing.T) {
	// 0/12 successes at 95% => [0, ~0.24] (the honest "0% FP" is really up to ~24%).
	lo, hi := WilsonInterval(0, 12, 1.96)
	if lo != 0 {
		t.Errorf("0/12 lower bound = %v, want 0", lo)
	}
	if hi < 0.20 || hi > 0.30 {
		t.Errorf("0/12 upper bound = %.3f, want ~0.247", hi)
	}
	// n=0 => vacuous [0,1].
	if lo, hi := WilsonInterval(0, 0, 1.96); lo != 0 || hi != 1 {
		t.Errorf("n=0 interval = [%v,%v], want [0,1]", lo, hi)
	}
	// All successes stay within [0,1] and the upper bound is 1.
	if lo, hi := WilsonInterval(10, 10, 1.96); lo <= 0 || lo > 1 || hi != 1 {
		t.Errorf("10/10 interval = [%v,%v], want lo in (0,1], hi=1", lo, hi)
	}
	// Midpoint sanity: 50/100 is centered near 0.5 with a few-percent margin.
	if lo, hi := WilsonInterval(50, 100, 1.96); math.Abs((lo+hi)/2-0.5) > 0.02 {
		t.Errorf("50/100 interval [%v,%v] not centered near 0.5", lo, hi)
	}
}

// TestGoldScoring: human-gold labels produce an exact FP count + Wilson CI, with
// zero LLM judge calls.
func TestGoldScoring(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "gold.jsonl")
	content := strings.Join([]string{
		`# a comment line is ignored`,
		`{"query":"q1","served":"a1","correct":true}`,
		``,
		`{"query":"q2","served":"a-wrong","correct":false}`,
		`{"query":"q3","served":"a3","correct":true}`,
	}, "\n")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	labels, err := LoadGold(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(labels) != 3 {
		t.Fatalf("loaded %d labels, want 3 (comment+blank ignored)", len(labels))
	}
	s := ScoreGold(labels)
	if s.N != 3 || s.FalsePos != 1 {
		t.Errorf("gold score N=%d FP=%d, want N=3 FP=1", s.N, s.FalsePos)
	}
	if s.FPLo < 0 || s.FPHi > 1 || s.FPHi <= s.FPRate {
		t.Errorf("gold CI [%v,%v] around FP=%v looks wrong", s.FPLo, s.FPHi, s.FPRate)
	}
	// A malformed line fails loudly (a typo can't understate FP).
	bad := filepath.Join(dir, "bad.jsonl")
	_ = os.WriteFile(bad, []byte(`{not json}`), 0o600)
	if _, err := LoadGold(bad); err == nil {
		t.Error("a malformed gold line must error")
	}
}

// TestExternalHitHeaderScoring: the ExternalRunner reads an explicit cache-hit
// header from a fake external proxy and scores hit/miss + exact FP against the
// ground truth (the fake proxy forwards to the bench's deterministic upstream).
func TestExternalHitHeaderScoring(t *testing.T) {
	w := GenToolExact(1, 2, 1) // 2 distinct keys, 1 each — simple, deterministic answers
	up := NewUpstream(w, 0)
	defer up.Close()

	// Fake external proxy: forwards to the bench upstream and marks a repeat body as
	// a cache hit via X-Litellm-Cache-Hit (an explicit header, not a latency guess).
	seen := map[string]bool{}
	proxy := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		body := readReqBody(r)
		hit := seen[string(body)]
		seen[string(body)] = true
		// Forward to the real bench upstream to get the ground-truth answer.
		fwd := post(&http.Client{Timeout: time.Minute}, up.URL()+benchPath, body)
		if hit {
			rw.Header().Set("X-Litellm-Cache-Hit", "true")
		}
		rw.Header().Set("Content-Type", "application/json")
		_, _ = rw.Write(fwd)
	}))
	defer proxy.Close()

	ext := NewExternal("litellm", proxy.URL)
	// Send each key twice: first miss, second a (correctly-served) hit.
	samples := append(append([]Sample(nil), w.Samples...), w.Samples...)
	out := ext.Run(samples)
	res := scoreOutcomes("litellm", w, out)
	if res.Hits == 0 {
		t.Fatal("external runner read no cache hits from the explicit header")
	}
	if res.FalsePos != 0 {
		t.Errorf("external FP = %d, want 0 (proxy forwards the true answer)", res.FalsePos)
	}
}

// TestReportHonestySection: the rendered report ALWAYS carries the "What this
// benchmark does NOT prove" section and the repeat-ceiling caveat.
func TestReportHonestySection(t *testing.T) {
	rep, _, semantic := RunReworded(7, rewordedTestThreshold, 0)
	md := RenderReport([]WorkloadReport{rep}, CoalesceResult{Concurrent: 4, UpstreamCalls: 1}, nil, Meta{
		Seed: 7, Threshold: rewordedTestThreshold, EmbedderSemantic: semantic, ExternalRan: false,
	})
	for _, want := range []string{
		"What this benchmark does NOT prove",
		"repeat-ratio ceiling",
		"does NOT do semantic recall",
		"not run", // external baseline disclosure
	} {
		if !strings.Contains(md, want) {
			t.Errorf("report missing required honesty text: %q", want)
		}
	}
}

func mustCorpus(t *testing.T) rewordedCorpus {
	t.Helper()
	c, err := LoadReworded()
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func readReqBody(r *http.Request) []byte {
	b := make([]byte, 0, 1024)
	buf := make([]byte, 1024)
	for {
		n, err := r.Body.Read(buf)
		b = append(b, buf[:n]...)
		if err != nil {
			break
		}
	}
	_ = r.Body.Close()
	return b
}
