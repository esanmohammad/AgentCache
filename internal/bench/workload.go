// Package bench is AgentCache's reproducible, network-free benchmark harness
// (PLAN.md §19 M1). It replays synthetic agent workloads through the real proxy
// against a deterministic fake upstream that doubles as the false-positive ground
// truth, and reports hit-rate, token reduction, FP-rate, latency percentiles, and
// dollars saved versus a no-cache baseline.
//
// Why synthetic + in-process: it needs no API keys or network, is bit-for-bit
// reproducible from a seed, and gives an EXACT false-positive count (the fake
// upstream's answer for a request is the ground truth, so a hit that serves a
// different intent's answer is provably an FP — no LLM judge required). Real
// datasets (ShareGPT, captured agent traces) and external baselines (GPTCache,
// LiteLLM, Helicone) plug in behind the Workload and Runner seams; see README.
package bench

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"
)

// Sample is one request in a workload together with its ground-truth intent. A
// cache hit is "correct" iff it serves the answer for THIS sample's intent;
// serving any other intent's answer is a false positive.
type Sample struct {
	Body   []byte // provider-native (openai-chat) request bytes
	Intent int
	// Kind labels the sample's role in a credibility workload (M21): "canonical",
	// "paraphrase", or "hard_negative". Empty for the synthetic workloads. It lets
	// the scorer separate genuine-rewording RECALL (hits on paraphrases) from
	// lexical FALSE POSITIVES (hits on shared-vocabulary hard negatives).
	Kind string
}

// Sample kinds for the reworded credibility workload (M21).
const (
	KindCanonical    = "canonical"
	KindParaphrase   = "paraphrase"
	KindHardNegative = "hard_negative"
)

// Workload is a named sequence of requests plus the per-intent answers the fake
// upstream returns (the FP ground truth).
type Workload struct {
	Name    string
	Samples []Sample
	Answers map[int]string
}

// newRNG returns a deterministic generator seeded from seed (reproducible runs).
func newRNG(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15)) }

func token(i int) string { return fmt.Sprintf("tk%04d", i) }

func answerFor(intent int) string { return fmt.Sprintf("answer-for-intent-%d", intent) }

// chatBody builds a tool-less openai-chat request for a plain user query. With no
// tools it routes to the semantic lane.
func chatBody(query string) []byte {
	b, _ := json.Marshal(map[string]any{
		"model":    "gpt-4o",
		"messages": []map[string]string{{"role": "user", "content": query}},
	})
	return b
}

// toolBody builds a tool-bearing openai-chat request whose trailing message is a
// tool result, so the classifier routes it to the exact tool lane. Identical
// `key` values produce byte-identical bodies (exact-cache hits); distinct keys
// produce distinct cache keys.
func toolBody(key string) []byte {
	return []byte(`{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"lookup","description":"d","parameters":{"type":"object"}}}],"messages":[` +
		`{"role":"user","content":"lookup ` + key + `"},` +
		`{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"k\":\"` + key + `\"}"}}]},` +
		`{"role":"tool","tool_call_id":"c1","content":"` + key + `-result"}]}`)
}

// variant renders a surface variant of a token set: word order shuffled, random
// case and spacing. For the bag-of-tokens baseline embedder these variants share
// the same token multiset, so they embed at cosine ~1.0 — a faithful "paraphrase"
// for that embedder and a reliable semantic hit. (The production ONNX embedder
// generalizes to genuinely reworded paraphrases.)
func variant(rng *rand.Rand, toks []string) string {
	cp := append([]string(nil), toks...)
	rng.Shuffle(len(cp), func(i, j int) { cp[i], cp[j] = cp[j], cp[i] })
	for i := range cp {
		if rng.IntN(3) == 0 {
			cp[i] = strings.ToUpper(cp[i])
		}
	}
	sep := " "
	if rng.IntN(2) == 0 {
		sep = "  "
	}
	return strings.Join(cp, sep)
}

// intentTokens returns a distinct token set for an intent: a per-intent unique
// token plus a few shared "filler" tokens, so distinct intents stay well below
// the serve threshold of one another.
func intentTokens(intent int) []string {
	return []string{token(1000 + intent), token(1001 + intent), "the", "of", "value", token(2000 + intent)}
}

// GenSemantic builds a paraphrase workload: `intents` distinct intents, each with
// `variantsPer` surface variants, interleaved so the first variant of each intent
// misses (and is stored) and the rest hit. Well-separated intents => FP ≈ 0.
func GenSemantic(seed uint64, intents, variantsPer int) Workload {
	rng := newRNG(seed)
	w := Workload{Name: fmt.Sprintf("semantic-paraphrase (%d intents × %d variants)", intents, variantsPer), Answers: map[int]string{}}
	for i := 0; i < intents; i++ {
		w.Answers[i] = answerFor(i)
	}
	for v := 0; v < variantsPer; v++ { // round-robin: variant v of every intent
		for i := 0; i < intents; i++ {
			w.Samples = append(w.Samples, Sample{Body: chatBody(variant(rng, intentTokens(i))), Intent: i})
		}
	}
	return w
}

// GenToolExact builds an exact-repeat workload: `keys` distinct tool calls, each
// repeated `repeats` times, shuffled. The first occurrence of each key misses;
// the rest are byte-exact hits. FP is structurally 0 (same bytes => same intent).
func GenToolExact(seed uint64, keys, repeats int) Workload {
	rng := newRNG(seed)
	w := Workload{Name: fmt.Sprintf("tool-exact (%d tools × %d repeats)", keys, repeats), Answers: map[int]string{}}
	var samples []Sample
	for k := 0; k < keys; k++ {
		w.Answers[k] = answerFor(k)
		body := toolBody(fmt.Sprintf("key%04d", k))
		for r := 0; r < repeats; r++ {
			samples = append(samples, Sample{Body: body, Intent: k})
		}
	}
	rng.Shuffle(len(samples), func(i, j int) { samples[i], samples[j] = samples[j], samples[i] })
	w.Samples = samples
	return w
}

// GenMixed concatenates a tool-exact and a semantic workload (independent intent
// spaces) and shuffles, modelling a blended agent trace.
func GenMixed(seed uint64) Workload {
	tool := GenToolExact(seed, 20, 6)
	sem := GenSemantic(seed^7, 20, 6)
	rng := newRNG(seed ^ 99)
	w := Workload{Name: "mixed (tool-exact + semantic)", Answers: map[int]string{}}
	// Offset semantic intents so the two spaces don't collide — and give them
	// globally-unique ANSWER strings too (answerFor(off+i), not answerFor(i)), so
	// every distinct intent in the merged space has a distinct answer. That keeps
	// the FP ground truth exact even if a future routing bug ever crossed the two
	// lanes (otherwise tool intent i and semantic intent off+i would share text
	// and a cross-lane mis-serve could be scored as correct).
	const off = 100000
	for i := range tool.Answers {
		w.Answers[i] = answerFor(i)
	}
	for i := range sem.Answers {
		w.Answers[off+i] = answerFor(off + i)
	}
	for _, s := range tool.Samples {
		w.Samples = append(w.Samples, s)
	}
	for _, s := range sem.Samples {
		w.Samples = append(w.Samples, Sample{Body: s.Body, Intent: off + s.Intent})
	}
	rng.Shuffle(len(w.Samples), func(i, j int) { w.Samples[i], w.Samples[j] = w.Samples[j], w.Samples[i] })
	return w
}

// GenConfusable builds the threshold-sweep workload: `pairs` clusters of two
// intents whose token sets overlap heavily (cosine ~0.9 between clusters, ~1.0
// within), with DIFFERENT answers. A low serve threshold lets a query match the
// other cluster's stored entry — a false positive — while a high threshold does
// not, so sweeping the threshold traces the FP/hit-rate tradeoff.
func GenConfusable(seed uint64, pairs, variantsPer int) Workload {
	rng := newRNG(seed)
	w := Workload{Name: fmt.Sprintf("confusable (%d pairs × %d variants)", pairs, variantsPer), Answers: map[int]string{}}
	// Cluster p: shared base tokens + one distinguishing token per side.
	tokensFor := func(p, side int) []string {
		base := []string{token(5000 + p), token(5001 + p), token(5002 + p), token(5003 + p),
			token(5004 + p), token(5005 + p), token(5006 + p), token(5007 + p), token(5008 + p)}
		return append(base, token(6000+p*2+side)) // 9 shared + 1 distinct => cosine 9/10 = 0.9
	}
	for p := 0; p < pairs; p++ {
		for side := 0; side < 2; side++ {
			intent := p*2 + side
			w.Answers[intent] = answerFor(intent)
			for v := 0; v < variantsPer; v++ {
				w.Samples = append(w.Samples, Sample{Body: chatBody(variant(rng, tokensFor(p, side))), Intent: intent})
			}
		}
	}
	rng.Shuffle(len(w.Samples), func(i, j int) { w.Samples[i], w.Samples[j] = w.Samples[j], w.Samples[i] })
	return w
}
