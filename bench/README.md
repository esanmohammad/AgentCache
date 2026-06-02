# /bench — AgentCache benchmark harness

A reproducible, **network-free** benchmark that replays synthetic agent workloads
through the *real* proxy and reports cache effectiveness against a no-cache
baseline. No API keys, no external services, deterministic from a seed.

```bash
go run ./cmd/bench                          # Markdown report to stdout
go run ./cmd/bench -out bench/REPORT.md      # also write the report
go run ./cmd/bench -scale 4 -threshold 0.90  # bigger workload, looser gate
go test ./internal/bench/ -race              # the harness's own tests
```

Flags: `-seed` (reproducibility) · `-scale` (workload size ×) · `-threshold`
(semantic serve gate) · `-reworded-threshold` (gate for the credibility workload)
· `-fp-budget` (PASS/FAIL line) · `-latency-ms` (simulated upstream latency) ·
`-require-semantic` (fail unless built `-tags onnx`) · `-external-url` /
`-external-name` (benchmark a third-party cache as a baseline) · `-out`.

A sample run is checked in at [REPORT.md](./REPORT.md).

## Credibility (what the numbers do and do NOT prove) — M21

This harness is honest about its own limits; every report ends with a **"What
this benchmark does NOT prove"** section. The key caveats:

- **The headline hit-rate is a repeat-ratio *ceiling*, not a field estimate.** A
  workload of R repeats per key can hit at most `1 − 1/R` (8 repeats ⇒ 87.5%).
  That is arithmetic, not a measurement of real-deployment hit-rate.
- **The default (bag) embedder does NOT do semantic recall.** The *surface*
  workload's "paraphrases" are token-shuffles that embed at cosine ~1.0 on the
  bag baseline — exact duplicates in disguise. The separate **`reworded`**
  workload (`internal/bench/testdata/reworded.json`) uses **disjoint-vocabulary**
  paraphrases the bag is *required to miss* (a **DIAGNOSTIC**: the run asserts
  paraphrase recall < 10%). Real recall is **MEASURED** only with a genuine
  embedder — build `-tags onnx` (or wire a remote embedder) and run with
  `-require-semantic`. The corpus also carries **shared-vocabulary hard
  negatives** (same words, different question) that a lexical matcher false-hits
  (a provable FP) but a real embedder should not.
- **Exact FP holds only against the fake upstream.** For real APIs, FP is a
  judgment with a reported **Wilson 95% confidence interval** (a small sample like
  0/12 is not "0%" but ≈ [0%, 25%]), optionally cross-checked by a second
  model family and/or a human-`-gold` label set (zero judge calls).
- **Latency ratios are memory-hit vs network-round-trip**, dominated by the
  simulated upstream latency — a plumbing demonstration, not an SLA.

### Measured ONNX run (2026-06-02, `all-MiniLM-L6-v2`)

The `reworded` workload was run with a **real** embedder for the first time — ONNX
MiniLM provisioned locally (`-tags onnx`, `ORT_DYLIB_PATH` → the `onnxruntime_go`
bundled `libonnxruntime`, model + `vocab.txt` fetched out of band and gitignored).
`TestRewordedMeasuredRecall` records the result, and it is more honest — and more
useful — than the original aspiration:

- **Semantic capture is real.** At a recall-favoring cosine gate (0.50) the model
  recalls **~50% (9/18)** of the disjoint-vocabulary paraphrases — the lexical bag
  baseline is *required to miss* these (the DIAGNOSTIC asserts < 10%). A real
  embedder clearly captures meaning, not token overlap. (11 of the 18 clear the 0.50
  floor against *their own* canonical in the table below; recall counts the 9 whose
  nearest neighbour across **all** clusters is still their own cluster — the other 2
  are pulled to a closer entry in a *different* cluster and serve the wrong answer.)
- **But cosine alone cannot bound the dangerous FP class.** The corpus's hard
  negatives are surface-near-identical **entity swaps**, and their cosine is
  **interleaved with — and usually exceeds —** the genuine paraphrases':

  | Cluster (canonical) | Paraphrase cosines (disjoint vocab) | Hard-neg cosine (1 word swapped) |
  |---|---|---|
  | capital of **France** | 0.713 · 0.646 · 0.559 | **0.673** (Germany) |
  | sort linked list **efficiently** | 0.458 · 0.589 · 0.568 | **0.814** (alphabetically) |
  | **photosynthesis** for a plant | 0.605 · 0.546 · 0.583 | **0.717** (respiration) |
  | **crashing** worker | 0.397 · 0.552 · 0.419 | **0.745** (slow) |
  | duplicate **emails** | 0.476 · 0.628 · 0.527 | **0.661** (phone) |
  | two writes **atomic** | 0.408 · 0.405 · 0.253 | **0.678** (reads consistent) |

  So there is **no single cosine threshold** that recalls paraphrases while rejecting
  the entity swaps: the recall gate (0.50) also serves **all 6/6** hard-negative FPs,
  and the FP-free gate (0.85) recalls **0%**. The negation/antonym guard does not
  help — these differ by *entities/content nouns*, not polarity tokens. **This is
  exactly why the semantic lane ships in `shadow` and is gated by the threshold
  learner + drift auto-demote, not a fixed cosine floor** — a real embedder makes
  paraphrase matching *possible*, but the entity-swap residual is bounded by the
  safety layer, not by the embedding itself. CI compiles the `onnx` tag and runs the
  pure-Go tokenizer/pooling tests, but does not run inference (no native lib/model
  provisioned in CI).

### Serve-verifier proof — the entity-swap FPs go away (2026-06-02)

The second-stage serve verifier (Tier-0 #1) is what makes the safety layer concrete.
`internal/bench` `TestRewordedVerifierProof` (env-gated, `AC_OLLAMA_PROOF=1`) runs the
whole reworded corpus through the **real** stack — a local Ollama `nomic-embed-text`
embedder plus the `gemma3:4b` LLM-judge verifier — with the verifier OFF then ON.
`nomic-embed-text` scores "capital of France" vs "...Germany" at cosine **~1.0**
(it cannot tell them apart at all), so a pure-cosine lane serves every swap:

| config | paraphrase recall | entity-swap FP |
|---|---:|---:|
| cosine only | 6/18 (33%) | **6/6 (100%)** |
| + serve verifier | 4/18 (22%) | **0/6 (0%)** |

Every entity-swap false positive is removed. The two lost recall hits are conservative
**false-vetoes** — they simply forward (safe), never serve a wrong answer — the
deliberate "when in doubt, reject" posture of a fail-safe gate. Notes: (1) the recall
*level* is low because this corpus is adversarially disjoint-vocab and `nomic` rates
such rewordings near the gate; the **contrast** (FP 6→0, recall preserved) is the
result, not the absolute recall. (2) A *bigger* judge is not automatically better —
`gemma4:e4b` was more lenient (2–3/6); the veto-biased prompt matters more than size.
(3) Run in CI? No — it needs a live Ollama; it is a reproducible local proof.

An **external baseline** (LiteLLM, a GPTCache wrapper, Helicone) plugs in behind
the `Runner` seam: point its upstream at the bench's fake-upstream URL and pass
`-external-url`; the runner reads an explicit cache-hit header (`x-litellm-cache-hit`
/ `x-gptcache-hit` / `x-cache`). The default run is network-free and prints "not
run" for the baseline.

### Tier-2 ANN crossover — NSW vs brute-force search (2026-06-02)

The opt-in `routes.semantic.index: hnsw` swaps the exact O(n) brute-force cosine scan
for an in-process single-layer **NSW** ANN index (`store.NSW`). `internal/store`
`BenchmarkVectorSearch` measures single-query Search latency at dim 384 across corpus
sizes (run: `go test ./internal/store/ -run='^$' -bench=BenchmarkVectorSearch -benchmem`):

| per-namespace corpus | brute | NSW | speedup |
|---|---:|---:|---:|
| 1,000 | 549 µs | 491 µs | 1.1× |
| 5,000 | 2.71 ms | 914 µs | 3.0× |
| 20,000 | 13.8 ms | 1.30 ms | 10.6× |
| 100,000 | 57.4 ms | 1.57 ms | **36×** |

Brute scales **linearly** (≈104× slower for 100× the data); NSW stays **near-constant**
(≈3.2× for 100× the data) and at scale also allocates less per query (84 KB vs brute's
3.2 MB, since brute builds a hit slice over the whole corpus). Crossover is at ≤1k
vectors; the win is decisive by 5k. (Absolute µs are inflated by concurrent load during
this run — the *scaling relationship* is the result.) NSW recall@k vs brute ground truth
is asserted in `TestNSW_RecallVsBrute_*` (random recall@1 ≈ 0.97, clustered ≈ 1.0) and
survives 25% in-graph tombstones at recall@10 ≈ 1.0 (`TestNSW_RecallSurvivesTombstones`).
What this does **NOT** prove: recall on the project's REAL embeddings (bag/MiniLM) at the
0.95 serve threshold is not yet measured end-to-end — and since NSW is approximate, a
recall miss is only ever a cache miss, never a wrong serve (the cosine threshold + serve
verifier still gate correctness). NSW is also not order-independent, so distributed
instances with divergent hydration orders can have slightly different hit-rates.

## Live mode (real provider APIs)

`cmd/livebench` runs the same proxy against **real** provider endpoints, so the
numbers are measured on actual model traffic. False positives are scored by an
**LLM judge** (Claude) on a sample of surface-variant cache hits, since real
responses aren't a deterministic ground truth.

```bash
# keys are read from ~/.anvil/.env (or -env <path>) and NEVER logged
go run ./cmd/livebench -provider anthropic                 # Claude (default Haiku)
go run ./cmd/livebench -provider gemini -model gemini-2.5-flash
go run ./cmd/livebench -provider opencode -model kimi-k2.6  # OpenAI-compatible gateway
go run ./cmd/livebench -provider anthropic,gemini,opencode -out bench/LIVE_REPORT.md
```

Flags add `-provider` (comma-separated), `-judge` / `-max-judge` (LLM-judged FP,
bounded; default 60), `-judge2` (a cross-family Gemini judge — reports how often
two model families agree on the FP verdict), `-workload surface|reworded`
(`reworded` = disjoint-vocab paraphrases, MEASURED only under `-tags onnx`),
`-gold <file.jsonl>` (report a **human-labeled** FP rate with a Wilson CI and
**zero** judge calls — the credible, non-tautological number), `-bases` /
`-repeats` / `-variants` (workload size), `-opencode-url`. **These make real,
billable API calls** — keep the workload small. Live FP is reported with a Wilson
95% CI. A sample live run is checked in at [LIVE_REPORT.md](./LIVE_REPORT.md).

## What it measures

- **Hit-rate** and **token reduction** vs a no-cache baseline, per workload
  (tool-exact, semantic-paraphrase, mixed).
- **False-positive rate**, measured *exactly*: the fake upstream is the ground
  truth — its answer for a request is fixed by that request's intent, so a cache
  hit that serves a different intent's answer is a provable FP. No LLM judge
  needed for the synthetic set (the judge hook is for real-API datasets).
- **Coalescing** — a concurrent burst of identical requests collapsing to one
  upstream call.
- **Threshold sweep** — the FP/hit-rate tradeoff as the semantic serve threshold
  moves; this is the dial the threshold learner turns automatically.
- **Footprint** — proxy startup and post-run heap.

## How it's wired

| File | Role |
|---|---|
| `internal/bench/workload.go` | Deterministic workload generators (`GenToolExact`, `GenSemantic`, `GenMixed`, `GenConfusable`). |
| `internal/bench/upstream.go` | The fake provider + FP ground truth (`body → intent → answer`), call/token counters, injectable latency. |
| `internal/bench/runner.go` | `NoCacheRunner` (baseline) and `AgentCacheRunner` (the real `proxy.Handler` in-process, tool + semantic lanes live). |
| `internal/bench/run.go` | Orchestration + scoring (hit-rate, token reduction, FP, percentiles, `$` saved). |
| `internal/bench/report.go` | Markdown report renderer. |
| `cmd/bench/main.go` | CLI entrypoint. |

## Extending it

- **Real datasets** (ShareGPT, captured agent traces): implement a `Workload`
  producer that emits `Sample{Body, Intent}` from the dataset; supply the
  ground-truth answers (or wire an LLM-judge in place of the exact comparison).
- **External baselines** (GPTCache, LiteLLM, Helicone): implement the `Runner`
  interface against the running service. They require their own
  process/network, so they're not part of this self-contained default.

## Reading the numbers

Token reduction tracks request repetitiveness: the synthetic workloads are
deliberately repeat-heavy (e.g. 8 variants per intent → ~87% reduction). The
**40–70%** headline in the README is the target for *real* agent traces, which
are less uniformly repetitive; this harness demonstrates the mechanism and the
bounded-FP property, and is where real-trace numbers get published.
