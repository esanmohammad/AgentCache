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

An **external baseline** (LiteLLM, a GPTCache wrapper, Helicone) plugs in behind
the `Runner` seam: point its upstream at the bench's fake-upstream URL and pass
`-external-url`; the runner reads an explicit cache-hit header (`x-litellm-cache-hit`
/ `x-gptcache-hit` / `x-cache`). The default run is network-free and prints "not
run" for the baseline.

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
