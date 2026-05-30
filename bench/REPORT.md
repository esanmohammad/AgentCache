# AgentCache — Benchmark Report

_Generated seed=42 scale=1_

Reproducible, network-free harness (`internal/bench`). The fake upstream is the
false-positive ground truth: a cache hit serving a different intent's answer is
a provable FP. Token reduction is measured against the no-cache baseline run.

| Parameter | Value |
|---|---|
| seed | `42` |
| semantic threshold | `0.95` |
| simulated upstream latency | `15ms` |
| FP budget | `1.0%` |
| Go | `go1.26.2` |
| proxy startup (build) | `207µs` |
| heap after run | `0.9 MiB` |

## Per-workload: no-cache vs AgentCache

| Workload | Runner | Hit rate | Token reduction | FP rate | Upstream calls | p50 | p99 | $ saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tool-exact (25 tools × 8 repeats) | no-cache | 0.0% | — | — | 200 | 17.273ms | 21.949ms | — |
|  | agentcache | 87.5% | 87.5% | 0.00% | 25 | 141µs | 17.627ms | $0.0166 |
| semantic-paraphrase (25 intents × 8 variants) | no-cache | 0.0% | — | — | 200 | 17.24ms | 20.6ms | — |
|  | agentcache | 87.5% | 87.5% | 0.00% | 25 | 116µs | 19.899ms | $0.0184 |
| mixed (tool-exact + semantic) | no-cache | 0.0% | — | — | 240 | 17.278ms | 20.86ms | — |
|  | agentcache | 83.3% | 83.3% | 0.00% | 40 | 136µs | 18.357ms | $0.0200 |
| reworded (6 clusters, disjoint-vocab paraphrases + shared-vocab hard negatives) | no-cache | 0.0% | — | — | 30 | 17.186ms | 19.408ms | — |
|  | agentcache | 20.0% | 18.6% | 100.00% | 24 | 17.245ms | 17.807ms | $0.0013 |

## Coalescing (Pattern 3)

64 byte-identical requests fired **concurrently** through a cold cache reached
the upstream **1** time(s) — in-flight dedup collapses a thundering herd to one
real call (ideal: 1).

## Threshold sweep (confusable intents) — the FP/hit-rate dial

Heavily-overlapping intent pairs with different answers. A low serve threshold
lets a query match the other cluster (false positives); raising it trades a
little hit-rate for a lower FP-rate. This is the knob the threshold learner
turns automatically.

| Threshold | Hit rate | FP rate | Under budget (1.0%)? |
|---:|---:|---:|:---:|
| 0.80 | 96.5% | 82.01% | ❌ |
| 0.85 | 91.7% | 54.55% | ❌ |
| 0.90 | 91.7% | 54.55% | ❌ |
| 0.95 | 83.3% | 0.00% | ✅ |
| 0.99 | 83.3% | 0.00% | ✅ |

## Notes

- The synthetic workloads model agent repetitiveness (exact tool re-calls,
  paraphrased questions, mixed traces). Real datasets (ShareGPT, captured agent
  traces) plug in behind the `Workload` seam.
- FP is measured exactly against the deterministic upstream (no LLM judge); for
  real-API datasets the harness exposes a judge hook in its place.
- Embedder for this run: **lexical bag-of-words baseline (DIAGNOSTIC)**.
- External baseline: **not run** (pass `-external-url` to include one; the
  default run is network-free).

## What this benchmark does NOT prove

- **The headline hit-rate is a repeat-ratio ceiling, not a field estimate.** A
  workload of N requests with R repeats each can hit at most `1 − 1/R`; e.g. 8
  requests per key caps hit-rate at 87.5%. That is an arithmetic property of the
  workload's repetitiveness, not a measurement of how often a real deployment hits.
- **The bag baseline does NOT do semantic recall.** The surface workload's
  "paraphrases" are token-shuffles that embed at cosine ~1.0 on the bag embedder —
  exact duplicates in disguise. Genuine rewording (disjoint vocabulary) is the
  separate `reworded` workload, which the bag build is REQUIRED to miss (a
  DIAGNOSTIC). Real paraphrase recall is MEASURED only under `-tags onnx` / a
  configured remote embedder.
- **FP is exact only against the fake upstream.** The provable-FP guarantee holds
  because the deterministic upstream is the ground truth. For real APIs, FP is an
  LLM/human judgment (see the live bench's cross-family judge + `-gold` path) with
  a reported confidence interval — not an exact count.
- **Latency ratios are memory-hit vs network-round-trip**, dominated by the
  simulated upstream latency — they are a plumbing demonstration, not a SLA.
- **No external baseline was run**, so AgentCache's numbers are not yet compared
  against LiteLLM/GPTCache here.
