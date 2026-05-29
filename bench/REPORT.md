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
| proxy startup (build) | `158µs` |
| heap after run | `0.9 MiB` |

## Per-workload: no-cache vs AgentCache

| Workload | Runner | Hit rate | Token reduction | FP rate | Upstream calls | p50 | p99 | $ saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tool-exact (25 tools × 8 repeats) | no-cache | 0.0% | — | — | 200 | 16.4ms | 19.227ms | — |
|  | agentcache | 87.5% | 87.5% | 0.00% | 25 | 178µs | 17.083ms | $0.0166 |
| semantic-paraphrase (25 intents × 8 variants) | no-cache | 0.0% | — | — | 200 | 16.355ms | 18.277ms | — |
|  | agentcache | 87.5% | 87.5% | 0.00% | 25 | 199µs | 17.184ms | $0.0184 |
| mixed (tool-exact + semantic) | no-cache | 0.0% | — | — | 240 | 16.389ms | 21.992ms | — |
|  | agentcache | 83.3% | 83.3% | 0.00% | 40 | 182µs | 17.205ms | $0.0200 |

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
  traces) and external baselines (GPTCache, LiteLLM, Helicone) plug in behind the
  `Workload` and `Runner` seams — those require their own services/network and
  are out of scope for this self-contained run.
- FP is measured exactly against the deterministic upstream (no LLM judge); for
  real-API datasets the harness exposes a judge hook in its place.
- The dependency-free bag-of-tokens embedder treats surface variants (reorder,
  case, spacing) as paraphrases; the production ONNX MiniLM embedder generalizes
  to genuinely reworded paraphrases, raising semantic hit-rate further.
