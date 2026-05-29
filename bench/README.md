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
(semantic serve gate) · `-fp-budget` (PASS/FAIL line) · `-latency-ms` (simulated
upstream latency) · `-out` (report path).

A sample run is checked in at [REPORT.md](./REPORT.md).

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
