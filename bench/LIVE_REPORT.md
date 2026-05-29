# AgentCache — Live Benchmark (real provider APIs)

_real provider APIs_

Real traffic through the real proxy to real provider endpoints. Token reduction
is the share of total token demand served from cache; the FP-rate is judged by
an LLM (Claude) on a sample of non-exact (surface-variant) cache hits. API keys
are read from the env file and never logged.

| Provider | Model | Threshold | Requests | Hit rate | Token reduction | Tokens saved | $ saved | p50 hit | p50 miss | Judged | FP rate | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anthropic | claude-haiku-4-5 | 0.95 | 40 | 80.0% | 80.0% | 2408 | $0.0097 | 236µs | 1.091986s | 12 | 0.0% (0/12) | 0 |
| gemini | gemini-2.5-flash | 0.95 | 40 | 60.0% | 80.0% | 6312 | $0.0152 | 328µs | 4.453018s | 12 | 0.0% (0/12) | 10 |
| opencode | kimi-k2.6 | 0.95 | 40 | 80.0% | 80.0% | 13760 | $0.0331 | 286µs | 5.465045s | 12 | 0.0% (0/12) | 0 |

_Notes: FP rate is an LLM (Claude) judgment over a bounded sample of
surface-variant hits — exact-repeat hits are correct by construction and not
judged, and a small live sample plus an imperfect judge means the FP figure is
indicative, not exact (the synthetic harness measures FP exactly). `Errors` are
transient upstream failures (e.g. free-tier rate limits), which lower the hit
rate because an errored miss isn't cached. p50-hit vs p50-miss is the latency
win (a served hit never touches the network). Token reduction is the share of
total token demand served from cache. Numbers vary run-to-run (live traffic)._
