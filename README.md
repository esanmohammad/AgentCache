<div align="center">

# 🪂 AgentCache

### The cache built for agent workloads — with a bounded false-positive rate.

**One static Go binary. Point your base URL at it. Cut tokens, latency, and spend
on repetitive agent traffic — across OpenAI, Anthropic, Gemini, and Google ADK —
without changing a line of client code.**

`drop-in` · `multi-provider` · `streaming` · `semantic + exact` · `self-calibrating` · `single-binary or clustered`

</div>

---

## Why

Agents are *repetitive*. They re-run the same tool calls, re-ask the same
questions with trivially different phrasing, retry the same prompts, and replay
the same multi-step plans — thousands of times. A generic HTTP cache can't help
(bodies differ by a timestamp), and a naïve semantic cache is dangerous (it
serves confident wrong answers).

**AgentCache is purpose-built for this traffic.** It understands each provider's
wire format, caches at four levels of increasing cleverness, and — critically —
**measures its own false-positive rate continuously** and automatically backs off
any cache lane that starts being wrong.

---

## Drop-in: change the base URL, nothing else

AgentCache speaks the providers' real wire protocols, so your existing SDKs and
agents just work. Because Google **ADK** runs on a provider underneath
(LiteLlm → OpenAI, native → Gemini, Claude → Anthropic), **every ADK agent is
cached for free** the moment its client points here.

```python
# OpenAI (chat or responses)
client = OpenAI(base_url="http://localhost:8080/v1", api_key=...)

# Anthropic
client = Anthropic(base_url="http://localhost:8080", api_key=...)

# Gemini
genai.configure(client_options={"api_endpoint": "localhost:8080"})

# Google ADK — no special handling; it speaks one of the above
```

Your provider key flows through untouched in passthrough mode; turn on proxy keys
when you want per-tenant isolation, quotas, and a key your clients never see the
real upstream credential behind.

---

## Four cache lanes, ordered by risk

Every request is classified (first match wins) into the safest lane that applies.
Each lane is independently set to **`off` · `shadow` · `live`** per route, provider,
and tenant.

| Lane | Pattern | Risk | What it does |
|---|---|---|---|
| **Coalesce** | in-flight dedup | zero | N identical concurrent requests collapse to **one** upstream call. |
| **Tool** | exact | zero | Identical tool call + unchanged schema → byte-exact replay (JCS-canonicalized, RFC 8785). |
| **Prefix** | native-cache assist | zero | Detects a stable prompt prefix per (tenant, caller); on confirmation it splices the provider's *own* prompt-cache marker into the outbound request — **real for Anthropic** (`cache_control`). OpenAI & Gemini IMPLICIT prefix-cache automatically upstream, so nothing is injected for them (a `prefix_confirmed ≫ prefix_injected` gap is expected). Gemini **EXPLICIT `cachedContent`** is built ([M23](./PLAN_V2.md)) — created off the hot path, tenant-isolated, fail-open, default-off/on-when-configured (`routes.prefix.gemini_explicit_cache`, billable). Never serves from cache; never affects the cache key ([M16](./PLAN_V2.md)). |
| **Semantic** | Tier 3 | gated | Embedding + BM25 retrieval, RRF fusion, a feature reranker, and a **confidence gate** — serves a near-duplicate only above a calibrated similarity threshold.¹ |

> ¹ The **default** embedder is a dependency-free **lexical baseline** (feature
> hashing — captures token overlap, not meaning), so out of the box the semantic
> lane is closest to a paraphrase-tolerant *near-exact* matcher and defaults to
> `shadow` (it observes, it doesn't serve). A real sentence embedder drops in
> behind the same interface — either `provider: onnx` (all-MiniLM-L6-v2, a
> `-tags onnx` rebuild) or **`provider: remote`**, a pure-Go HTTP backend that
> calls any OpenAI-compatible `/v1/embeddings` endpoint (OpenAI, or a local
> **Ollama**/vLLM server) with config alone. Of the four rows, **Tool** and **Semantic** are the
> two that classify-and-serve; **Coalesce** is an in-flight wrapper and **Prefix**
> is an assist lane (it injects a native-cache hint upstream but never serves a
> cached response itself).

---

## Safe by construction

- **Bounded false-positive rate.** Every approximate (semantic) route keeps a
  permanent **shadow sample**: a fraction of live hits are re-checked against the
  real upstream. A **threshold learner** finds the lowest similarity that still
  clears your target match-rate; an **adaptive TTL** keeps projected FP under
  budget (opt-in `learning.adaptive_ttl`); and **drift auto-demote** reverts a
  live route to shadow the instant its match-rate slips — the cache fails *toward
  forwarding*, never toward wrong answers.
- **Second-stage serve verifier** (opt-in). Embedding cosine can't separate
  *entity-swap* near-duplicates — "capital of **Germany**?" scores higher against a
  cached "...**France**?" than a genuine reword does. Enable
  `routes.semantic.serve_verifier` and a content-aware **LLM judge** (any
  OpenAI-compatible endpoint — a local **Ollama** works) gates each live hit: it
  reads the new request and the cached *answer* and **vetoes** (forwards) if the
  answer doesn't truly apply. It can only turn a hit into a miss, so it *prevents*
  false positives, never causes them — the gate that lets semantic serve live safely.
- **Tenant isolation is structural.** No request can ever be served another
  tenant's response. Keys are length-prefixed and salted by `(tenant, provider,
  model)`; each semantic namespace has its own index. A proxy key is never
  forwarded upstream.
- **Shadow before live.** Promote a lane only after you've watched it be right.

---

## Streaming, fully

SSE in, SSE out. On a miss AgentCache **tees** the live upstream stream to your
client byte-for-byte while capturing it; on a hit it **replays** a
provider-correct synthetic stream. Works for OpenAI chat + responses, Anthropic,
and Gemini.

---

## Single binary today, cluster when you need it

- **Default:** one dependency-light static binary. In-memory L1 (ristretto) over
  on-disk L2 (bbolt). No external services.
- **Distributed (opt-in):** point it at **Redis** for a shared L2, cross-instance
  cache invalidation, and semantic vector hydration over pub/sub — write on one
  node, hit on another. No RediSearch dependency.

---

## See what it's doing

- **Embedded dashboard** at `/_ac` (token-gated): live hit-rate, **`$` and tokens
  saved**, per-route stats, recent activity — and **flip any route's mode
  (`off`/`shadow`/`live`) live**, no restart.
- **Prometheus** `/metrics`: `cache_hit_ratio`, `fp_rate`, `tokens_saved_total`,
  `usd_saved_total`, `proxy_latency_seconds`, and more.
- **`X-AgentCache`** header on every response (`hit` / `miss` / `passthrough`).
- **Cost engine** loads LiteLLM-format prices and **reloads them on the configured
  interval** (fail-safe — a bad reload keeps the prior prices), never hardcoded, so
  the dollars-saved number is real.

---

## Quickstart

```bash
go build -o agentcache ./cmd/proxy
./agentcache -config configs/agentcache.yaml      # listens on :8080
```

```bash
# prove it: same request twice, second is a cache hit
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}' -i | grep -i x-agentcache
```

Minimal config (`configs/agentcache.yaml` — everything has sane defaults):

```yaml
server: { addr: ":8080" }
storage:
  l2: { driver: bbolt, path: ./agentcache.db }
  redis: { addr: "", distributed: false }     # flip to cluster mode here
routes:
  coalesce: { mode: live }
  tool:     { mode: live, ttl: 5m, strict: true }
  prefix:   { mode: live }
  semantic: { mode: shadow, threshold: 0.95 } # start in shadow, promote when proven
patterns:
  tool_selection: { mode: live, threshold: learned }
  failure_cache:  { mode: off }               # opt-in: collapse retry storms
auth: { mode: passthrough }                    # or proxy_keys (per-tenant)
dashboard: { enabled: true, path: /_ac, auth: true, token: "" }
```

---

## What it is — and isn't

**Is:** a transparent, agent-aware caching proxy with a measured safety margin.

**Isn't:** a general LLM gateway, an observability platform, a router/load-balancer,
or a fine-tuning data collector. It emits OTel-style signals; it doesn't try to be
the dashboard you already have. (No payloads are retained beyond cache TTL.)

---

## Docs

- **[ARCHITECTURE.md](./ARCHITECTURE.md)** — the system map and diagrams.
- **[CODE_FLOW.md](./CODE_FLOW.md)** — how a request moves through the code.
- **[PLAN.md](./PLAN.md)** — the full design, provider details, and milestones.
- **[PLAN_V2.md](./PLAN_V2.md)** — the remediation & production-hardening roadmap
  (M11–M22): what's real today, what's roadmap, and how each gap gets closed.
- **[CLAUDE.md](./CLAUDE.md)** — contributor/agent guidance and invariants.
- **[bench/README.md](./bench/README.md)** — the benchmark harness (synthetic +
  live), and the checked-in [synthetic](./bench/REPORT.md) and
  [live](./bench/LIVE_REPORT.md) reports.

---

## Status

Built milestone-by-milestone (M0 → M10 + the M1 bench): the spine, the four cache
lanes, multi-provider adapters, semantic + hybrid retrieval, the shadow/learning
safety layer, the risky patterns (live tool-selection, reasoning normalization,
failure cache), streaming, distributed + multi-tenant auth, the cost engine +
dashboard, and the benchmark harness. `go test -race ./...` green; tenant
isolation enforced and tested.

**Production-hardening underway** ([PLAN_V2.md](./PLAN_V2.md)): **M11** (graceful
shutdown, server timeouts, `/readyz`, body cap, overload limits), **M12** (adaptive
TTL wired into the live store path), and **M13** (cost-price refresh, runtime
proxy-key API, strict config validation, and a boot self-check + this honesty pass)
are done. Next on the path: a real semantic embedder (M14) and the cacheability
gate (M15). The plan is explicit about what's real today vs roadmap.

### Proven on real provider APIs

The [live benchmark](./bench/LIVE_REPORT.md) runs the real proxy against real
endpoints and judges false positives with an LLM (Claude). On a repeat-heavy
workload across **Claude, Gemini, and OpenCode** (an OpenAI-compatible gateway):

| Provider | Hit rate | Token reduction | FP rate (LLM-judged) | p50 hit vs miss |
|---|---:|---:|---:|---:|
| Claude (Haiku 4.5) | 80% | 80% | 0% (0/12) | 0.24ms vs 1.1s |
| Gemini 2.5 Flash | 60%¹ | 80% | 0% (0/12) | 0.33ms vs 4.5s |
| OpenCode (kimi-k2.6) | 80% | 80% | 0% (0/12) | 0.29ms vs 5.5s |

A served cache hit returns from memory instead of a network round-trip — the
**memory-hit vs network** latency gap shown above (dominated by provider latency,
a plumbing demonstration, not an SLA) — and spends **zero** tokens. The synthetic
harness ([bench/REPORT.md](./bench/REPORT.md)) measures FP exactly (no LLM judge).
¹Gemini's lower hit rate is free-tier rate-limit errors, not cache misses. Run it
yourself: `go run ./cmd/livebench -provider anthropic,gemini,opencode`.

> **Read these numbers honestly.** The **~87%** token reduction is the
> repeat-ratio *ceiling* of a repeat-heavy workload (`1 − 1/repeats`), not a field
> hit-rate. The live **0% FP is N=12** — a Wilson 95% interval puts the true rate
> at roughly **[0%, 25%]**, not zero; use `-max-judge 60`, the cross-family
> `-judge2`, or a human `-gold` set for a tighter, non-tautological figure. The
> surface-variant "paraphrases" embed at cosine ~1.0 on the default bag-of-words
> embedder (token-shuffles, not genuine rewordings); real paraphrase recall is the
> `reworded` workload, MEASURED with a real embedder (`-tags onnx`). That run
> (all-MiniLM-L6-v2) recalls ~50% of disjoint-vocab paraphrases the bag misses — but
> shows cosine **cannot** separate entity-swap near-duplicates (a hard negative like
> "capital of Germany" scores *higher* than a genuine reword of "capital of France"),
> which is precisely why semantic stays in `shadow` behind the threshold learner. See
> [bench/README.md](./bench/README.md) §Credibility.

<div align="center">

*Cache aggressively. Stay correct. Prove it.*

</div>
