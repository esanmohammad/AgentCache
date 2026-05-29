# AgentCache — Ultra-Detailed Implementation Plan (v1, full scope)

> Single static Go binary that sits in front of LLM provider APIs and caches **agent workloads**.
> Claim: *"the cache built for agent workloads, with a bounded false-positive rate."*
> Targets: OpenAI-compatible, Anthropic, and Google ADK (ADK = orchestrator → cached via provider wire).
> Scope: original v1 **plus** the entire former-v2 list, folded into v1.

---

## 0. Context

We proxy three provider **wire protocols**, not frameworks. Google ADK is an orchestrator that calls a provider underneath (ADK-native → Gemini; ADK-via-`LiteLlm` → OpenAI-compatible; ADK-via-Claude → Anthropic). So **every ADK agent is cached for free** once its client base-URL points at the proxy — no ADK-specific code. Verified against the user's `anvil` repo (`adk-adapter.ts`, `adk-anthropic-llm.ts`) and Google ADK docs (May 2026).

Everything originally deferred to v2 ships in v1: streaming (SSE), BM25 hybrid retrieval, reranker, distributed multi-instance coordination, **live** tool-selection caching, adaptive TTL, failure caching (Pattern 6), reasoning-step normalization (Pattern 4), web UI/dashboard, real multi-tenant auth.

**Locked decisions (this session):** distributed = Redis shared L2 + pub/sub (single-binary stays zero-dep; distributed is opt-in, no RediSearch dep); dashboard = embedded control SPA (view + flip per-route mode/threshold live); auth = proxy-issued keys + per-tenant namespaced cache; reranker = feature-based learned model (no second ONNX model).

---

## 0a. Live API Verification — May 2026 (anti-staleness)

| Area | State (May 2026) | Impact on plan |
|---|---|---|
| OpenAI `/v1/chat/completions` | **Supported**, not deprecated | Keep as primary adapter |
| OpenAI `/v1/responses` (Responses API) | **Now the pushed agent primitive**; `input[]`+`content[{type:input_text}]`; events `response.created/.output_item.added/.output_text.delta/.completed` ordered by `sequence_number` | **Add 2nd OpenAI adapter** `openai-responses` |
| OpenAI auto prefix-cache | Unchanged: ≥1024 tok, 128-tok increments, exact prefix, gpt-4o+ | Pattern 1 OpenAI normalize still valid |
| OpenAI Assistants API | Deprecated, sunset **Aug 26 2026** | Out of scope (don't build for it) |
| Anthropic `/v1/messages` | Unchanged | Keep |
| Anthropic prompt caching | Still `cache_control:{type:ephemeral}`; **default TTL 1h→5min (Mar 6 2026)**; `ttl:"1h"` = 2× write cost; **workspace-level isolation (Feb 5 2026)** | Pattern 1: inject explicit `ttl:"1h"` for stable prefixes; self-heal windows sized to 5-min default; tenant namespacing aligns w/ workspace isolation |
| Anthropic models/pricing | Opus 4.8 **$5/$25**, Opus 4.7 $5/$25, Sonnet 4.6 $3/$15, Haiku 4.5 $1/$5 (anvil's `opus-4-7 [15,75]` is **stale**) | Pricing must be **config-loaded**, not hardcoded |
| Gemini endpoint | `…/v1beta/models/{model}:generateContent` & `:streamGenerateContent`; **Gemini 3 is v1beta-ONLY (v1 → 404)** | Use v1beta; pin per-model API version |
| Gemini models | `gemini-3-flash`, `gemini-3-flash-preview`, `gemini-3.1-pro-preview`, `gemini-3.5-flash`, + 2.5 tier | Model list config-driven |
| Gemini function calling (HTTP) | **Supported** via `tools[].functionDeclarations` + `functionCall`/`functionResponse` parts (anvil's "CLI-only" note is wrong) | Implement tool path on Gemini wire |
| Gemini caching | **Implicit** (default, 2.5+, 90% off, prefix-based) + **explicit `cachedContent`** (min 2048 tok, 90% off). Known bug: implicit cache breaks on Gemini-3-Flash when tools defined | Pattern 1 Gemini: lean on implicit; inject explicit `cachedContent` for stable ≥2048-tok prefixes; flag the tools bug |
| Google ADK | Model-agnostic; native Gemini + all others via `LiteLlm` (OpenAI-compatible). Python/TS/Go/Java | Confirms no-ADK-code design |

**Anti-staleness rule:** model lists, API versions, and pricing live in **config loaded from LiteLLM's `model_prices_and_context_window.json`** (refreshable), seeded with the table above. Never hardcode prices in adapters.

---

## 1. Goals / Non-goals

**Goals:** transparent drop-in (base-URL swap only); 4 cache paths each independently `off|shadow|live`; continuously-measured false-positive rate; single binary default, optional cluster; embedded control dashboard; benchmark harness proving 40–70% token reduction on agent traces.

**Non-goals (prevent drift):** not a general LLM gateway (Helicone/Portkey); not an observability platform (emit OTel, don't be one); not a router/load-balancer (LiteLLM); not a fine-tuning data collector (no payloads beyond cache TTL).

---

## 2. Architecture

```
client (OpenAI chat/responses · Anthropic · Gemini · ADK · LiteLLM) ── base_url → proxy :8080
   │
   ▼
[auth: resolve tenant + upstream key] → [provider.Adapter: wire ⇄ Canonical]
   │
   ▼
classifier (ordered, first-match):
  1 coalesce(in-flight)  2 tool-result(exact)  3 prefix(Pattern1)  4 semantic(Tier3)
   │      each cache.Path: Mode(off|shadow|live) · key · TTL · threshold (per route×provider×tenant)
   ▼
store: L1 ristretto · L2 bbolt(default) │ distributed: Redis shared L2 + vector-set + pub/sub
       vectors: in-proc HNSW (brute-force <10k)
   │  miss → upstream (stream captured → Canonical) → response (+ store)
   ▼
learning/safety: shadow logger → divergence → threshold learner → adaptive TTL → drift auto-demote
                 Pattern4 reasoning-normalize · Pattern5 tool-select(live) · Pattern6 failure-cache
cross-cutting: embedder(ONNX MiniLM) · cost engine(LiteLLM prices) · obs(slog/Prom/OTel) · control SPA
/bench  standalone harness
```

---

## 3. Request lifecycle

**Non-stream miss:** decode wire→`CanonicalRequest` → auth/tenant → classifier picks path → path `Lookup` miss → `singleflight` dedup → forward to upstream (per-provider fetch pool) → decode response→`CanonicalResponse` → path `Store` (L1+L2, +Redis if distributed) → encode→wire → client. Emit metrics + (if shadow on other paths) shadow-log.

**Non-stream hit (live):** `Lookup` returns `CanonicalResponse` → encode→wire → client. Emit hit metric + $ saved. If route is **shadow**: do NOT return hit; forward real upstream, compare, log divergence, return real.

**Stream miss:** open upstream stream → tee: (a) re-encode each chunk to client in its wire format, (b) accumulate deltas → full `CanonicalResponse` → `Store` on stream end.

**Stream hit (live):** load `CanonicalResponse` → **replay** as synthetic provider-correct SSE (instant default; optional pacing).

**Failure (Pattern 6, opt-in):** upstream returns retryable error → optionally short-TTL negative-cache; coalesced retries within TTL get the cached error (no upstream hammering).

---

## 4. Canonical data model (`/internal/provider/types.go`)

```go
type Provider string // "openai-chat" | "openai-responses" | "anthropic" | "gemini"

type Role string // "system" | "user" | "assistant" | "tool"

type BlockKind string // "text" | "tool_use" | "tool_result" | "reasoning"

type Block struct {
    Kind      BlockKind
    Text      string          // text / reasoning
    ToolID    string          // tool_use.id / tool_result.tool_use_id / openai tool_call_id
    ToolName  string
    Input     json.RawMessage // tool_use args (canonicalized for keying)
    Content   string          // tool_result content
    IsError   bool
}

type Message struct { Role Role; Content []Block }

type Tool struct {
    Name        string
    Description string
    Schema      json.RawMessage // JSON Schema; hashed → tool_version
}

type CanonicalRequest struct {
    Provider Provider
    Model    string
    System   []Block
    Messages []Message
    Tools    []Tool
    Params   Params // Temperature, TopP, MaxTokens, Stream, Stop, ...
    Tenant   string // from auth; salts every cache key
    Raw      []byte // original body (passthrough fidelity / streaming replay base)
}

type Usage struct {
    InputTokens, OutputTokens         int
    CacheReadTokens, CacheWriteTokens int
    ReasoningTokens                   int
}

type CanonicalResponse struct {
    Model        string
    Content      []Block       // assistant blocks (text/tool_use/reasoning)
    StopReason   string        // normalized: "stop"|"tool_use"|"length"|"safety"
    Usage        Usage
    Raw          []byte        // canonical full body for exact replay
    StreamChunks [][]byte      // optional: original wire chunks for byte-exact stream replay
    CreatedUnix  int64         // set by caller (no Date.now in workflow scripts; stamp at store time)
}
```

**Keying canonical form** = `CanonicalRequest` with: reasoning blocks stripped (Pattern 4), tool `Input` JCS-canonicalized, volatile fields (request-id/timestamps in system) normalized, tenant prepended. JSON-serialized deterministically → SHA-256.

---

## 5. Provider adapters (`/internal/provider/*`)

```go
type Adapter interface {
    Name() Provider
    Routes() []Route                                   // method+path → handler
    Upstream() string                                  // base URL (config-overridable)
    ParseRequest(body []byte) (*CanonicalRequest, error)
    ParseResponse(body []byte) (*CanonicalResponse, error)
    EncodeResponse(*CanonicalResponse) ([]byte, error) // canonical → wire (non-stream)
    // streaming
    DecodeStream(r io.Reader, sink func(Delta)) (*CanonicalResponse, error) // accumulate → full
    EncodeStream(*CanonicalResponse, w io.Writer, pace PacePolicy) error     // replay synthetic SSE
    // native-cache control (Pattern 1)
    InjectPrefixCache(req *CanonicalRequest, boundary int) []byte            // provider-specific
    Pricing(model string) (inPerM, outPerM, cacheReadPerM, cacheWritePerM float64, ok bool)
}
```

### 5.1 `openai-chat` — `/v1/chat/completions`
- Request: `messages[]`, `tools[].function{name,description,parameters}`, `tool_calls[].function{name,arguments(JSON string)}`, tool role + `tool_call_id`.
- Stream: `data: {chunk}\n\n` … `data: [DONE]\n\n`; accumulate `choices[].delta.content`; **tool args by `tool_calls[i].index`** (split/out-of-order); usage in final chunk (`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`).
- Pattern 1: **normalize** trivial prefix drift (timestamps/IDs in system) so OpenAI's auto prefix-cache (≥1024 tok) stops getting busted. No injection needed.

### 5.2 `openai-responses` — `/v1/responses` *(NEW, May 2026)*
- Request: `input[]` with `content[{type:"input_text"|"input_image"|…}]`, `instructions` (system), `tools[]`, `previous_response_id` (server-side state — **note:** stateful chaining complicates keying; key on full reconstructed input, ignore `previous_response_id`, or refuse-to-cache when present + `store:true`).
- Stream events: `response.created` → `response.output_item.added` → `response.output_text.delta` (append by `sequence_number`) → `response.output_item.done` → `response.completed`. Tool calls via `response.function_call_arguments.delta`.
- Map `input_text`→Text block, function-call items→ToolUse, `function_call_output`→ToolResult. Usage in `response.usage`.

### 5.3 `anthropic` — `/v1/messages`
- Request: top-level `system`; content blocks `tool_use{id,name,input}` / `tool_result{tool_use_id,content,is_error}`; `tools[].input_schema`.
- Stream events: `message_start`→`content_block_start`→`content_block_delta`(`text_delta`|`input_json_delta`)→`content_block_stop`→`message_delta`→`message_stop`; **parse tool `input` from accumulated `partial_json` on `content_block_stop`**; usage = `message_start.usage` + `message_delta.usage` (incl. `cache_read_input_tokens`/`cache_creation_input_tokens`); mid-stream `event: error` → map via retryable set.
- Pattern 1: inject `cache_control:{type:"ephemeral","ttl":"1h"}` at detected boundary **after N confirmations** (explicit 1h because default is now 5min); self-heal on hit-rate drop within 5-min windows.

### 5.4 `gemini` — `/v1beta/models/{model}:generateContent` (+ `:streamGenerateContent`)
- Request: `contents[].parts[]`, `systemInstruction.parts[]`, `tools[].functionDeclarations[]`; tool loop via `functionCall{name,args}` / `functionResponse{name,response}` parts.
- Stream: `data: {GenerateContentResponse}\n\n` cumulative; accumulate `candidates[0].content.parts[].text`; take **last** `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`, `cachedContentTokenCount`, `thoughtsTokenCount`); no `[DONE]`, stream closes.
- Pin **v1beta** (Gemini 3). Pattern 1: rely on **implicit** caching; inject **explicit `cachedContent`** for stable prefixes ≥2048 tok. Guard the Gemini-3-Flash implicit-cache-with-tools bug (fall back to explicit/treat as uncacheable when detected).

---

## 6. Classifier (`/internal/classifier`)

Ordered, first-match-wins; consults per-route mode. Returns `(path, decision)`. Pseudologic:
```
if inFlight(hash) → coalesce
else if hasTools && recentToolUse(history) → tool-result
else if stablePrefixDetected(tenant, apiKey) → prefix
else → semantic
```
Each path is independently gated (`off|shadow|live`) per `(path, provider, tenant)`; `off` = always forward; `shadow` = forward + log; `live` = serve hits ≥ threshold.

---

## 7. Cache paths (`/internal/cache/*`)

### 7.1 coalesce (Pattern 3) — `singleflight.Group` on canonical hash. Zero risk. Ships M2.
### 7.2 tool (Pattern 2) — exact, zero risk
- Canonicalize args via **JCS (RFC 8785)**: recursive key sort, number/string normalization, documented null handling. Key = `SHA256(tool_name + jcs(args) + tool_version)`; `tool_version = SHA256(tool.Schema)` (auto-invalidates on schema change).
- TTL per-tool (default 5min, override). Per-tool loose-match opt-in (case-insensitive enums, numeric tolerance). **Default strict.**
- If no solid Go JCS lib → write ~200-line canonicalizer (`/internal/cache/tool/jcs.go`).
### 7.3 prefix (Pattern 1) — provider-aware native-cache assist
- Rolling window (last K bodies) per `(tenant, api_key)`; compute LCP; if >1KB stable over N confirmations → mark boundary.
- Inject per §5 (Anthropic `cache_control ttl:1h`; OpenAI normalize-drift; Gemini explicit `cachedContent`≥2048).
- LRU `(tenant,api_key,prefix_hash) → {offset, hitCount, lastHit}`; self-heal: drop+re-detect when rolling hit-rate < threshold (sized to 5-min Anthropic window).
### 7.4 semantic (Tier 3) — confidence-gated
1. Embed query (ONNX MiniLM, 384-dim) → HNSW top-K (brute-force <10k).
2. BM25 lexical top-K (in-proc inverted index over normalized request text).
3. **RRF fusion** of the two rank lists.
4. **Feature-based reranker** (logistic/GBDT) over `{cosine, bm25, lenRatio, prefixOverlap, toolSetMatch, sameModel}` → score.
5. Gate by per-route threshold (default 0.95 free-text; 1.0 tool). Below → miss.

---

## 8. Storage (`/internal/store`)

```go
type KV interface { Get(ctx, key) ([]byte, bool, error); Set(ctx, key, val, ttl) error; Del(ctx, key) error }
type VectorIndex interface { Add(id, vec, meta); Search(vec, k) []Hit; Remove(id) }
```
- **L1**: ristretto (LRU, cost-based). **L2**: bbolt (default; buckets per path; value = gob/proto `CanonicalResponse`). **Redis** optional via go-redis (same KV iface).
- **Vectors**: in-proc HNSW (`coder/hnsw` eval, else minimal); brute-force fallback <10k.
- **Key schema**: `{tenant}:{path}:{provider}:{model}:{hash}` (tenant first → isolation).
- **Distributed mode** (opt-in): Redis = shared L2 + vector set (`vec:{tenant}:{id}`→blob); each instance **hydrates** its in-proc HNSW from the set on boot + on pub/sub `vec.add`; channel `agentcache.invalidate` broadcasts `{key|prefix}` deletions; channel `agentcache.prefix` shares prefix-detection state so instances converge. No RediSearch dependency.

---

## 9. Embedder (`/internal/embed`) — **#1 RISK, M0 spike**
- ONNX Runtime Go bindings, `all-MiniLM-L6-v2` (384-dim, ~80MB, ~3ms CPU). Bundled.
- Interface `Embed(text) ([]float32, error)`; **stub hash-embedder** lets Tier-3 plumbing land before ONNX is proven.
- **Spike (M0):** verify Go ONNX bindings load + run on darwin/linux in a static-ish binary. If they fight us → sidecar process (kills single-binary story → reposition). **Decide in week 1.**

---

## 10. Shadow, learning & safety (`/internal/shadow`)

- **Divergence record**: `{ts, tenant, path, provider, model, reqHash, cached, real, similarity, match, latencyDelta}` → bbolt bucket + dashboard.
- **Threshold learner**: per `(path,provider,tenant)`, from shadow sample, find min similarity where match-rate > 99.5%; expose learned threshold; manual override.
- **Adaptive TTL**: track hit-rate decay + shadow match-rate over rolling windows; set TTL keeping projected FP under budget.
- **Drift auto-demote**: live routes keep a permanent shadow sample; if match-rate drops below bar → auto-revert route to `shadow` + alert.
- **Pattern 4 (reasoning normalization)**: strip Anthropic `thinking`, OpenAI `reasoning`/`reasoning_details`, Gemini thoughts from the **keying** canonical form (store full response).
- **Pattern 5 (tool-selection)**: cache `(goal_embedding, tool_set_hash) → decision`. Ships **live**, gated by learned threshold, permanent shadow sample retained; auto-demote on drift. Compare decisions using Pattern-2 canonicalization.
- **Pattern 6 (failure cache)**: negative-cache retryable upstream errors (status/body via anvil retryable set: 408/425/429/502/503/504/0 + body patterns `insufficient_quota|rate_limit|overloaded|resource_exhausted|…`) with short TTL (1–2s + jitter) + circuit-breaker. **Off by default**, per-route opt-in.

---

## 11. Streaming (`/internal/proxy/stream.go`)
- **Capture-on-miss**: `Adapter.DecodeStream` accumulates per §5 rules while a tee re-emits original chunks to client; on end, store `CanonicalResponse` (+ optional original `StreamChunks` for byte-exact replay).
- **Replay-on-hit**: `Adapter.EncodeStream` emits provider-correct synthetic SSE (OpenAI chat `data:`+`[DONE]`; openai-responses event sequence; Anthropic event sequence; Gemini `data:` lines). `PacePolicy`: instant default; optional per-chunk delay.

---

## 12. Auth & tenancy (`/internal/auth`)
- Proxy mints keys → `proxyKey → {tenant, upstreamKey, quota, routeOverrides}` (bbolt/redis). Header `Authorization: Bearer <proxyKey>`.
- **Tenant salts every cache key** (no cross-tenant hits — security-critical; aligns with Anthropic workspace isolation).
- Passthrough mode retained for single-tenant (tenant derived from hash of upstream key).
- Per-tenant quotas + per-tenant route config overrides. Dashboard writes go through this layer.

---

## 13. Dashboard (`/internal/dashboard`, Go `embed`)
- Embedded static SPA + JSON API: hit-rate per path/provider/tenant, shadow divergence log, FP-rate, $/tokens saved (via cost engine), prefix registry, recent hits/misses.
- **Live controls**: flip per-route `off/shadow/live`, edit thresholds/TTL (persisted via config/auth). Auth-gated.

## 14. Observability (`/internal/obs`)
- `slog` JSON logs (fields: tenant, path, provider, model, decision, similarity, latency, saved_usd).
- Prometheus `/metrics`: `cache_requests_total{path,provider,decision}`, `cache_hit_ratio`, `fp_rate`, `tokens_saved_total`, `usd_saved_total`, `proxy_latency_seconds{quantile}`, `upstream_errors_total`, `shadow_divergence_total`.
- OpenTelemetry spans: classify → lookup → upstream → store.

## 15. Cost engine (`/internal/cost`) — anti-staleness
- Load `model_prices_and_context_window.json` (LiteLLM format: `input_cost_per_token`, `output_cost_per_token`, `cache_read_input_token_cost`, `cache_creation_input_token_cost`) at boot; refreshable via config path/URL. Seed fallback table from §0a. `$ saved = cached_input_tokens × input_cost + output_tokens × output_cost` adjusted for cache discounts.

---

## 16. Config (`/configs/agentcache.yaml`)
```yaml
server: { addr: ":8080" }
storage:
  l2: { driver: bbolt, path: ./agentcache.db }   # or redis
  redis: { addr: "", distributed: false }         # distributed mode toggle
embedder: { model: all-MiniLM-L6-v2, path: ./models/minilm.onnx, dim: 384 }
cost: { prices_path: ./model_prices.json, refresh: 24h }
providers:
  openai-chat:      { upstream: https://api.openai.com }
  openai-responses: { upstream: https://api.openai.com }
  anthropic:        { upstream: https://api.anthropic.com }
  gemini:           { upstream: https://generativelanguage.googleapis.com, api_version: v1beta }
routes:                       # per path × provider; tenant overrides merge on top
  coalesce: { mode: live }
  tool:     { mode: live, ttl: 5m, strict: true }
  prefix:   { mode: live, min_prefix_bytes: 1024, confirmations: 3,
              anthropic_ttl: 1h, gemini_min_explicit_tokens: 2048 }
  semantic: { mode: shadow, threshold: 0.95, ttl: 30m,
              hybrid: { bm25: true, rrf: true, reranker: feature } }
patterns:
  reasoning_normalize: true
  tool_selection: { mode: live, threshold: learned, shadow_sample: 0.05 }
  failure_cache: { mode: off, ttl: 2s, jitter: true }
auth: { mode: proxy_keys }   # or passthrough
tenancy: { namespace_cache: true }
dashboard: { enabled: true, path: /_ac, auth: true }
```

---

## 17. Repo layout
```
/cmd/proxy
/internal/provider {types.go, openai_chat.go, openai_responses.go, anthropic.go, gemini.go, registry.go}
/internal/classifier
/internal/cache {coalesce, tool/(+jcs.go), prefix, semantic/(hnsw,bm25,rrf,reranker)}
/internal/store {l1_ristretto.go, l2_bbolt.go, redis.go, vector_hnsw.go, distributed.go}
/internal/embed {embed.go, onnx.go, stub.go}
/internal/shadow {logger.go, threshold.go, adaptive_ttl.go, drift.go, pattern4.go, pattern5.go, pattern6.go}
/internal/auth /internal/cost /internal/obs /internal/config /internal/dashboard
/internal/proxy {handler.go, stream.go}
/configs  /bench  /models
```

## 18. Dependencies
`go-chi/chi/v5`, `dgraph-io/ristretto`, `go.etcd.io/bbolt`, `redis/go-redis/v9`, `coder/hnsw` (eval), ONNX runtime Go bindings (spike), `prometheus/client_golang`, `go.opentelemetry.io/otel`, std `log/slog`. JCS: lib-or-roll.

---

## 19. Milestones (tasks + acceptance criteria)

**M0 — Spine + ONNX spike**
- Go module; chi `:8080`; `provider.Adapter` seam + registry; `openai-chat` passthrough (non-stream); `cache.Path` iface + `Mode`; classifier (coalesce only); `slog`; Prometheus stub; auth skeleton (passthrough).
- ONNX spike: load+run MiniLM in Go on darwin+linux.
- **AC:** `go build ./... && go test ./...` green; integration test asserts proxied == direct OpenAI (modulo trace headers); `/metrics` scrapes; spike verdict (single-binary vs sidecar) recorded.

**M1 — Benchmark harness (own repo)** — datasets (ShareGPT, agent traces, synthetic tool-heavy); baselines (GPTCache, LiteLLM, Helicone, no-cache); metrics (hit-rate, FP via LLM-judge rubric on 500-hit sample, p50/p99, $/1M, mem/size/startup). **AC:** reproducible run produces a baseline table.

**M2 — Tiers 1+2 + storage + coalescing** — tool JCS hash; prefix LCP detect; `singleflight`; bbolt L2; ristretto L1. **AC:** JCS equivalence unit tests (key order/number/whitespace); coalesce test (N concurrent identical → 1 upstream); tool exact-hit test.

**M3 — Anthropic + Gemini + Responses adapters** — parse→canonical for `anthropic`, `gemini` (v1beta + function calling), `openai-responses`. **AC:** golden request/response fixtures per provider; ADK smoke (LiteLlm→openai-chat, native→gemini, claude→anthropic) all hit cache.

**M4 — Semantic Tier 3** — ONNX embedder + HNSW + confidence gating. **AC:** known-duplicate pairs hit above threshold; near-miss pairs stay below.

**M5 — Hybrid retrieval** — BM25 + RRF + feature reranker. **AC:** hybrid beats cosine-only on a labeled set (precision@1).

**M6 — Shadow + learning** — divergence logging; threshold learner; adaptive TTL; drift auto-demote. **AC:** synthetic shadow logs → learned threshold yields >99.5% match; injected drift → auto-demote fires.

**M7 — Risky patterns** — Pattern 5 live promotion; Pattern 4 normalization; Pattern 6 failure cache. **AC:** P4 — reasoning-only diff still matches; P5 — wrong-tool below threshold never served; P6 — retry storm against failing upstream collapses to 1 call.

**M8 — Streaming** — capture+replay SSE for all 4 wire formats. **AC:** capture real stream → reconstruct → replay → client-visible content byte-equivalent per provider.

**M9 — Distributed + auth** — Redis shared L2 + vector hydration + pub/sub; proxy keys + namespaced cache + quotas. **AC:** 2 instances + Redis: write on A → hit on B; invalidation propagates; two tenants → no cross-tenant hit; quota enforced.

**M10 — Dashboard + launch** — embedded control SPA; full bench run + hit/FP iteration; docs + blog + launch. **AC:** dashboard toggles route mode live; bench shows 40–70% token reduction with FP under budget.

---

## 20. Testing strategy
Unit (JCS, LCP, RRF, threshold math, retryable classifier); golden fixtures per adapter; integration (httptest fake upstreams; coalesce; streaming capture/replay); cluster (2 nodes + Redis); security (cross-tenant isolation, no payload retention beyond TTL); bench (end-to-end vs baselines).

## 21. Risks
1. ONNX Go bindings (M0 spike; sidecar fallback). 2. FP-rate measurement credibility (LLM-judge rubric). 3. Streaming parity across 4 wire formats (anvil reference de-risks). 4. Cross-tenant leakage (explicit tests). 5. Responses API stateful `previous_response_id` complicates keying (key on full input or refuse-to-cache when present). 6. Provider drift — mitigated by config-loaded models/prices/api-versions. 7. Scope — milestones independently shippable.

## 22. Verification / Definition of Done
- `go build ./… && go test ./…` green; `golangci-lint` clean.
- Drop-in proof: real OpenAI(chat+responses)/Anthropic/Gemini SDK + an ADK agent (LiteLlm, native Gemini, Claude) each work by base-URL swap and register cache hits.
- Streaming replay byte-equivalent per provider.
- Cluster + tenant isolation tests pass.
- `/bench` shows 40–70% token reduction on agent traces with measured FP-rate under budget; GPTCache flat on the same traffic.

---

## Sources (May 2026 verification)
- OpenAI: [Migrate to Responses API](https://platform.openai.com/docs/guides/migrate-to-responses), [Deprecations](https://developers.openai.com/api/docs/deprecations), [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching), [Streaming](https://developers.openai.com/api/docs/guides/streaming-responses)
- Anthropic: [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [Pricing](https://platform.claude.com/docs/en/about-claude/pricing), [Models](https://platform.claude.com/docs/en/about-claude/models/overview), [TTL change](https://dev.to/whoffagents/claude-prompt-caching-in-2026-the-5-minute-ttl-change-thats-costing-you-money-4363)
- Gemini: [Caching](https://ai.google.dev/gemini-api/docs/caching), [Gemini 3 guide](https://ai.google.dev/gemini-api/docs/gemini-3), [API versions](https://ai.google.dev/gemini-api/docs/api-versions), [Function calling](https://ai.google.dev/gemini-api/docs/function-calling)
- ADK: [Models](https://google.github.io/adk-docs/agents/models/), [LiteLLM bridge](https://google.github.io/adk-docs/agents/models/litellm/)
