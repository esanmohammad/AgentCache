# AgentCache — Architecture

A single static Go binary that sits in front of LLM provider APIs and caches
**agent workloads**, with a continuously-measured, bounded false-positive rate.
It speaks the providers' own wire protocols, so any client — including Google
ADK — is cached by a base-URL swap with zero client code changes.

> This document is the map. For the line-by-line request walk-through see
> [CODE_FLOW.md](./CODE_FLOW.md); for the full design rationale and milestone
> history see [PLAN.md](./PLAN.md).

---

## 1. System context

```mermaid
flowchart LR
  subgraph Clients
    OAI["OpenAI SDK<br/>(chat · responses)"]
    ANT["Anthropic SDK"]
    GEM["Gemini SDK"]
    ADK["Google ADK<br/>(LiteLlm · native · Claude)"]
  end

  Clients -->|base_url → :8080| PX["AgentCache proxy"]

  PX -->|miss → forward| UP1["api.openai.com"]
  PX -->|miss → forward| UP2["api.anthropic.com"]
  PX -->|miss → forward| UP3["generativelanguage.googleapis.com"]

  PX --- OBS["/metrics · slog · dashboard /_ac"]
  PX -. optional .- REDIS[("Redis<br/>shared L2 + pub/sub")]
```

ADK is **not** a wire protocol — it is an orchestrator that calls a provider
underneath (ADK-native → Gemini, ADK-via-`LiteLlm` → OpenAI-compatible,
ADK-via-Claude → Anthropic). Cache the three provider wires and every ADK agent
is cached for free.

---

## 2. Component view

```mermaid
flowchart TB
  IN["HTTP request"] --> AUTH["auth<br/>Authenticator → tenant + upstream key + quota"]
  AUTH --> ADAPT["provider.Adapter<br/>wire ⇄ CanonicalRequest"]
  ADAPT --> CLS["classifier<br/>ordered first-match → cache.Decision"]
  CLS --> LANES

  subgraph LANES["cache lanes — each off | shadow | live per (path,provider,tenant)"]
    direction LR
    L1["coalesce<br/>singleflight"]
    L2["tool<br/>exact · JCS · RawHash"]
    L3["prefix<br/>assist lane · injects Anthropic cache_control on a confirmed prefix (M16); OpenAI/Gemini auto"]
    L4["semantic<br/>Tier 3: cosine + BM25 + RRF + reranker<br/>lexical bag embedder today · real model: roadmap (M14)"]
  end

  LANES --> STORE
  subgraph STORE["store"]
    direction LR
    K1["L1 ristretto"] --- K2["L2 bbolt (default)"]
    K2 -. distributed .- K3["Redis shared L2 + vector set + bus"]
    VEC["VectorIndex (in-proc brute-force)"]
  end

  LANES -->|miss| FETCH["upstream fetch pool<br/>(per-provider, credential-rewritten)"]
  FETCH --> ADAPT

  LANES --- LEARN["shadow / learning & safety"]
  subgraph LEARN[" "]
    direction LR
    SH["divergence log → threshold learner →<br/>adaptive TTL → drift auto-demote"]
    PT["Pattern 4 reasoning-normalize ·<br/>Pattern 5 tool-select (live) ·<br/>Pattern 6 failure cache"]
  end

  STORE --- XC["cross-cutting: embedder · cost engine · obs (slog/Prom) · control SPA"]
```

| Package | Responsibility |
|---|---|
| `cmd/proxy` | Composition root: load config, build every component, wire routes, listen. |
| `internal/provider` | The `Adapter` seam + 4 wire adapters; the provider-neutral canonical data model (`types.go`); streaming decode/encode. |
| `internal/classifier` | Ordered, first-match, side-effect-free lane selection; reads the live mode registry. |
| `internal/cache` | `Path`/`Scored`/`Mode` contracts; the runtime `Modes` registry; lanes in subpackages (`coalesce`, `tool`, `prefix`, `semantic`) + `jcs` + `keying`. |
| `internal/store` | `KV` (L1 ristretto / L2 bbolt / Redis) + `VectorIndex` (brute-force) + the distributed tier (`Distributed`, `Bus`, `RedisVectorReplicator`). |
| `internal/embed` | `Embedder` interface + a dependency-free feature-hashing baseline (`Bag`, the only embedder shipped — lexical overlap, not meaning); a real ONNX/remote embedder is roadmap (PLAN_V2 M14). |
| `internal/shadow` | The whole learning/safety layer: divergence recorder, threshold learner, adaptive TTL, drift detector, and Patterns 4/5/6. |
| `internal/auth` | Passthrough + proxy-key authentication, the proxy-key `KeyStore`, per-tenant `QuotaLimiter`, upstream-credential rewriting. |
| `internal/cost` | LiteLLM-format price engine + `$`/token-saved estimation. |
| `internal/dashboard` | Embedded control-plane SPA + JSON API + live mode controls. |
| `internal/obs` | slog JSON logger + a private-registry Prometheus metric set. |
| `internal/config` | YAML config loader with built-in defaults. |
| `internal/proxy` | The HTTP front door: `handler.go` (non-stream) + `stream.go` (SSE capture/replay). |
| `internal/bench` | Benchmark harness: synthetic workloads with a fake-upstream FP ground truth (`cmd/bench`) and a live runner against real APIs with an LLM-judged FP (`cmd/livebench`). |

**Entrypoints (`/cmd`):** `proxy` (the server), `bench` (synthetic benchmark),
`livebench` (real-API benchmark).

---

## 3. The canonical data model

Every wire protocol parses into one neutral shape (`internal/provider/types.go`),
so the cache, keying, learning and cost layers are provider-agnostic.

```
CanonicalRequest { Provider, Model, System[], Messages[]Block, Tools[], Params, Tenant, Raw }
CanonicalResponse { Model, Content[]Block, StopReason, Usage, Raw, StreamChunks, StreamMediaType, CreatedUnix }
Block { Kind: text|tool_use|tool_result|reasoning, Text, ToolID, ToolName, Input, Content, IsError }
```

`Tenant` salts every cache key. `Raw` carries the original bytes for byte-perfect
replay. Reasoning blocks are stripped from the **keying** form (Pattern 4) but the
full response is always stored.

---

## 4. The classifier (ordered, first-match)

```mermaid
flowchart TD
  R["CanonicalRequest"] --> Q1{"in-flight?"}
  Q1 -->|yes| C["coalesce (singleflight)"]
  Q1 -->|no| Q2{"tools declared AND<br/>last msg has tool_use/result?"}
  Q2 -->|yes| TOOL["tool lane (exact)"]
  Q2 -->|no| SEM["semantic lane (Tier 3)"]
```

Coalescing is applied in the handler around the upstream fetch (it is not a
stored lane). Each chosen lane is then gated by its **mode** resolved per
`(path, provider, tenant)` from the runtime `cache.Modes` registry:

- **off** — always forward, never serve, never store.
- **shadow** — forward + store + log what the lane *would* have served vs the
  real response (feeds the threshold learner). Never serves.
- **live** — serve hits at/above the (static or learned) threshold.

---

## 5. Keys & the cardinal isolation invariant

> **No cross-tenant cache hit, ever.** Enforced structurally, not by convention.

`keying.RawHash` is the SHA-256 of the **JCS-canonicalized request body only** —
it deliberately omits the tenant and, for URL-path-model providers (Gemini), the
model. So **every exact-keyed structure salts the body hash with the full
isolation tuple**, length-prefixed so no field value can straddle a separator:

| Structure | Key |
|---|---|
| Storage (all lanes) | `{tenant}:{path}:{provider}:{model}:{hash}` (tenant first) |
| Coalescing (`group.Do`) | `keying.ExactKey` = len-prefixed `tenant+provider+model` + `#` + `RawHash` |
| Semantic namespace | `nsKey` = len-prefixed `tenant+provider+model+ToolSetHash` |
| Failure (Pattern 6) | `FailureKey(tenant, provider, model, rawHash)` |
| Circuit breaker | `(tenant, provider)` len-prefixed |

The semantic lane goes further: each namespace has its **own** vector index and
BM25 index, so a lookup cannot even *see* another tenant's, model's, or
tool-set's entries.

---

## 6. Storage tiers

```mermaid
flowchart LR
  subgraph Single["single-binary (default, zero-dep)"]
    direction TB
    A1["L1 ristretto<br/>(cost-bounded LRU)"] --> A2["L2 bbolt<br/>(on-disk, TTL header)"]
  end

  subgraph Dist["distributed (opt-in)"]
    direction TB
    B1["L1 ristretto<br/>(per instance)"] --> B2["L2 Redis<br/>(shared)"]
    B2 <-->|"agentcache.invalidate"| BUS["pub/sub bus"]
    B3["in-proc vector index"] <-->|"agentcache.vec + hydrate"| B2
  end
```

- **Reads** check L1 then L2; **writes** populate both (no read-backfill).
- **Distributed mode** swaps L2 for a shared Redis and adds a `Bus`: deletions
  broadcast on `agentcache.invalidate` so peers evict stale L1; the semantic
  vector index hydrates a namespace on first lookup and applies peers' new
  vectors pushed on `agentcache.vec`. Replication is async + best-effort and
  carries the body TTL, so it never blocks the request path or leaks keys.

---

## 7. Streaming

```mermaid
flowchart LR
  subgraph Miss["stream MISS — capture"]
    U1["upstream SSE"] --> T["io.TeeReader"]
    T -->|every byte| CL1["client (flushed)"]
    T --> DEC["Adapter.DecodeStream → CanonicalResponse"] --> S1["Store"]
  end
  subgraph Hit["stream HIT — replay"]
    LK["Lookup → CanonicalResponse"] --> ENC["Adapter.EncodeStream"] --> CL2["client (synthetic SSE)"]
  end
```

The miss path forwards the real live stream byte-for-byte while accumulating the
canonical form for caching; the hit path replays provider-correct synthetic SSE.
Decode/encode round-trip is proven per provider, so replayed **content** is
byte-equivalent to capture. Gemini's non-SSE (JSON-array) streaming transport is
passed through uncached so a cache hit can never mis-frame it.

---

## 8. Shadow, learning & safety (the FP-rate story)

```mermaid
flowchart LR
  LIVE["live hit"] -->|sample fraction| CMP["compare served vs real upstream"]
  SHADOW["shadow lane"] --> CMP
  CMP --> REC["divergence recorder"]
  REC --> LRN["threshold learner<br/>(lowest cutoff ≥ target match-rate)"]
  REC --> TTL["adaptive TTL<br/>(keep projected FP < budget)"]
  REC --> DRIFT["drift detector"]
  DRIFT -->|match-rate < bar| DEMOTE["auto-demote live → shadow + alert"]
  DEMOTE --> MODES["cache.Modes registry"]
  LRN --> SEM["semantic serve threshold (Pattern 5)"]
```

Every live approximate route keeps a permanent shadow sample. If its measured
match-rate drops below the drift bar, the route auto-demotes itself to `shadow`
through the same `Modes` registry the dashboard writes to — the cache fails
*safe*, toward more forwarding, never toward more false hits.

---

## 9. Auth, tenancy & the control plane

```mermaid
flowchart TB
  REQ["inbound request"] --> A{auth mode}
  A -->|passthrough| P["tenant = hash(client key)<br/>forward client key verbatim"]
  A -->|proxy_keys| K["KeyStore: proxyKey → {tenant, upstreamKey, quota}<br/>substitute real upstream credential"]
  P --> Q["per-tenant quota"]
  K --> Q
  Q --> LANES["cache lanes"]

  DASH["dashboard /_ac (token-gated)"] -->|flip mode live| MODES["cache.Modes"]
  MODES --> LANES
  DASH -->|read| STATS["stats: hit-rate · $/tokens saved · recent"]
```

The dashboard is a **control plane**: it flips per-route modes on the live proxy
(shared registry, no restart) and reports effectiveness. It is token-gated and
fails closed (not mounted when auth is on but no token is configured). A proxy
key is never forwarded upstream — the real provider credential is substituted
into **every** credential slot the client used.

By default that registry is in-process and amnesiac (a drift demotion or
kill-switch is lost on restart and is per-pod in a cluster). With
`control_plane.durable` (M17, off by default) the registry gains a
`cache.ControlPlane` seam: every mutation is persisted to L2 under its own
**per-route versioned key** (`acmode:r:<triple>` / `acmode:d:<path>`, M24) and
replayed at boot via `Hydrate` (overlaying — and winning over — config-live
defaults), and with `storage.redis.distributed` it also broadcasts per-route deltas
on the `agentcache.modes` bus channel, which peers replay locally via `ApplyRemote`
(no echo loop). M24 makes it converge: every `ModeEvent` carries a `(Ver, Origin)`
logical version (a per-route Lamport counter + node-id tiebreak), and both the
in-memory apply and the durable write version-gate — a late older delta is dropped,
and same-route writes converge to the greatest version (atomic on shared Redis via
`store.VersionedKV.SetIfNewer`, else a `cp.mu` read-compare-write). This is strong
eventual consistency (an LWW-register CRDT), not a replicated-log consensus. Each
entry keeps its full `(path, provider, tenant)` triple, so isolation holds across
persistence and propagation. `internal/controlplane` implements it; the cache
package stays backend-free behind the seam.

---

## 10. Observability

- **Prometheus** `/metrics` (private registry): `cache_requests_total{path,provider,decision}`,
  `cache_hit_ratio`, `fp_rate`, `tokens_saved_total`, `usd_saved_total`,
  `proxy_latency_seconds`, `upstream_errors_total`, `shadow_divergence_total`.
- **slog** JSON to stderr.
- **`X-AgentCache`** response header on every reply: `hit` | `miss` | `passthrough`.
- **Dashboard** JSON API for hit-rate / `$`-saved / recent activity per route.

---

## 11. Benchmarking (`/bench`, `/cmd/bench`, `/cmd/livebench`)

Two harnesses prove the claim "40–70% token reduction with a bounded FP rate":

```mermaid
flowchart LR
  subgraph Synthetic["cmd/bench — network-free, exact FP"]
    W["workload generator<br/>(tool-exact · paraphrase · mixed · confusable)"] --> P1["real proxy"]
    P1 --> FU["fake upstream = FP ground truth<br/>(body→intent→answer)"]
    FU --> R1["report: hit-rate · token reduction · FP · p50/p99 · threshold sweep"]
  end
  subgraph Live["cmd/livebench — real APIs"]
    W2["repeat/paraphrase prompts"] --> P2["real proxy"]
    P2 --> UP["Anthropic · Gemini · OpenCode<br/>(keys from ~/.anvil/.env, never logged)"]
    P2 --> J["LLM judge (Claude)<br/>→ FP on sampled hits"]
    UP --> R2["report: real hit-rate · token reduction · latency · $ · judged FP"]
  end
```

- **Synthetic** (`cmd/bench`): deterministic from a seed; the fake upstream maps
  `body → intent → answer`, so a hit serving a different intent's answer is a
  *provable* false positive — FP is measured exactly, no LLM needed. Also drives
  the coalescing demo and a threshold sweep (the FP/hit-rate dial).
- **Live** (`cmd/livebench`): the same proxy against real Anthropic, Gemini, and
  OpenCode (an OpenAI-compatible gateway) endpoints; false positives are judged by
  an LLM (Claude) over a sample of paraphrase hits. Sample runs: `bench/REPORT.md`
  (synthetic), `bench/LIVE_REPORT.md` (live).

> The live harness is also how the **`Accept-Encoding` transfer-encoding rule**
> was found: a body-transforming proxy must strip `Accept-Encoding` upstream, or
> the transport returns a gzip body it won't auto-decompress and every response
> degrades to an uncached passthrough (see CODE_FLOW.md §1f).

---

## 12. Dependencies

`go-chi/chi/v5` · `dgraph-io/ristretto/v2` · `go.etcd.io/bbolt` ·
`redis/go-redis/v9` (distributed) · `prometheus/client_golang` · `golang.org/x/sync` ·
`gopkg.in/yaml.v3` · std `log/slog`, `embed`. Tests: `alicebob/miniredis/v2`.
The default build is a single dependency-light static binary; Redis is opt-in,
and the benchmarks add no production dependencies.
