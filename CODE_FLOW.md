# AgentCache — Code Flow

How a request actually moves through the code, with `file:function` references.
Read alongside [ARCHITECTURE.md](./ARCHITECTURE.md) (the diagrams) and the source.

---

## 0. Boot & wiring — `cmd/proxy/main.go`

`main()` is the composition root; it builds every component and wires them:

1. `config.Load(path)` → `Config` (defaults from `config.Default()`).
2. `obs.NewLogger()` (slog JSON) + `obs.NewMetrics()` (private Prometheus registry).
3. **Storage**: `store.NewRistretto` (L1). Then either
   `store.NewTiered(l1, store.OpenBbolt(...))` (default) **or**, when
   `storage.redis.distributed`, `store.NewDistributed(l1, store.NewRedis(addr), store.NewRedisBus(...))`
   and `dist.Listen(ctx)` to consume cross-instance invalidations.
4. **Lanes**: `semantic.NewHybrid(...)` (or `.New`) + `tool.New(kv, ttl)` →
   `paths map[cache.Name]cache.Path`.
5. **Mode registry**: `cache.NewModes(defaults)` — the live source of truth for
   what serves. `classifier.New(modesReg)`.
6. **Providers**: `provider.NewRegistry()` + register the 4 adapters.
7. **Shadow**: `shadow.NewEngine(cfg, modesReg, metrics, log)`; if
   `tool_selection.threshold == "learned"`, `semanticPath.SetThresholdFunc(eng.ThresholdForReq)`.
8. **Distributed vectors** (if Redis): `store.NewRedisVectorReplicator(...)`,
   `semanticPath.SetDistributor(repl)`, `repl.Listen(ctx, sp.Inject)`.
9. `h := proxy.New(reg, cls, paths, group, metrics, log, eng)`.
10. `h.SetAuth(...)` if `auth.mode == proxy_keys`; `h.EnableFailureCache(...)` if
    Pattern 6 on; `h.SetObservers(stats, costEngine)` always (M10).
11. chi router: `/healthz`, `/metrics`, `h.Mount(r)` (provider routes), and the
    dashboard mounted at `cfg.Dashboard.Path` (StripPrefix + bare-base redirect),
    fail-closed when auth is on with no token.
12. `http.ListenAndServe`.

`h.Mount(r)` (`internal/proxy/handler.go`) registers each adapter's `Routes()`
(`POST /v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1beta/models/*`)
to `h.handle(adapter)`.

---

## 1. Non-stream request — `internal/proxy/handler.go: handle()`

The returned `http.HandlerFunc` runs this sequence:

### 1a. Ingest & authenticate
- `io.ReadAll(r.Body)` → `ur := snapshotReq(r, body)` — an immutable snapshot
  (method, path, query, **cloned** headers, body) so an async shadow fetch can
  replay the request after the handler returns.
- `id, aerr := h.auth.Authenticate(r)` (`auth.PassthroughAuth` or
  `auth.ProxyKeyAuth`). On error → 401 (`ErrNoCredentials`/`ErrUnknownKey`) or 502
  (key-store backend error). `tenant := id.Tenant`.
- **Quota**: `h.quota.Allow(tenant, id.QuotaPerMin)` → 429 if exceeded (charged on
  *every* request, before any upstream work).
- **Credential rewrite arm**: if `id.UpstreamKey != "" && != clientCred`, set
  `ur.upstreamKey` (proxy-keys mode) so `buildUpstream` substitutes the real key.

### 1b. Parse → canonical
- `req, err := ad.ParseRequest(body)`. On parse failure → `forwardAndCopy` (pure
  passthrough, no cache) and return.
- `req.Tenant = tenant`; `if m := ad.ModelFromPath(r.URL.Path); m != "" { req.Model = m }`
  (Gemini puts the model in the URL).

### 1c. Classify
- `dec := h.cls.Classify(req)` (`classifier.go`): `hasTools(req) && recentToolUse(req)`
  → `PathTool`, else `PathSemantic`. `dec.Mode` is resolved live from
  `modesReg.Mode(path, provider, tenant)`. `p := h.paths[dec.Path]`.
  - Note: the `paths` map holds only `PathTool` and `PathSemantic` — those are the
    two classify-and-serve lanes. `PathPrefix` is an **assist** lane (M16): it never
    serves from cache, so `Classify` never returns it; its mode is read separately
    via `h.cls.PathMode(PathPrefix, req)` (§1d′).

### 1d. Streaming branch
- `isStream, isSSE := ad.(provider.StreamPath).StreamKind(path, rawQuery)` (Gemini
  only; others rely on `req.Params.Stream`).
- `req.Params.Stream || isSSE` → `h.handleStream(...)` (§2) and return.
- `isStream && !isSSE` (Gemini JSON-array stream) → `forwardAndCopy` passthrough.

### 1d′. Prefix assist (M16, non-stream only)
- Runs only when `h.prefix != nil` and `h.cls.PathMode(PathPrefix, req) != off`.
- `boundary, stable := h.prefix.Observe(tenant, prefixAPIKey(clientCred), req.Raw)`
  meters a stable common byte-prefix per (tenant, caller). `prefixAPIKey` is a
  `sha256(cred)[:16]` fingerprint — the raw credential is never stored.
- On `stable && boundary > 0`: increment `PrefixConfirmed{provider}`. If the route
  is **live**, `injected := ad.InjectPrefixCache(req, boundary)`; if it changed the
  bytes, set `ur.body = injected` and increment `PrefixInjected{provider}`.
- **Invariants:** injection rewrites only `ur.body` (the upstream payload); the cache
  key (`RawHash`/`ExactKey`, §1f) is derived from `req`, so two requests differing
  only by an injected breakpoint still share a key and coalesce. A live **hit** (§1e)
  short-circuits before any upstream call, so injection only ever reduces cost on a
  miss — never changes which response is served. Real for Anthropic (`cache_control`);
  OpenAI/Gemini adapters return `req.Raw` unchanged (their prefix caching is automatic).

### 1e. Live hit
- `if p != nil && dec.Mode == cache.ModeLive`:
  - `resp, hit, _ := p.Lookup(ctx, req)`.
  - Serve `resp.Raw` verbatim if present, else `ad.EncodeResponse(resp)`. Set
    `X-AgentCache: hit`.
  - `h.observe(...,"hit")` + `h.account(tenant, path, prov, "hit", resp)` (cost +
    dashboard).
  - **Drift sample**: if `isScored(p)` and `h.shadow.ShouldSampleLive()`, spawn
    `go h.driftSample(...)` — an async upstream re-fetch fed to
    `shadow.ObserveLiveSample`. Exact lanes are never sampled (correct by
    construction).

### 1f. Miss → coalesced upstream fetch
- `hash, _ := keying.RawHash(req)` (body-only id / failure-key component).
- `coalKey, _ := keying.ExactKey(req)` (isolation-salted coalescing key).
- `failKey := shadow.FailureKey(tenant, prov, req.Model, hash)`;
  `breakerKey := breakerKeyFor(tenant, prov)`.
- **Pattern 6 (if enabled), in this order:**
  1. `h.failure.Get(failKey)` hit → replay cached error, `X-AgentCache: passthrough`,
     `decision=failure_cache`, return. (Checked **before** the breaker so a
     half-open probe is never consumed by a cached error.)
  2. `!h.breaker.Allow(breakerKey)` → 503 `circuit_open`, return.
- `resp, _, derr := h.group.Do(coalKey, func() { ... })` (`coalesce.Group`,
  `golang.org/x/sync/singleflight`). **All accounting is inside the closure** so it
  runs once per real upstream call:
  - `fresp, ferr := h.fetch(ctx, ad, ur)` → `doUpstream` → `buildUpstream`
    (clones headers minus hop-by-hop; **drops `Accept-Encoding`** so the transport
    negotiates gzip itself and transparently decompresses — forwarding the client's
    `Accept-Encoding` makes the upstream return a gzip body the transport won't
    decode, so the adapter parses gzip bytes, fails, and every response degrades to
    an uncached passthrough; `auth.InjectCredential` rewrites the credential
    slot(s) when `ur.upstreamKey` set) → `client.Do` → on 2xx, `ad.ParseResponse` +
    stamp `Raw`/`CreatedUnix`; non-2xx/unparseable → `*rawPassthrough` error.
  - On retryable failure → `failure.Put` + `breakerFailure`; non-retryable →
    `breakerSuccess`; success → `breakerSuccess`.
- Caller side only *writes* the result (no double accounting). Transport error
  with Pattern 6 on → synthetic 502; otherwise → 502.

### 1g. Shadow + store + respond
- **Shadow mode**: if `dec.Mode == ModeShadow` and `p` is `cache.Scored`,
  `cand, sim, had, _ := sc.LookupScored(ctx, req)` → `h.shadow.RecordDivergence(...)`
  (compares what the lane *would* serve vs the real `resp`).
- **Store**: on any non-`off` lane, `p.Store(ctx, req, resp)` (shadow stores too,
  to build its corpus; serving stays gated to live).
- Write `resp.Raw`, `X-AgentCache: miss`, `h.observe(...,"miss")`,
  `h.account(...,"miss",nil)`.

---

## 2. Streaming — `internal/proxy/stream.go: handleStream()`

Same lane decision as §1c; SSE I/O isolated here.

- **Hit**: `p.Lookup` → `replayStream(w, ad, resp, "hit")` → sets
  `Content-Type` from `resp.StreamMediaType` (fallback `text/event-stream`) and
  `ad.EncodeStream(resp, w, PacePolicy{Instant:true})`. Account hit.
- **Miss**: Pattern 6 pre-checks (same order as §1f), then `openUpstream`:
  - non-2xx → drain + `writeRaw` passthrough + breaker/negative-cache accounting.
  - 2xx → write headers (preserve upstream `Content-Type`), then
    `tee := io.TeeReader(up.Body, flushWriter{w})` and
    `cr, derr := ad.DecodeStream(tee, noop)`. **Always** `io.Copy(fw, up.Body)`
    afterward to forward any bytes the decoder left unread (e.g. openai-chat stops
    at `[DONE]`). On clean decode: stamp `CreatedUnix`, set
    `cr.StreamMediaType`, and `p.Store` on a non-`off` lane. Account miss.

Streams are **not** coalesced (one upstream stream can't fan to N clients without
buffering, which defeats streaming).

---

## 3. Tool lane (exact) — `internal/cache/tool/tool.go`

- Key: `{tenant}:tool:{provider}:{model}:{RawHash}` (`Path.key`).
- `keying.RawHash` (`cache/keying`) = SHA-256 of `jcs.Canonicalize(req.Raw)` (RFC
  8785: recursive key sort, number/string normalization), so requests differing
  only by JSON key order/whitespace collapse to one key.
- `Lookup`/`Store` round-trip the `CanonicalResponse` as JSON through the `KV`.
- Per-tool helpers: `ToolVersion(schema)` = SHA-256(schema) (auto-invalidates on
  schema change); `ToolCallKey(name, args, version)` = SHA-256 over JCS args.

---

## 4. Semantic lane (Tier 3) — `internal/cache/semantic/semantic.go`

`Lookup` delegates to `LookupScored` then gates on `serveThreshold(req)`:

1. `ns := nsKey(req)` (tenant+provider+model+`ToolSetHash`, length-prefixed).
2. **Distributed hydrate-on-miss**: if no local corpus and `p.dist != nil`,
   `ensureHydrated(ctx, ns)` — a `singleflight`-coalesced, success-flagged load
   from the shared store (so concurrent first-touches don't herd and a transient
   error retries later).
3. `vec := emb.Embed(queryText(req))` → `corpus.vec.Search(vec, topK)` (cosine).
4. `selectBest`: cosine-only mode returns the top hit; **hybrid (M5)** also runs
   `bm25.Search`, fuses the two rank lists with `RRF`, and reranks the fused
   candidates with a feature model (`{cosine, bm25, lenRatio, prefixOverlap,
   toolSetMatch, sameModel}`) — hybrid changes *which* candidate is chosen, never
   the safety floor.
5. `kv.Get(valueKey(id))` for the response body. On a stale-id miss,
   `evict(c, id)` self-heals the dead vector out of the index.
6. **Gate**: serve only if `cosine > 0 && cosine ≥ serveThreshold(req)`. The
   threshold is the **learned** one (Pattern 5, via `SetThresholdFunc`) when
   available, else the static route threshold.

`Store` embeds the query, persists the response under `sem:{ns}#{hash}`, adds the
vector (+ BM25 doc) to the namespace corpus, and `dist.Replicate(...)` in
distributed mode. `Inject` applies a peer's pushed vector to an existing corpus.

---

## 5. Shadow / learning — `internal/shadow/`

- `Engine.RecordDivergence` / `ObserveLiveSample` → `Recorder` (bounded per-route
  rolling window, `compare.CanonicalComparator` decides match/divergence, drops
  reasoning, JCS-normalizes tool inputs).
- `LearnThreshold(samples, target, minSupport)` (`threshold.go`) finds the lowest
  similarity cutoff whose match-rate clears the target (fail-safe `1.0/false`).
- `TTLController.ProjectTTL` (`adaptive_ttl.go`) scales TTL inversely with the
  FP budget.
- `Detector` (`drift.go`) demotes a live route to `shadow` through `modesReg.Set`
  exactly once when its match-rate falls below the bar (never auto-promotes).
- Patterns: `StripReasoning` (P4), `IsToolSelection` (P5), and P6
  (`IsRetryable`, `CircuitBreaker`, `FailureCache`, `FailureKey`).

---

## 6. Distributed read/write — `internal/store/distributed.go`

- `Distributed.Get/Set` delegate to an internal `Tiered(localL1, sharedRedis)`.
  `Del` deletes both tiers + `bus.Publish(invalidateChannel, key)`. `Listen`
  subscribes and drops invalidated keys from the local L1.
- `RedisVectorReplicator.Replicate` (async, body-TTL'd) `SET vec:{id}` +
  `SADD vecns:{ns}` + `PUBLISH vec`. `Hydrate(ctx, ns, add)` (ctx-bounded)
  `SMEMBERS` + `GET` each (pruning expired members), feeding the semantic lane.
  `Listen` applies pushed ids via the lane's `Inject`.

---

## 7. Cost & dashboard accounting — `account()` + `internal/{cost,dashboard}`

- `handler.account(tenant, path, prov, decision, resp)` (called at every
  hit/miss/passthrough/failure/circuit/error site): on `hit`,
  `cost.SavedTokens(resp.Usage)` + `cost.Engine.SavedUSD(resp.Model, resp.Usage)`
  increment `metrics.TokensSaved`/`USDSaved` and feed `dashboard.Stats.Record`.
  `cost.Engine.Price` normalizes versioned model ids (strips `-YYYY-MM-DD` etc.).
- Prices reload on `cfg.Cost.Refresh` via `cost.Engine.RefreshLoop` (M13), started
  from the process-lifetime context and **fail-safe** — a tick that cannot parse
  the file keeps the prior prices and bumps `price_reloads_total{result="error"}`.
- `dashboard.Server` serves the embedded SPA + `GET /api/stats`
  (`Stats.Snapshot`) + `GET/POST /api/modes` (reads/writes the **shared**
  `cache.Modes` — flips a route mode on the live proxy, no restart) + `POST/DELETE
  /api/keys` (M13 runtime proxy-key mint/revoke, wired only in `proxy_keys` mode;
  404 otherwise). All token-gated via `TokenAuthorizer` (constant-time, empty-token
  = reject all).

---

## 8. Benchmarking — `internal/bench/`, `cmd/bench`, `cmd/livebench`

Both harnesses build the **real** `proxy.Handler` in-process and replay a workload
through it; they differ only in the upstream and how false positives are scored.

**Synthetic** (`cmd/bench` → `bench.RunWorkload`):
- `workload.go` generates deterministic samples (`GenToolExact`, `GenSemantic`,
  `GenMixed`, `GenConfusable`) — each `Sample{Body, Intent}`.
- `upstream.go` is the FP ground truth: a fake server mapping `sha256(body) →
  intent → answer`, counting real calls/tokens and injecting a latency.
- `runner.go`: `NoCacheRunner` (POSTs straight to the fake upstream) and
  `AgentCacheRunner` (the proxy with tool+semantic lanes live).
- `run.go` scores: a hit whose served answer ≠ the sample's intent answer is a
  *provable* false positive (no LLM). Computes hit-rate, token reduction (vs the
  no-cache run), FP-rate, p50/p99, `$` saved (via the cost engine through the
  handler's `dashboard.Stats`), plus `RunCoalesce` (N concurrent identical → 1
  upstream call) and `RunSweep` (FP/hit-rate vs threshold).

**Live** (`cmd/livebench` → `bench.RunLive`, `live.go`):
- `LoadEnv` reads provider keys from `~/.anvil/.env` (values never logged).
- `LiveTarget` shapes a request per provider — `AnthropicTarget` (`/v1/messages`,
  `x-api-key`), `GeminiTarget` (`/v1beta/...:generateContent`, `x-goog-api-key`),
  `OpenCodeTarget` (OpenAI-compatible `/v1/chat/completions`, `Bearer`).
- Each sample goes through the proxy to the real endpoint; hit/miss from
  `X-AgentCache`, real usage from `ad.ParseResponse`. Token reduction = saved /
  (saved + spent).
- FP is **LLM-judged**: `NewAnthropicJudge` asks Claude whether a cached answer is
  acceptable for the (surface-variant) query it was served for, over a bounded
  sample of non-exact hits (exact repeats are correct by construction).

## Decision labels (the `X-AgentCache` header & metrics `decision`)

`hit` · `miss` · `passthrough` (forwarded, uncached) · `failure_cache` (Pattern 6
replay) · `circuit_open` (503) · `unauthorized` (401) · `quota_exceeded` (429) ·
`error` (502).
