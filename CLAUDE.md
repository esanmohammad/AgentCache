# CLAUDE.md

Guidance for working in the AgentCache repository. Read this before making changes.

AgentCache is a single static Go binary that caches LLM **agent workloads** by
proxying provider **wire protocols** (not frameworks). See
[ARCHITECTURE.md](./ARCHITECTURE.md) for the map, [CODE_FLOW.md](./CODE_FLOW.md)
for the request walk-through, and [PLAN.md](./PLAN.md) for the full design + the
M0–M10 milestone record.

---

## Commands

```bash
go build ./...                  # build everything
go test ./...                   # run all tests
go test -race -count=1 ./...    # the gate: must be green before every commit
go vet ./...                    # must be clean
gofmt -l internal/ cmd/         # must print nothing (run `gofmt -w` to fix)

go run ./cmd/proxy -config configs/agentcache.yaml   # run locally (:8080)
go test ./internal/proxy/ -run TestEndToEnd -v       # focused package test

go run ./cmd/bench -out bench/REPORT.md              # synthetic benchmark (no network)
go run ./cmd/livebench -provider anthropic,gemini,opencode  # real-API benchmark (billable; keys from ~/.anvil/.env)
```

Definition of done for any change: `go build`, `go vet`, `gofmt -l`, and
`go test -race ./...` all clean. There is no separate lint step beyond `vet` +
`gofmt`.

---

## The one rule that overrides everything: tenant isolation

**No request may ever be served another tenant's cached response.** This is
enforced *structurally*, and any new cache/dedup/negative-cache/index you add
must preserve it:

- `keying.RawHash` hashes the **request body only** — it omits the tenant and, for
  Gemini, the URL-path model. So **never key an exact structure on `RawHash`
  alone.** Salt it with the full isolation tuple, length-prefixed:
  - coalescing → `keying.ExactKey(req)`
  - storage → `{tenant}:{path}:{provider}:{model}:{hash}` (tenant first)
  - semantic → `nsKey` (tenant+provider+model+tool-set, each length-prefixed)
  - failure cache → `shadow.FailureKey(tenant, provider, model, rawHash)`
- The semantic lane gives each namespace its own vector + BM25 index, so a lookup
  cannot see another tenant's entries. Keep it that way.
- Proxy keys must never reach upstream: `auth.InjectCredential` rewrites **every**
  credential slot the client used, and `ProxyKeyAuth` fails closed on an empty
  upstream key.

When in doubt, add an isolation test (see `internal/proxy/distributed_e2e_test.go`
`TestDistributedTenantIsolation`).

---

## Layout & where things live

```
cmd/proxy/main.go            composition root — wiring lives here, not logic
internal/provider/           Adapter seam + 4 wire adapters + canonical types.go
internal/classifier/         ordered first-match lane selection
internal/cache/              Path/Mode contracts + Modes registry
  cache/{coalesce,tool,prefix,semantic}/   the lanes
  cache/{jcs,keying}/        canonicalization + hashing
internal/store/              KV (ristretto/bbolt/redis) + VectorIndex (Brute exact /
                             NSW ANN, opt-in) + distributed
internal/embed/              Embedder: bag baseline + onnx + remote HTTP backends
internal/verify/             second-stage LLM-judge serve verifier (Tier-0 #1)
internal/shadow/             learning/safety: logger, threshold, adaptive_ttl,
                             drift (demote + auto-promote), compare, pattern4/5/6, engine
internal/auth/               passthrough + proxy-key auth, KeyStore, quota
internal/cost/               LiteLLM price engine, $-saved
internal/dashboard/          embedded SPA (index.html) + JSON API + live controls
internal/obs/                slog + prometheus
internal/config/             YAML loader + defaults
internal/proxy/              handler.go (non-stream) + stream.go (SSE)
internal/bench/              benchmark harness (workload/upstream/runner/run/report + live.go)
cmd/{proxy,bench,livebench}/ server, synthetic bench, real-API bench entrypoints
configs/agentcache.yaml      documented example config
bench/{REPORT,LIVE_REPORT}.md  checked-in sample benchmark runs
```

---

## Key contracts (don't break these signatures lightly)

- `provider.Adapter` — `Name, Routes, Upstream, ModelFromPath, ParseRequest,
  ParseResponse, EncodeResponse, DecodeStream, EncodeStream, InjectPrefixCache,
  Pricing`. Optional `provider.StreamPath` (`StreamKind`) for URL-signalled
  streaming (Gemini only).
- `cache.Path` — `Name, Lookup, Store`. Optional `cache.Scored` (`LookupScored`)
  exposes a retrieval score without applying the serve threshold (shadow uses it).
- `cache.Modes` — runtime mode registry; `Mode/Set/SetDefault/Default/Unset/
  Snapshot`. **The single source of truth for what serves.** The classifier reads
  it per request; drift auto-demote and the dashboard write to it.
- `store.KV` — `Get/Set/Del`. `store.VectorIndex` — `Add/Search/Remove`; two impls:
  `Brute` (exact O(n) cosine, default) and `NSW` (single-layer Navigable Small World
  ANN, opt-in via `routes.semantic.index: hnsw`). Both built **per-namespace** by the
  `newIndex` factory, so the choice never touches isolation; NSW is approximate (a
  recall miss is a cache miss, never a wrong serve) and not order-independent.
- `auth.Authenticator` — `Authenticate(*http.Request) (Identity, error)`.
- The handler is extended via setters, not by widening `proxy.New(...)`:
  `SetAuth`, `SetObservers`, `EnableFailureCache`. Keep that pattern so existing
  test call sites stay valid.

---

## Conventions

- Match the surrounding code: heavy doc comments that explain **why** (especially
  for invariants and non-obvious ordering), small focused files, table-driven
  tests, `httptest` fake upstreams for proxy tests.
- Keying must be deterministic and injective — use `jcs.Canonicalize` (RFC 8785)
  for any JSON that participates in a key, and length-prefix every multi-field
  string key.
- `math/rand/v2` for jitter. `log/slog` for logs. Never `time.Now()` inside a
  workflow-style pure function — stamp at the boundary.
- New features default **off / safe**: shadow before live, Pattern 6 off,
  distributed off, dashboard fails closed.
- After a milestone: `go test -race`, adversarial self-review, commit, then record
  any non-obvious seam in the persistent memory index.

---

## Gotchas discovered the hard way

- **Strip `Accept-Encoding` upstream.** A body-transforming proxy must not forward
  the client's `Accept-Encoding`: Go's transport adds `gzip` itself and only
  auto-decompresses the gzip it requested, so forwarding it makes the upstream
  return a gzip body the adapter then fails to parse → every response degrades to
  an uncached passthrough. `buildUpstream` drops it; regression in
  `internal/proxy/gzip_e2e_test.go`. (Found by the live bench.)
- **`chi.Mount(base, h)` does NOT strip the prefix** for a plain `http.Handler`.
  Wrap in `http.StripPrefix(base, h)` and add a bare-base → `base+"/"` redirect
  (see `cmd/proxy/main.go` dashboard mount).
- **Streaming truncation:** some decoders stop reading at a terminator
  (openai-chat breaks at `data: [DONE]`). Always `io.Copy` the remainder to the
  client after `DecodeStream` so the stream isn't truncated.
- **Gemini streaming is URL-signalled** (`:streamGenerateContent`), not a body
  flag, and is SSE only with `?alt=sse`. Route via `StreamKind`; pass non-SSE
  array streams through uncached.
- **Coalescing accounting:** under `singleflight`, do all side-effect accounting
  (breaker, negative cache, error metric) *inside* the `group.Do` closure so it
  runs once per real upstream call, not once per coalesced caller.
- **Redis offline:** `go-redis/v9` and `miniredis/v2` are in the local module
  cache; the default build needs neither. `go mod tidy` needs network once for a
  go-redis test-transitive dep.
- **bbolt has no native TTL** — values carry an 8-byte big-endian expiry header
  checked on read.
- **Never `json.Marshal` bytes that participate in a key.** `encoding/json` lossily
  replaces invalid UTF-8 with U+FFFD, so two distinct byte strings can marshal
  identically — a keying non-injectivity. `keying.ToolSetHash` hit this (two distinct
  invalid-UTF-8 tool names collided onto one tool-set fingerprint / semantic
  namespace; found by `FuzzNsKeyIsolation`). The fix is the standing rule: hash a
  **length-prefixed raw-byte** encoding (`fmt %s` writes bytes verbatim), never a
  json-marshaled one. (Not a tenant breach — the tenant axis is length-prefixed and
  injective for all bytes, and JSON parsing normalizes invalid UTF-8 before keying —
  but it violated the injectivity invariant.) Isolation key surfaces have fuzz
  coverage: `FuzzExactKeyIsolation`, `FuzzFailureKeyIsolation`, `FuzzNsKeyIsolation`,
  `FuzzTenantOfKeyIsolation`, + the end-to-end `TestTenantIsolationProperty_*`.

---

## Status

Milestones M0–M10 **plus M1** are complete and committed on `m0-baseline`
(spine, zero-risk lanes, adapters, semantic, hybrid, shadow/learning, risky
patterns, streaming, distributed + auth, cost + dashboard, and the benchmark
harness). Two bench entrypoints: `cmd/bench` (synthetic, network-free, exact FP)
and `cmd/livebench` (real Anthropic/Gemini/OpenCode APIs, LLM-judged FP — keys
from `~/.anvil/.env`, never logged). Sample reports in `bench/REPORT.md` and
`bench/LIVE_REPORT.md`.

**The four prior roadmap gaps are now closed (M23 + M24 + the tagged-backend
hardening):** M23 (Gemini EXPLICIT `cachedContent` lane — `internal/gemcache`
async off-hot-path manager + adapter `BuildCachedContent`/`InjectCachedContent`,
default-off/on-when-configured via `routes.prefix.gemini_explicit_cache`,
tenant-isolated, fail-open on BOTH create and reference sides, credential never
logged), M24 (control-plane versioned convergence — a per-route Lamport version +
node-id tiebreak makes `cache.Modes` an LWW-register CRDT; `ApplyRemote`/`Hydrate`
version-gate so a late older delta is dropped; persistence is per-route versioned
keys with an atomic Redis `SetIfNewer` CAS / `cp.mu` RCW fallback — strong eventual
consistency, not full Raft), the ONNX backend gated as a real `-tags onnx`
build+unit-test in CI (it compiles with no native lib; only model inference needs
the lib+model at runtime), and OTel confirmed building+testing under `-tags otel`.

**Production-hardening ([PLAN_V2.md](./PLAN_V2.md)) is COMPLETE — M11–M22 all done
(Phase 0 + 1 + 1b + 2 + the M22 backstops):**
M19 (observability, all default-off: request correlation — chi `RequestID` →
`obs.RequestLogger` sets `X-AgentCache-Request-Id` + a request-scoped slog logger,
optional upstream forward carrying neither tenant nor credential; OpenTelemetry
spans behind `//go:build otel` via an in-file slog `SpanExporter`, default build
stays otel-free; structured audit log `obs.AuditLog` for mode changes / key
mint+revoke / auth-denied (key fingerprint only) / purge; `cache.Modes.SetAuditHook`
fires once-per-committed-mutation outside the lock), M20 (quota + backpressure +
sampling cost ceiling, default-off/unlimited: token-bucket `QuotaLimiter` with a
reaped tenant map + `Close`; `auth.Limiter` seam (R8-widened `SetAuth`);
`RedisLimiter` cluster-global counter via an atomic self-healing Lua INCR+PEXPIRE,
fail-open; `PassthroughAuthWithQuota`; `shadow.samplingGovernor` per-route + global
USD/min ceiling on the billable live sampling), M21 (benchmark credibility: a
disjoint-vocab `reworded` gold workload that the bag baseline MUST miss
(DIAGNOSTIC, recall<10%) and a real embedder MEASURES under `-tags onnx`; external
baseline behind the Runner seam; Wilson 95% CI on live FP; cross-family + gold
judges; every report appends "What this benchmark does NOT prove"), and the M22
backstops (CI matrix + deps-purity job; 1-byte cache-format version prefix on the
bbolt header — foreign format = clean miss + self-heal; soak tests for in-flight
shed + SSE drain-on-shutdown + reaper-no-leak; `pattern5_test.go`; per-namespace
`Brute` vector cap + LRU; distributed hydration refuses mismatched embedder
identity/dim on BOTH hydrate and broadcast paths). Earlier phases:**
M11 (graceful shutdown, server timeouts, `/readyz`, body cap, in-flight + upstream
limits — all default-off), M12 (adaptive TTL wired into the tool & semantic store
path, `learning.adaptive_ttl`, default off), M13 (cost-price refresh ticker,
runtime proxy-key mint/revoke at `/api/keys` in proxy_keys mode, strict-unknown-key
config validation, boot self-check + a docs honesty pass), M14 (embedder factory
+ ONNX MiniLM backend behind `//go:build onnx` + bag-live refusal guard + optional
negation/antonym serve veto — default build stays pure-Go), M15 (cacheability gate:
forward-but-don't-cache truncated/refused/empty/soft-error-200 responses, default
on; opt-in distributed same-key overwrite invalidation), M16 (prefix assist lane
wired into the non-stream path: real Anthropic `cache_control` injection on the
outbound body only — key/isolation unchanged; OpenAI/Gemini honest no-ops;
`prefix_confirmed`/`prefix_injected` metrics; explicit Gemini `cachedContent`
deferred), M17 (durable + cluster-global control plane, default off: `cache.Modes`
mutators persist+broadcast via the `cache.ControlPlane` seam; `internal/controlplane`
persists the whole registry snapshot under `acmode:state` and replays peers' deltas
via `ApplyRemote` (local-only, no echo); `Hydrate` overlays persisted state on the
config-seeded defaults so a drift demotion / kill-switch survives restart and, with
`storage.redis.distributed`, propagates cluster-wide; `control_plane.durable`), M18
(security & compliance, all default-off: AES-256-GCM encryption-at-rest as a
transparent KV wrapper over the durable tier — `store.Encrypted`, undecryptable =
clean miss; deterministic PII redaction at the Store boundary — `redact`, scrub
before keying + store-only copy so the client still gets true bytes, consistent on
both sides of the drift compare (M22.10); token-gated `/admin` purge + key API —
`store.KVPurger` + `store.Scanner`, tenant-first prefixes verified by `tenantOfKey`,
NEVER crosses tenants; in-binary TLS/mTLS + Redis password/TLS/DB; serve-side
bag-live veto closes M22.6). See [OPERATIONS.md](./OPERATIONS.md).

**Known roadmap gaps (what the docs must NOT overstate):**
- **Tier-2 ANN vector index SHIPPED (2026-06-02, default-off):** `store.NSW`
  (`internal/store/nsw.go`) is an in-process **single-layer Navigable Small World** ANN
  index behind the existing `store.VectorIndex` interface, opt-in via
  `routes.semantic.index: hnsw` (alias `nsw`; default `brute` = the exact O(n) scan).
  Pure-Go, **`go.mod` unchanged**. It was DESIGNED by a judge-panel workflow (3 proposals
  → adversarial critique → synthesis: single-layer over multi-layer HNSW for obvious
  correctness) and REVIEWED by an adversarial find→verify workflow that confirmed 0
  defects. The hard-won correctness points: the beam search TRAVERSES tombstoned nodes as
  routing waypoints but only ADMITS live nodes to results (canonical hnswlib formulation —
  skipping dead edges would collapse recall as tombstones accumulate to the 30% rebuild
  threshold); neighbour selection uses the connectivity-preserving HEURISTIC (+ backfill),
  not naive top-M, so pruning can't orphan bridge edges; replace = tombstone-old +
  fresh-insert (no self-loop); deletion is tombstone + copy-out rebuild (no slot reuse, no
  reverse-adjacency hunt); rebuild runs only on the write path (after a slow upstream
  miss), never on the concurrent Search path. Search is **read-locked (RWMutex)** so
  searches run concurrently — no RNG, no shared mutable search state — and is fully
  deterministic given insert order. MEASURED: recall@1≈0.97 random / ≈1.0 clustered vs
  Brute ground truth; search ~36× faster than Brute at 100k vectors and near-constant as
  the corpus grows (`internal/store` `BenchmarkVectorSearch`, `bench/README.md` §Tier-2).
  ISOLATION is structural and UNCHANGED: the `newIndex` factory builds one index PER
  namespace, so an instance can never hold two tenants' vectors regardless of graph
  internals; and because NSW is approximate, a recall miss is only ever a **cache miss**,
  never a wrong/cross-tenant serve (the cosine threshold + serve verifier still gate
  correctness). HONEST RESIDUALS (NOT bugs): recall on the project's REAL embeddings
  (bag/MiniLM) at the 0.95 serve threshold is not yet measured end-to-end (synthetic
  vectors only); NSW is **not order-independent**, so distributed instances that hydrate
  vectors in different orders can have slightly different hit-rates (recall-only, never a
  correctness/isolation issue); the single RWMutex serializes a rebuild against that
  namespace's searches (write-path stall, documented; RWMutex already gives concurrent
  reads otherwise).
- The DEFAULT build's semantic embedder is still the **lexical bag-of-words
  baseline** (`embed.NewBag`) — paraphrase matching is limited and semantic ships
  in `shadow`. Two real-embedder options exist behind the same `embed.Embedder`
  seam: **`embedder.provider: remote`** (`internal/embed/remote.go`, M14) — a
  **pure-Go** client for any OpenAI-compatible `/v1/embeddings` endpoint (OpenAI,
  or a local Ollama/vLLM/TEI server), so the DEFAULT build can run a real embedder
  with config alone (on-when-configured: billable + network; key from `api_key_env`,
  never logged; always L2-normalizes; `dim` must match the model; fail-open at the
  handler) — and `embedder.provider: onnx`. The tagged backend (`internal/embed/onnx*.go`) **compiles** with no native
  lib (`onnxruntime_go` dlopen-loads at runtime), so `go build -tags onnx ./...` is
  a BLOCKING CI gate and the pure-Go core (WordPiece tokenizer + masked-mean-pool)
  is unit-tested under the tag. Only actual model INFERENCE needs cgo + a
  `libonnxruntime` shared lib + a MiniLM model at RUNTIME — not provisioned in CI, so
  the bench MEASURED recall test does not run there. The default build stays pure-Go.
  **Inference WAS validated locally (2026-06-02, all-MiniLM-L6-v2):** the `reworded`
  MEASURED test (`internal/bench` `TestRewordedMeasuredRecall`) now records the honest
  finding — a real embedder recalls ~50% of disjoint-vocab paraphrases the bag misses
  (<10%), but cosine **cannot** separate the entity-swap hard negatives (their cosine
  ≥ the paraphrases', e.g. "capital of Germany" outscores a genuine reword of
  "...France"), so NO single threshold yields recall without FP. That is the durable
  reason semantic ships in `shadow` behind the threshold learner + drift demote, not a
  fixed cosine floor (see `bench/README.md` §"Measured ONNX run"). `ORT_DYLIB_PATH`
  points at the bundled `onnxruntime_go` dylib; the model + `vocab.txt` live under
  `internal/bench/models/` (gitignored). The entity-swap residual is now addressable by
  the **second-stage serve verifier** (`routes.semantic.serve_verifier`,
  `internal/verify`, default off): an LLM judge (`semantic.ServeVerifier` seam,
  `SetServeVerifier`) reads the new request + the cached ANSWER on a would-be live hit
  and VETOES (forwards) if it doesn't apply — verified against real Ollama to veto the
  France/Germany + email/phone swaps while serving genuine rewords. Veto-only (prevents
  an FP, never causes one); serve-path only (not shadow); fail-toward-forwarding.
- **Auto-promotion SHIPPED (default off, `learning.enable_promotion`) — the capstone of
  the self-calibrating loop.** The drift `Detector` is now BIDIRECTIONAL: it still
  auto-demotes a live route on drift, and now also auto-PROMOTES a shadow route to live
  once its production false-positive signal proves it safe — the symmetric half drift.go
  used to comment "we never auto-promote." Signal: the SrcShadow match-rate (Sample/Record
  carry a `Source` so a leftover live re-check can't inflate the promote rate; demote still
  reads the blended rate, unchanged). Gate (`promotableLocked`): EVERY well-observed model
  (≥ `min_promote_support`, default 100, SrcShadow samples) under the
  `(path,provider,tenant)` triple must clear `promote_bar` (0.99) AND have a learned
  threshold AND be promotable AND be sampleable; one well-observed model below bar
  DISQUALIFIES the triple (the **agreement gate** — `cache.Modes` has no model axis, so
  promoting would serve an unevaluated sibling model; under-supported models are ignored
  and drift backstops them post-promotion). Anti-flap: `promote_bar > drift_bar` (a strict
  dead-band, enforced by `SetPromotion`) + a per-triple latch {pArmed,pPromoted,pBlocked}
  where an auto-demote is a STICKY trip (no auto-re-promote until a human re-promotes,
  which re-arms). Promotability guard is the lane's OWN authority — `semantic.Path.
  CanServeLive()` (==!refuseLiveServe) + a real embedder (NEVER the bag baseline); the
  exact tool lane is always safe. Feasibility: refuses to enable unless `live_sample_rate>0`
  (a route it can't watch must not auto-promote). One `d.mu` owns both transitions (lock
  order d.mu→{Modes m.mu, Recorder rc.mu}, no reverse, alerts outside the lock — exactly
  drift's proven discipline; `modes.Set` under d.mu). Audited (`promotion-controller`
  shadow→live). Designed by a safety-biased judge-panel workflow + cleared by an
  adversarial review (0 confirmed defects). Because the match signal is whitespace-tolerant
  EXACT-text, only DETERMINISTIC routes (tool/structured) ever reach 0.99 — free-form chat
  never auto-promotes, by design. See OPERATIONS.md §6b.
- The **prefix lane is an assist lane, wired (M16)**: the detector is wired into the
  non-stream path (`handler.SetPrefixDetector`), and on a confirmed prefix the
  Anthropic adapter splices a real `cache_control` breakpoint into the **outbound
  body only** (never the keying `req`). OpenAI/Gemini IMPLICIT prefix caching is
  automatic upstream, so their `InjectPrefixCache` are no-ops (a `prefix_confirmed ≫
  prefix_injected` gap is expected). Gemini **EXPLICIT `cachedContent` IS built
  (M23)** — `internal/gemcache` creates a `cachedContents` resource OFF the hot path
  for the request's system+tools and references it on later requests (system+tools
  stripped from the outbound body only; keying unchanged; never serves from cache).
  Default OFF / on-when-configured (`routes.prefix.gemini_explicit_cache`, billable);
  tenant-isolated; fail-open on both create and reference (a server-side resource
  drop self-heals via `Manager.Invalidate`). Validate the exact cachedContents field
  semantics against the live Gemini API on first real use.
- The **control plane is durable + cluster-global + convergent when enabled
  (M17 + M24)**: with `control_plane.durable`, drift demotions and dashboard
  kill-switches persist (per-route versioned keys `acmode:r:`/`acmode:d:`) and replay
  at boot (`Hydrate`), winning over config-live defaults; with
  `storage.redis.distributed` they propagate cluster-wide. M24 made it an
  LWW-register CRDT: every `ModeEvent` carries a `(Ver, Origin)` logical version, the
  in-memory apply and the durable write both version-gate, so a late OLDER delta is
  dropped and same-route writes converge to the greatest version (atomic on shared
  Redis via `store.VersionedKV.SetIfNewer`, else a `cp.mu` read-compare-write).
  Default off (in-memory). NOTE: with durable state the persisted state — not the
  config file — is authoritative for modes. The bag-baseline serve veto
  (`semantic.Path.SetRefuseLiveServe`, M22.6) still refuses live semantic on the bag
  baseline regardless of any mode flip, so a hydrated/broadcast override can NOT
  re-enable unsafe serving.
- Still genuinely out of scope (honest residuals, NOT bugs): the control plane is
  strong-eventual-consistency, **not linearizable consensus** — truly-concurrent
  conflicting writes to one route are RESOLVED by last-writer-wins (the lower version
  is discarded by design), not totally-ordered; a replicated-log consensus layer
  (Raft) remains out of scope. ONNX model **inference** needs a native lib + model at
  runtime (the tagged build + tokenizer/pooling unit tests run in CI; real inference
  was validated locally 2026-06-02 but is not run in CI — it found that cosine alone
  can't separate entity-swap near-duplicates, the shadow-mode residual). **OTel
  tracing** compiles + tests only under `-tags otel` (cache-
  validated to build+run); the default `go list -deps` is asserted otel/onnx-free by
  the M22.1 CI deps-purity job. M23's cachedContents field semantics are unvalidated
  against the live Gemini API. The M22.9 embedder-identity hydration guard is a
  misconfiguration backstop; correctly-configured peers share one identity.

The live bench surfaced (and fixed) a real proxy bug: `buildUpstream` must strip
`Accept-Encoding`, or a gzip-negotiating client makes the upstream return a
compressed body the transport won't auto-decompress → adapter parse fails →
everything passes through uncached. Regression test:
`internal/proxy/gzip_e2e_test.go`.
