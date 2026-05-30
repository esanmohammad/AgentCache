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
internal/store/              KV (ristretto/bbolt/redis) + VectorIndex + distributed
internal/embed/              Embedder + feature-hashing baseline
internal/shadow/             learning/safety: logger, threshold, adaptive_ttl,
                             drift, compare, pattern4/5/6, engine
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
- `store.KV` — `Get/Set/Del`. `store.VectorIndex` — `Add/Search/Remove`.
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

---

## Status

Milestones M0–M10 **plus M1** are complete and committed on `m0-baseline`
(spine, zero-risk lanes, adapters, semantic, hybrid, shadow/learning, risky
patterns, streaming, distributed + auth, cost + dashboard, and the benchmark
harness). Two bench entrypoints: `cmd/bench` (synthetic, network-free, exact FP)
and `cmd/livebench` (real Anthropic/Gemini/OpenCode APIs, LLM-judged FP — keys
from `~/.anvil/.env`, never logged). Sample reports in `bench/REPORT.md` and
`bench/LIVE_REPORT.md`.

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
- The DEFAULT build's semantic embedder is still the **lexical bag-of-words
  baseline** (`embed.NewBag`) — paraphrase matching is limited and semantic ships
  in `shadow`. A real model (ONNX MiniLM) is selectable via `embedder.provider:
  onnx` but requires `go build -tags onnx` (cgo + onnxruntime + a model); that
  tagged backend (`internal/embed/onnx*.go`) is **not compiled in CI/dev here** —
  validate the `onnxruntime_go` API on first tagged build.
- The **prefix lane is an assist lane, wired (M16)**: the detector is wired into the
  non-stream path (`handler.SetPrefixDetector`), and on a confirmed prefix the
  Anthropic adapter splices a real `cache_control` breakpoint into the **outbound
  body only** (never the keying `req`). OpenAI/Gemini `InjectPrefixCache` are
  deliberate no-ops (their prefix caching is automatic) — a `prefix_confirmed ≫
  prefix_injected` metric gap is expected, not a bug. The prefix lane never serves
  from cache. **Explicit Gemini `cachedContent` is NOT built** (synchronous remote
  resource lifecycle on the hot path is unsafe; deferred — still roadmap).
- The **control plane is durable + cluster-global when enabled (M17)**: with
  `control_plane.durable`, drift demotions and dashboard kill-switches persist to L2
  and replay at boot (`Hydrate`), winning over config-live defaults; with
  `storage.redis.distributed` they also propagate cluster-wide. Default off
  (in-memory). NOTE: once durable state exists, the persisted snapshot — not the
  config file — is authoritative for modes. Cluster propagation is best-effort
  eventual consistency (no consensus layer; concurrent conflicting cross-node writes
  to one route may transiently diverge until the next write/restart — drift demotes
  converge safely; durable state is authoritative on restart). The bag-baseline
  serve veto (`semantic.Path.SetRefuseLiveServe`, the M22.6 serve-time gate) now
  refuses live semantic on the bag baseline regardless of any mode flip — so a
  hydrated/broadcast live-semantic override can NOT re-enable unsafe serving.
- Still roadmap (genuinely NOT built): explicit Gemini `cachedContent` (M16
  follow-on — synchronous remote-resource lifecycle on the hot path is unsafe), and
  the durable cluster-CONSENSUS layer the M17 best-effort propagation lacks
  (concurrent conflicting cross-node writes to one route may transiently diverge).
  The **OTel tracing** and **ONNX embedder** backends compile only under their build
  tags (`otel` / `onnx`) and are NOT exercised by the default dev/CI gate — validate
  the pinned otel SDK / `onnxruntime_go` API on the first tagged build (otel is
  cache-validated to compile+run; onnx still needs cgo + libonnxruntime + a model).
  The default `go list -deps` is asserted otel/onnx-free by the M22.1 CI deps-purity
  job. The M22.9 embedder-identity hydration guard is a misconfiguration backstop
  (heterogeneous same-dim/different-model cluster); correctly-configured peers share
  one identity.

The live bench surfaced (and fixed) a real proxy bug: `buildUpstream` must strip
`Accept-Encoding`, or a gzip-negotiating client makes the upstream return a
compressed body the transport won't auto-decompress → adapter parse fails →
everything passes through uncached. Regression test:
`internal/proxy/gzip_e2e_test.go`.
