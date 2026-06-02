# PLAN_V2.md — Remediation & Production-Hardening Roadmap

> Companion to [PLAN.md](./PLAN.md) (the M0–M10 + M1 design + milestone record).
> This document is the **forward plan**: it takes on *everything* a code-level
> audit surfaced — the overstated claims, the silent value-prop gap, and the
> operational/security/observability shell a real deployment needs — not just the
> highest-leverage items. Dated **2026-05-30**.

This plan is exhaustive on purpose. Every item below is anchored to real
`file:line` evidence and proposes concrete signatures, config keys, and tests.
Read §0–§3 for orientation and the rules; §4 for the cross-cutting architectural
rulings that keep the workstreams from fighting each other; §5 for the eleven
detailed milestones (M11–M21); §6 for the program backstops (M22) the
workstreams individually missed; §7 for the whole-program acceptance gate.

---

## 0. Why this plan exists — the audit verdict

A multi-agent code audit (each finding adversarially re-verified) concluded:

- **The "semantic" cache is not semantic.** It ships a feature-hashing
  bag-of-words embedder (`internal/embed/bag.go`, wired unconditionally at
  `cmd/proxy/main.go:92`). Empirically, real paraphrases *miss* (cosine ~0.5)
  while negations *match* (~0.99) — the inverse of what a semantic cache must do.
  ONNX MiniLM is unbuilt; config advertises a model nothing loads.
- **Two of the four advertised "lanes" are weaker than claimed.** The prefix lane
  is detection-only and never wired into the request path (all four
  `InjectPrefixCache` are no-op TODOs); "adaptive TTL" is implemented but never
  called on the live path.
- **It is a clean prototype, not production-ready.** No graceful shutdown, no
  server timeouts, no readiness probe, no body cap, no overload protection;
  cache-poisoning (any parseable 2xx is cached); in-memory-only control plane;
  plaintext transcripts at rest; no purge path.
- **The benchmark headline is largely tautological.** ~87% is an arithmetic
  identity of a repeat-heavy workload; "paraphrases" are token-shuffles the bag
  embedder maps to cosine ~1.0; live "0% FP" is N=12 with Claude judging Claude.

**What genuinely holds up** and must be *preserved* by every change here:
structural tenant isolation, the self-calibrating safety loop
(shadow-sample → threshold learner → drift auto-demote), streaming tee/replay,
the opt-in distributed tier, and the cost engine.

---

## 1. Guiding principles (invariants every workstream obeys)

These extend the CLAUDE.md rules; they are non-negotiable and called out again in
each milestone's tests.

1. **Tenant isolation is sacred.** No request may ever be served another tenant's
   cached response. Every new key/index/structure is length-prefixed and salted
   tenant-first. New surfaces (purge, control-plane persistence, quota keys,
   bench workloads) each carry an isolation regression test.
2. **Default off / safe.** Every new feature ships disabled or in shadow. With all
   new config at its defaults, the binary is **byte-for-byte equivalent to today**.
3. **Fail toward forwarding.** When anything new fails (decrypt error, remote
   embedder timeout, validity gate, limiter), the result is a clean miss /
   uncached passthrough — never a wrong served answer, never a crash.
4. **Protect the single static binary.** The default `go build ./...` stays
   pure-Go, cgo-free, dependency-free. Anything heavy (ONNX, OpenTelemetry) goes
   behind a `//go:build` tag with a no-op/stub default; CI asserts dependency
   purity (see §6, M22).
5. **Extend via setters, never widen `proxy.New`.** New handler capabilities use
   the `SetAuth`/`SetObservers`/`EnableFailureCache` pattern. The *only* sanctioned
   signature change in the whole program is widening `SetAuth`'s second parameter
   to an `auth.Limiter` interface (`*auth.QuotaLimiter` already satisfies it).
6. **Keying is deterministic + injective.** Anything that participates in a key is
   JCS-canonicalized; any transform that touches the body (redaction, prefix
   injection) must either run **after** keying or provably preserve the hash.
7. **Config is append-only this cycle** + gains strict unknown-key rejection (M22)
   so a fat-fingered security key can't silently leave a feature off.
8. **Honesty.** Docs describe what the binary does *today*; everything else is
   explicitly labeled *roadmap*.

---

## 2. Problem inventory → workstream map

| # | Audit finding | Severity | Workstream | Milestone |
|---|---|:--:|---|:--:|
| 1 | "Semantic" lane is lexical bag-of-words; negation-inversion danger; ONNX unbuilt | **Critical** | embedder | M14 |
| 2 | Prefix lane detection-only / unwired; `InjectPrefixCache` no-ops | High | prefix | M16 |
| 3 | Adaptive TTL implemented but never called | Medium | adaptive-ttl | M12 |
| 4 | No graceful shutdown / signal handling; resources leak on exit | High | http-hardening | M11 |
| 5 | No server timeouts (slowloris); unbounded body read (OOM) | High | http-hardening | M11 |
| 6 | No readiness probe; no overload/backpressure | Med/High | http-hardening | M11 |
| 7 | Cache poisoning — any parseable 2xx cached (truncated/safety/soft-error) | High | cache-correctness | M15 |
| 8 | Distributed `Set` doesn't broadcast → stale peer L1 on overwrite | Medium | cache-correctness | M15 |
| 9 | Control plane in-memory only — demotions/kill-switch lost on restart, per-pod | High | control-plane | M17 |
| 10 | No encryption at rest; plaintext transcripts in bbolt/Redis | High | security | M18 |
| 11 | No PII redaction | High | security | M18 |
| 12 | No targeted purge/invalidation (right-to-be-forgotten, bad-version) | High | security | M18 |
| 13 | No in-binary TLS option | Low | security | M18 |
| 14 | No request correlation / tracing / audit log | Medium | observability | M19 |
| 15 | Quota fixed-window, per-instance, unbounded map, off in passthrough | Low/Med | quota-abuse | M20 |
| 16 | Billable shadow re-calls (5% of hits) with no cost ceiling | Medium | quota-abuse | M20 |
| 17 | Benchmark headline tautological; "paraphrases" are token-shuffles; N=12 FP | High | benchmark | M21 |
| 18 | Dead features (cost refresh, dashboard key mint/revoke); README/CLAUDE overstatements | Medium | docs-deadcode | M13 |

Cross-program gaps the eleven workstreams individually missed (CI, cache-format
migration, load/soak, runbook, config schema versioning, the semantic-promotion
gate as *code*, Pattern 5 tests, vector-index scalability, distributed
dim-mismatch, redaction/drift consistency) are collected in **M22 (§6)**.

---

## 3. Phasing, critical path & quick wins

Four phases, ordered so each unblocks the next and nothing fights over `main.go`.

```
P0  Foundation & honesty        ── M11 http-hardening ─┐ (owns the listener/ctx skeleton)
    (highest value-per-effort)     M12 adaptive-ttl    │  parallel
                                   M13 docs-deadcode   ┘
                                          │
P1  Core value-prop + the gate  ── M14 embedder ───────┐ (critical-path long pole)
    that protects every lane       M15 cache-correctness┘ (must land WITH the real embedder)
                                          │
P1b Complete advertised surface ── M16 prefix          ┐
                                   M17 control-plane    ┘
                                          │
P2  Production operability      ── M18 security  M19 observability
    (all opt-in / default-off)     M20 quota-abuse  M21 benchmark (LAST — depends on M14)
```

- **Critical path:** `http-hardening → embedder → benchmark`. M11 first because it
  rewrites the listener that M17/M18/M19/M20 all layer onto; M14 is the long pole
  and gates M21; M21 is last because its genuine-paraphrase workload only *passes*
  with a real embedder.
- **Quick wins (do first, S-effort, high value):** `adaptive-ttl` (S — turns dead
  code into a live README pillar), `docs-deadcode` (stops the docs lying, adds the
  boot self-check every later milestone appends to), `http-hardening` (closes real
  availability gaps and lands the shutdown/ctx skeleton).
- **Dependencies:** only one hard edge — `benchmark` **depends on** `embedder`.
  Everything else is independent and can be parallelized by capacity; the phase
  ordering is about risk and `main.go` contention, not hard compile deps.

---

## 4. Cross-cutting architectural rulings (conflict resolutions)

These are program-level decisions that override any single workstream. They came
out of the sequencing/conflict pass and **must be honored**.

**R1 — ONNX vs single binary.** Default stays `embed.NewBag` (`main.go:92`). All
ONNX code lives behind `//go:build onnx` with a non-tagged stub that returns a
loud error if config selects it. The **dependency-free `RemoteEmbedder`** (stdlib
`net/http` to an OpenAI-compatible endpoint or sidecar) is the *recommended* real
embedding path — it keeps the binary pure-Go for one network hop. CI asserts the
default `go list -deps ./...` contains no `onnxruntime` path.

**R2 — No global `WriteTimeout`.** A global `http.Server.WriteTimeout` would
truncate SSE streams (the headline streaming feature). Configure
`ReadHeaderTimeout`/`ReadTimeout`/`IdleTimeout` **only**. Per-stream deadlines are
opt-in via `StreamWriteTimeout` (default 0 = none) using
`http.NewResponseController` per-chunk reset. A stream-not-truncated regression
ships with M11. **M11 lands first** so M17/M18/M19/M20 layer onto its `srv`/`ctx`.

**R3 — Encryption/redaction are default-off and latency-aware.** The encrypted KV
wraps `store.KV` transparently (latency paid only when enabled); a non-decryptable
value is a **clean miss** (self-heals format mismatch). **Redaction ordering is
critical**: it must run *after* `keying.RawHash`/`ExactKey` are computed
(`handler.go:290-294`) but before persisting the canonical body; it scrubs a
**Store-only copy** so the client always receives the true upstream bytes. Assert
`RawHash`/`ExactKey` equality pre/post redaction.

**R4 — `benchmark` hard-depends on `embedder`.** `GenReworded` ships as a
**DIAGNOSTIC** on the default (bag) build with a test asserting it *fails to hit*
(proving the workload is genuinely hard), and as a **MEASURED** test only under
`//go:build onnx` or a configured `RemoteEmbedder`. Every report row is labeled
DIAGNOSTIC vs MEASURED so a bag-build number is never read as a capability claim.

**R5 — Distributed `Set` stays non-broadcasting by default.** Keys are
content-deterministic. Add an **opt-in** narrow overwrite-broadcast on the
same-key content-change path (reuse `Distributed.Del`'s `invalidateChannel`).
`control-plane` adds a **separate** `agentcache.modes` channel; remote changes
apply via `Modes.ApplyRemote` → `applyLocal` **without re-publishing** (loop
suppression). Both behind the existing `storage.redis.distributed` opt-in.

**R6 — `store.KV` gains no iteration.** `control-plane` persists the **whole**
registry as one JSON snapshot under a fixed key (`acmode:state`) — one `Get` on
boot, bounded by `maxOverrides=8192`. `security`'s purge-by-tenant genuinely needs
enumeration, so it adds a **new optional `store.Scanner`** interface (bbolt cursor
seek / Redis `SCAN`) and a tenant→keys `Indexed` decorator — **not** widening the
core KV contract. Both keep tenant-first keys; purge is tenant-scoped.

**R7 — OpenTelemetry behind a build tag.** Same pattern as ONNX:
`internal/obs/trace.go` (`//go:build !otel`) is a zero-dep no-op `Tracer` used by
default; `internal/obs/trace_otel.go` (`//go:build otel`) holds the exporter and
is the only file importing otel. Correlation-ID (chi middleware) and the audit log
(slog) add **no deps** and ship in the default build.

**R8 — `SetAuth` is the one sanctioned signature widening.** Do **not** widen
`proxy.New`. Widen only `SetAuth`'s second param from `*auth.QuotaLimiter` to an
`auth.Limiter` interface that `*QuotaLimiter` already satisfies — existing callers
remain valid. Add `var _ auth.Limiter = (*auth.QuotaLimiter)(nil)`.

**R9 — `main.go` is edited additively, in order.** M11 establishes the
`srv`/`ctx`/shutdown skeleton (it owns lines ~46-47 and ~240-253). Every later
workstream registers its wiring as an **additive block guarded by a default-off
flag**, never edits another's block, adds its config struct with documented
defaults, and appends warnings to the single boot self-check from M13.

---

## 5. The milestones (M11–M21)

The whole-program **Definition of Done gate** applies to every milestone and is
stated once here so each section lists only its *additional* DoD:

> **Gate (every PR):** `go build ./...`, `go vet ./...`, `gofmt -l internal/ cmd/`
> (prints nothing), and `go test -race -count=1 ./...` all clean. With the
> workstream's new config at defaults, behavior is identical to before the PR.
> A tenant-isolation regression covering the new surface is green.

---

### M11 — HTTP / server production hardening  ·  P0 · effort M · deps: none

**Objective.** Replace the raw `http.ListenAndServe` entrypoint with a hardened,
gracefully-shutdown `*http.Server`: header/read/idle timeouts (no global
`WriteTimeout`, per R2), `signal.NotifyContext` SIGINT/SIGTERM → `srv.Shutdown` +
deferred `Close` of bbolt/Redis/Ristretto/bus + cancel of the distributed ctx, a
real `/readyz`, a configurable `MaxBytesReader` body cap, and a configurable
in-flight + upstream concurrency cap. **This lands first** — it owns the
listener/ctx skeleton everything else layers onto.

**Current state.**
- `cmd/proxy/main.go:250` raw `http.ListenAndServe`; no timeouts, no `Shutdown`,
  no signal trap; distributed ctx is `context.Background()` (`main.go:47`).
- `/healthz` (`main.go:204`) is a static 200 — no readiness.
- `handler.go:169` `io.ReadAll(r.Body)` with no cap; upstream client has a 5m
  timeout (`handler.go:112`) but the inbound side has none.

**Tasks.**
1. `config.go` — extend `type Server`: `ReadHeaderTimeout`, `ReadTimeout`,
   `IdleTimeout`, `ShutdownGrace`, `StreamWriteTimeout` (config.Duration);
   `MaxBodyBytes int64`, `MaxInFlight int`, `MaxUpstreamConcurrency int`.
2. `config.go` `Default()` — `ReadHeaderTimeout 10s`, `ReadTimeout 60s`,
   `IdleTimeout 120s`, `ShutdownGrace 25s`, `MaxBodyBytes 32<<20`, `MaxInFlight 0`
   (unlimited), `MaxUpstreamConcurrency 0`, `StreamWriteTimeout 0`. **No global
   `WriteTimeout` field exists.**
3. `configs/agentcache.yaml` — document the keys under `server:` incl. the
   explicit "no `write_timeout` on purpose (SSE)" note.
4. `obs/obs.go` — add `InFlight prometheus.Gauge` + `RejectedInFlight prometheus.Counter`.
5. `handler.go` — `SetLimits(maxBodyBytes int64, streamWriteTimeout time.Duration)`;
   wrap `r.Body` in `http.MaxBytesReader` before `ReadAll`; map `*http.MaxBytesError`
   (via `errors.As`) → **413**, no upstream call, no cache write.
6. `handler.go` — `SetUpstreamConcurrency(n)` + `acquireUpstream(ctx) (release, err)`
   buffered-channel semaphore, ctx-aware, shared by `doUpstream` and `openUpstream`.
7. `handler.go` — `SetInFlight(n)`: acquire at the top of `handle()`/`handleStream`
   so probes mounted on the root router bypass it; over-cap → **503** "server busy"
   (never a cached body), reflected in the gauge/counter.
8. `main.go` — extract `buildServer(cfg, log) (*http.Server, ready, closers, err)`;
   accumulate a `[]func() error` closer stack; build `srv` with the timeout profile
   (no `WriteTimeout`); `signal.NotifyContext(SIGINT,SIGTERM)`; on signal
   `srv.Shutdown(grace)` then run closers in **reverse** order (cancel dist ctx →
   bus.Close → rkv.Close → l2.Close → l1.Close).
9. `main.go` — `/readyz` pings the live L2 (bbolt `Get` of a sentinel / Redis
   `Ping`), 503 until reachable; register `/healthz`,`/readyz`,`/metrics` **before**
   any limiter.
10. `stream.go` — honor `StreamWriteTimeout>0` via `http.NewResponseController`
    per-chunk reset; default 0 = no deadline (never truncate SSE).

**New contracts.** `Handler.SetLimits`, `SetInFlight`, `SetUpstreamConcurrency`,
`acquireUpstream`; `buildServer(...)`; `obs.Metrics.InFlight`/`RejectedInFlight`;
the new `config.Server` fields.

**New config.** `server.read_header_timeout=10s`, `read_timeout=60s`,
`idle_timeout=120s`, `shutdown_grace=25s`, `stream_write_timeout=0`,
`max_body_bytes=33554432`, `max_in_flight=0`, `max_upstream_concurrency=0`.
**No `server.write_timeout`** (would truncate SSE).

**Tests.** config defaults; 413 on oversized body (no upstream call); in-flight
limiter sheds exactly one of two concurrent slow requests with 503 + metric;
**isolation/safety:** a shed request returns an empty 503 body, never a cached
payload; probes never shed; upstream cap holds an atomic in-flight ≤ N; lifecycle
(bbolt lock released after closers — fresh `OpenBbolt` succeeds); graceful drain;
`/readyz` 503 when Redis unreachable while `/healthz` stays 200;
**stream-not-truncated** under the production timeout profile.

**Risks.** Global `WriteTimeout` truncates SSE → **forbidden** (R2). Limiter as
router middleware would shed probes → put it on the Handler, register probes
first. Closer-ordering bug → run after `Shutdown`, reverse construction order.
`buildServer` extraction → contain only existing wiring + new setters; e2e suite
guards the seam.

**Single-binary tension.** None — all stdlib + already-vendored chi/prometheus.

**Additional DoD.** SIGTERM drains within `shutdown_grace` and releases the bbolt
lock; oversized → 413; streaming survives the new profile; `proxy.New` signature
unchanged (all limits via setters).

---

### M12 — Wire adaptive TTL into the live store path  ·  P0 · effort S · deps: none

**Objective.** Make the FP-budget-shrunk adaptive TTL (`shadow.ProjectTTL` /
`Engine.SuggestTTL`) actually reach the lane `Store` call. Fail-safe: defaults to
the static configured TTL until a route accrues shadow evidence; off by default.

**Current state.** `shadow/adaptive_ttl.go:114` `TTLController.TTL` and
`engine.go:140` `SuggestTTL` exist + are unit-tested but **nothing calls them
outside the shadow package**; lanes store with static `p.ttl` (`tool.go:105`,
`semantic.go:316,330`). README lists adaptive TTL as a pillar of the bounded-FP
story.

**Tasks.**
1. `cache/path.go` — add `type Route struct { Path Name; Provider, Model, Tenant
   string }` (a cache-layer mirror of `shadow.Route` so lanes don't import shadow —
   shadow already imports cache; reverse would cycle) and
   `type TTLController interface { TTLFor(route Route, base time.Duration) time.Duration }`
   with a documented **fail-safe** contract (return `base` on insufficient evidence;
   nil controller = static TTL). TTL is a duration, never a key — no isolation surface.
2. `tool/tool.go` — field `ttlCtl cache.TTLController` + `SetTTLController(c)` +
   `effectiveTTL(req)` helper; `Store` uses `p.effectiveTTL(req)` not `p.ttl`.
3. `semantic/semantic.go` — same setter/helper; apply `effTTL` to **both**
   `kv.Set(valueKey,...)` and `dist.Replicate(...)` so body and vector expire
   together (preserve the no-orphaned-vector invariant).
4. `shadow/engine.go` — `func (e *Engine) TTLFor(route cache.Route, base) time.Duration`
   adapting `SuggestTTL`; `var _ cache.TTLController = (*Engine)(nil)`.
5. `config.go` — `Learning.AdaptiveTTL bool` (default false).
6. `main.go` — gated by the flag, `tp.SetTTLController(eng)` / `sp.SetTTLController(eng)`
   after the existing `SetThresholdFunc`/`SetDistributor` wiring.
7. `configs/agentcache.yaml` — document `learning.adaptive_ttl: false`.

**New config.** `learning.adaptive_ttl` (bool, default false); reuses existing
`learning.ttl_min`/`ttl_max`/`fp_budget`/`min_support` (now given live effect).

**Tests.** Engine adapter returns `base` before samples; returns `ttl_max` for an
all-match route; intermediate for a degraded route; **isolation:** two tenants get
independent results. Lane tests assert the controller TTL reaches `KV.Set` (tool)
and **both** `Set` and `Replicate` (semantic); no-controller = `p.ttl`.

**Risks.** Import cycle → the `cache.Route` mirror avoids it. Over-shrinking → the
controller already returns base until `min_support`; off by default.

**Single-binary tension.** None.

**Additional DoD.** `cache.Path` contract unchanged; with `adaptive_ttl=false`,
TTLs are byte-identical to today; semantic body+vector keep identical expiry.

---

### M13 — Docs honesty + dead-feature completion  ·  P0 · effort M · deps: none

**Objective.** Close the gap between advertised surface and shipped code: complete
the cost price-refresh ticker, complete the dashboard key mint/revoke API (wired
to `KeyStore`), correct README/CLAUDE/ARCHITECTURE/CODE_FLOW with a clear
roadmap-vs-now split, and add the **boot self-check** every later milestone
appends warnings to.

**Current state.** `cfg.Cost.Refresh` (config.go:54) loaded once (`main.go:191`),
no ticker → dead. Dashboard implies key mint/revoke (config.go:178) but
`dashboard.NewServer` gets only stats+modes (`main.go:227`); `KeyStore.Delete`
(`proxykeys.go:124`) and `ProxyKeyAuth.Store()` (`proxykeys.go:146`) have no
runtime caller. README markets semantic (lexical), "four lanes" (really two),
adaptive TTL (until M12), prefix "drives native cache" (no-op); CLAUDE status says
"M0–M10 complete" while adapters carry "later milestone" TODOs.

**Tasks.**
1. `cost/cost.go` — `RefreshLoop(ctx, path, every, onErr, onOK)`; if `path==""` or
   `every<=0` return (no goroutine); ticker calls `reload(path)`; **fail-safe:**
   parse into a temp map first (`parseFile`), `overlay` under lock only on success —
   a bad file never clobbers good prices.
2. `cost/cost.go` — refactor `LoadFile` → `parseFile`+`overlay` (boot byte-identical,
   seed-retention preserved).
3. `obs/obs.go` — `PriceReloads *prometheus.CounterVec` (label `result=ok|error`).
4. `main.go` — start `RefreshLoop` from the process `ctx` when `prices_path != ""`
   && `refresh > 0`.
5. `dashboard/dashboard.go` — `type KeyAdmin interface { Mint(...); Revoke(...) }`
   (avoids importing auth), `SetKeyAdmin(k)`, `/api/keys` (POST mint / DELETE
   revoke) registered only when set, inheriting the token guard; 404 when unset.
6. `auth/keyadmin.go` — `KeyStore.Mint`/`Revoke` adapting `Put`/`Delete` to the
   `KeyAdmin` set (gives `KeyStore.Delete` + `ProxyKeyAuth.Store()` real callers).
7. `main.go` — `ds.SetKeyAdmin(pka.Store())` **only** in `proxy_keys` mode; 404 in
   passthrough (fail closed).
8. `dashboard/index.html` — minimal vanilla-JS key form; hide when `/api/keys` 404s.
9. `semantic/semantic.go` — **adaptive TTL is wired in M12**; here just ensure docs
   reflect that (no duplicate wiring).
10. `config/selfcheck.go` — `Warnings(cfg, embedderName) []string`: (a) `embedder.path`
    set but bag in use; (b) `cost.refresh>0` && `prices_path==""`; (c)
    `prefix.mode==live` while injection unbuilt (until M16); (d) model name advisory.
    `main` logs each at boot.
11–15. **Honesty edits** to README (lanes table → "three active + detection-only
    prefix (roadmap)"; semantic footnote = lexical baseline, ONNX roadmap; price
    refresh now true), CLAUDE (status reflects honest M-state + "Known roadmap
    gaps"), ARCHITECTURE (annotate L3 prefix/L4 semantic), CODE_FLOW (paths map is
    tool+semantic only; `/api/keys`; price RefreshLoop), `agentcache.yaml` comments.
16–18. Tests: cost refresh happy-path + **fail-safe** (garbage file keeps last-good)
    + no-op; dashboard `/api/keys` 404-by-default / 401-no-token / 400-empty-fields /
    DELETE-revokes + **auth isolation** (Mint A & B, no cross-tenant resolution,
    Revoke→`ErrUnknownKey`); self-check table.

**New config.** None new — `cost.refresh`/`embedder.path` already exist; made to do
something / be validated.

**Risks.** Bad reload clobbers prices → temp-map overlay on success only.
Runtime key-mint widens attack surface → proxy_keys-only, token-gated, fail-closed,
rejects empty tenant/upstream_key. Over-correcting docs → distinguish
"works-but-lexical" from "not-wired (roadmap)".

**Single-binary tension.** None — *reduces* it by being honest; surfaces the
ONNX-path-with-bag mismatch via the self-check.

**Additional DoD.** No config field or README sentence describes behavior the
binary doesn't perform; cost refresh proven fail-safe; `/api/keys` works in
proxy_keys, 404 in passthrough.

---

### M14 — Real semantic embedder (the core value-prop fix)  ·  P1 · effort L · deps: none · **critical path**

**Objective.** Replace the silent bag-of-words embedder with a genuine sentence
embedder behind the existing `embed.Embedder` seam, via two opt-in backends — an
ONNX MiniLM path (cgo, `//go:build onnx`) and a **dependency-free remote/HTTP
client** (the recommended path, per R1). Read `Embedder.Provider/Model/Path`, size
the index from `emb.Dim()`, and **refuse to serve live semantic on the bag
baseline** without an explicit override.

**Current state.** `main.go:88-92` hardcodes `embed.NewBag(dim)` and reads only
`Embedder.Dim`; `config.go:210` advertises `all-MiniLM-L6-v2`/`./models/minilm.onnx`
that nothing reads. `bag.go:17-19` self-describes as lexical, not semantic. Serve
gate trusts cosine alone (`semantic.go:180-188`). `vector.go` cosine == dot product
→ requires L2-normalized inputs; `Add` silently drops wrong-dim vectors
(`vector.go:32-34`) → a dim mismatch is total, silent cache failure. Reranker is a
hand-weighted logistic, "No second ONNX model" (`reranker.go`).

**Tasks.**
1. `embed/embed.go` — `type Kind` (`bag|remote|onnx`), `type Config { Provider Kind;
   Model, Path string; Dim int; Endpoint, APIKeyEnv string; Timeout time.Duration;
   Normalize bool }`, `type Described interface { Kind() Kind }`, factory
   `New(Config) (Embedder, error)` — never silently falls back to bag for an unknown
   provider (fail loud).
2. `embed/bag.go` — `Kind() Kind { return KindBag }`.
3. `embed/remote.go` (new) — `RemoteEmbedder` over stdlib `net/http`; key from
   `os.Getenv(APIKeyEnv)` (never config text, never logged); POST `{model, input}`,
   decode OpenAI-compatible `{data:[{embedding}]}`; **any error → return error so
   the lookup is a clean miss** (fail toward forwarding); L2-normalize; dim mismatch
   → error not a wrong-length vector; `Kind()=KindRemote`.
4. `embed/onnx.go` (new, `//go:build onnx`) — `ONNXEmbedder` over onnxruntime + a
   pure-Go WordPiece tokenizer; mean-pool + L2-normalize; `Dim()=384`; mutex/pool
   guard (ORT sessions aren't goroutine-safe).
5. `embed/onnx_stub.go` (new, `//go:build !onnx`) — `newONNX` returns an explanatory
   error so config can reference onnx without the tag, failing loud.
6. `embed/bag.go` — export `L2Normalize([]float32)` for reuse (consistency with the
   `vector.go` dot==cosine assumption).
7. `config.go` — `Embedder.Provider` (default `"bag"`), `Endpoint`, `APIKeyEnv`,
   `Timeout`, `Normalize *bool`, plus `routes.semantic.negation_guard bool` (default
   false) and `embedder.allow_bag_live bool` (default false).
8. `main.go` — build via `embed.New(...)`; `os.Exit(1)` on error (a misconfig must
   not boot a silently-broken cache); `idxDim := emb.Dim()` drives `NewBrute`
   (warn if `!= cfg.Embedder.Dim`); **startup guard** `enforceEmbedderSafety`: if the
   embedder is the bag baseline AND semantic default is live AND `!allow_bag_live`,
   warn loudly and `modesReg.SetDefault(PathSemantic, ModeShadow)`.
9. `semantic/negation.go` (new) — optional, default-off `negationMismatch(qTokens,
   dTokens)` over a table-driven antonym/negation set; a **safety veto only** — can
   only turn a hit into a miss, never the reverse.
10. `semantic/semantic.go` — persist query tokens for the guard (Option A: hybrid-only
    first cut, documented; hybrid is default).
11. `main.go` — wire `SetNegationGuard(true)` when configured.
12. `configs/agentcache.yaml` — document `provider: bag|remote|onnx` + commented
    remote/onnx examples; state bag is lexical-only.
13. `embed/remote_test.go` — fake endpoint: paraphrase pair → high cosine, negation
    pair → low; timeout/500/garbage → error (fail-toward-miss); unit-norm output;
    key from env never in struct; factory table (bag/remote/onnx-no-tag-error/unknown-error).
14. `cmd/proxy/embedguard.go` (+test) — extract the guard as a unit-testable
    `enforceEmbedderSafety(emb, modes, allowBagLive, log) bool`.

**New contracts.** `embed.New`, `embed.Config`, `embed.Kind`, `embed.Described`,
`embed.L2Normalize`, `embed.NewRemote`, (onnx) `newONNX`,
`(*semantic.Path).SetNegationGuard`, `enforceEmbedderSafety`.

**New config.** `embedder.provider="bag"`, `embedder.endpoint`, `embedder.api_key_env`,
`embedder.timeout=5s`, `embedder.normalize`, `embedder.allow_bag_live=false`,
`routes.semantic.negation_guard=false`.

**Tests.** factory dispatch; remote paraphrase-high/negation-low/fail-to-miss;
unit-norm; embedguard demotes bag+live→shadow (unless allow); remote/onnx+live stay
live; **isolation** unchanged (per-namespace index).

**Risks.** ONNX breaks static binary → R1 (build tag + stub + remote recommended).
Remote latency on hot path → bounded timeout + fail-to-miss. Dim mismatch silently
breaks cache → size index from `emb.Dim()`, warn on disagreement; (distributed
dim-guard is M22). Negation guard false-vetoes → off by default, safety-only.

**Single-binary tension.** Real, resolved by R1.

**Additional DoD.** Default build pure-Go/dep-free; `-tags onnx` and a remote
config both produce paraphrase-aware matching; bag+live semantic is refused unless
explicitly forced; index dim derives from the embedder.

---

### M15 — Cacheability gate + distributed overwrite invalidation  ·  P1 · effort M · deps: none (land WITH M14)

**Objective.** Add a cacheability gate that runs on every successful upstream
response **before** any `Store`, on both non-stream and stream paths, rejecting
responses unsafe to replay (empty content, `length`/`safety` stop reason, 200
soft-error bodies) by forwarding them uncached. Separately, add the opt-in
distributed overwrite-invalidation (R5). **Lands with M14** because a *more powerful*
matcher that can replay a truncated/soft-errored response for a full TTL is exactly
the failure a real embedder makes more likely.

**Current state.** `handler.go:462-477` `fetch()` caches any 2xx whose body
`ParseResponse` decodes; `handler.go:402-406` stores with no inspection of
content/stop-reason; `ParseResponse` only normalizes finish reasons
(`openai_chat.go:303`, `anthropic.go:311`) — empty choices / `length` /
`content_filter` all cacheable. Tool lane is **live by default** (`config.go:219`).
`distributed.go:137-140` `Set` doesn't broadcast; only `Del` does (`:145`).

**Tasks.**
1. `cache/validity/validity.go` (new) — pure `Gate{RejectEmptyContent, RejectTruncated,
   RejectSafety, RejectSoftError}`; `Cacheable(resp) (ok bool, reason string)`:
   empty content (whitespace-only text counts), `StopReason=="length"`/`"safety"`,
   and a conservative package-level regexp for top-level 200 error envelopes
   (`"error":{`, `"blockReason"`, `"promptFeedback"` …). Heavy doc on *why* each is
   unsafe to pin for a TTL.
2. `handler.go` — `SetCacheGate(g)` (nil = current behavior); `New(...)` unchanged.
3. `handler.go` — non-stream path: compute `cacheable,reason` before the store
   block; gate `p.Store` on `cacheable`; when `!cacheable`, still **write
   `resp.Raw` to the client with X-AgentCache: miss** but account `"uncacheable"`.
4. `stream.go` — mirror on the streaming path (client already got the live tee).
5. `obs/metrics.go` — `Uncacheable *prometheus.CounterVec` (label `reason`); keeps
   high-cardinality reason off the main `Requests` vec (uses `decision="uncacheable"`).
6. `config.go` — `type Validity {Enabled, RejectEmptyContent, RejectTruncated,
   RejectSafety, RejectSoftError}`; `Default()` all **true** (reject responses
   demonstrably wrong to replay; failure mode = forward-uncached = safe).
7. `main.go` — wire `SetCacheGate` when `validity.enabled`.
8. `configs/agentcache.yaml` — document the block.
9. `store/distributed.go` — `SetInvalidateOnOverwrite(on bool)` (default off);
   `Set` detects a same-key content change and publishes on `invalidateChannel` so
   peers drop stale L1; honest comment update (per R5).
10–12. Tests: validity unit table (empty/whitespace/length/safety/tool-use-only/
    soft-error/legit-text-with-"error"/all-off/nil); **poisoning regression**
    (finish_reason=length 200 served once but never cached → 2nd identical request
    re-hits upstream); soft-error variant; **control** (normal `stop` body caches →
    2nd is a hit, one upstream call); streaming gate; re-run
    `TestDistributedTenantIsolation`; distributed overwrite (peer L1 evicted on
    content change; control with flag off unchanged).

**New contracts.** `validity.Gate`/`New`/`Cacheable`; `Handler.SetCacheGate`;
`Distributed.SetInvalidateOnOverwrite`; `obs.Metrics.Uncacheable`; `config.Validity`.

**New config.** `validity.enabled=true`, `reject_empty_content=true`,
`reject_truncated=true`, `reject_safety=true`, `reject_soft_error=true`;
`storage.redis.invalidate_on_overwrite=false`.

**Risks.** Soft-error regexp false-positives reject legit JSON-bearing answers →
anchor to JSON key shapes, not free text; conservative; covered by a
"legit-text-with-error" test. Over-rejection lowers hit rate → control test proves
normal bodies still cache.

**Single-binary tension.** None.

**Additional DoD.** Truncated/safety/empty/soft-error responses are forwarded
uncached and never replayed; normal responses still cache; tenant isolation
unaffected.

---

### M16 — Complete the prefix lane (or honestly retire it)  ·  P1b · effort L · deps: docs-deadcode (README correction)

**Objective.** Wire the orphaned prefix `Detector` into the request path so a
stable prefix per `(tenant, apiKey)` is detected/metered, and make
`InjectPrefixCache` actually drive native caching **where that is real**: Anthropic
`cache_control` (genuinely actionable), OpenAI = honest no-op (automatic upstream),
Gemini explicit `cachedContent` = opt-in behind a build tag.

**Current state.** All four `InjectPrefixCache` return `req.Raw` unchanged with
"later milestone" TODOs (`anthropic.go:764`, `gemini.go:676`, `openai_chat.go:703`,
`openai_responses.go:872`); `internal/cache/prefix` is never imported outside its
test; `PathPrefix` has no entry in the paths map; `classifier.go:45-51` only returns
PathTool/PathSemantic. README claims it "drives the provider's own prompt cache."

**Tasks.**
1. `handler.go` — `SetPrefixDetector(d *prefix.Detector, anthropicTTL string)` +
   a `prefix *prefix.Detector` field (no `New` widening).
2. `handler.go` — `prefixAPIKey(id, r)`: a **non-leaking** credential fingerprint
   (`sha256(cred)[:16]`) to sub-partition a tenant's callers; never stores the raw key.
3. `handler.go` — `Observe(tenant, prefixAPIKey, body)` on the non-stream parseable
   path; meter confirmations.
4. `handler.go` — on a confirmed boundary + Anthropic + prefix live, call
   `InjectPrefixCache(req, boundary)` and forward the rewritten body — **only
   `ur.body`, never `req` used for keying**, so `RawHash`/`ExactKey` are unchanged
   (two requests differing only by a breakpoint share a key). Safe on the live path
   (a hit short-circuits before upstream; injection only reduces cost, never changes
   the response).
5. `anthropic.go` — real `cache_control` injection on **raw JSON** (not the typed
   struct, which drops unknown fields): pick the last `system` block (or convert a
   string system) else the last content block of the first prefix-spanning message;
   set `cache_control:{type:"ephemeral", ttl}`; fail toward returning `req.Raw`
   unchanged on any error; one breakpoint at the stable prefix tail.
6. `anthropic.go` — `SetCacheControlTTL(ttl)` (`"5m"|"1h"`, default `"1h"`),
   preserving the `NewAnthropic` signature.
7. `openai_chat.go` / `openai_responses.go` — keep `InjectPrefixCache` an **explicit,
   documented no-op** (OpenAI prefix caching is automatic; no request knob).
8. `gemini_prefix_cachedcontent.go` (new, `//go:build gemini_cachedcontent`) —
   opt-in explicit `cachedContent` create/reuse in a TTL-bounded, isolation-keyed
   registry; default build keeps the no-op.
9. `main.go` — construct the `Detector`, register `PathPrefix` in `modesReg`
   defaults (so the dashboard can flip it), `SetPrefixDetector`, apply
   `SetCacheControlTTL`.
10. `config.go` — `routes.prefix.window` (default 8).
11. `obs/obs.go` — `PrefixConfirmed`/`PrefixInjected` CounterVecs (label provider) —
    `confirmed >> injected` for OpenAI/Gemini is the honest "they're automatic" signal.
12. `classifier.go` — doc note: prefix is an **assist** lane, not a serve-from-cache
    lane; `Classify` still picks PathTool/PathSemantic; `PathPrefix` is a mode/metrics
    route only.
13–14. `agentcache.yaml` + README/PLAN corrections (mode gates Anthropic injection
    only; OpenAI automatic; Gemini explicit is build-tagged).
15. `anthropic_test.go` — replace the stale "returns Raw" test with behavior tests
    (boundary>0 on a system-bearing request → chosen block has `cache_control`;
    malformed JSON → unchanged); keep OpenAI/Gemini no-op tests with an intentional-no-op comment.

**New contracts.** `Handler.SetPrefixDetector`, `prefixAPIKey`,
`AnthropicAdapter.SetCacheControlTTL`, real `AnthropicAdapter.InjectPrefixCache`,
`obs.Metrics.PrefixConfirmed`/`PrefixInjected`, (build tag) Gemini cachedContent.

**New config.** `routes.prefix.window=8`; `routes.prefix.mode` (now *read*; gates
Anthropic injection only — safe to re-mean since it only reduces cost);
`min_prefix_bytes`/`confirmations`/`anthropic_ttl`/`gemini_min_explicit` (now read);
build tag `gemini_cachedcontent` (off by default).

**Tests.** detector partitioning (one tenant can't confirm another's boundary);
Anthropic injection places `cache_control` at the right block; keying unchanged
pre/post injection; OpenAI/Gemini remain no-ops; metrics increment.

**Risks (7).** Mid-block `cache_control` is invalid → map boundary to enclosing
block. Typed struct drops unknown fields → operate on raw JSON. Injection changing
the key → only `ur.body` rewritten; regression asserts `RawHash` stable. Gemini
resource lifecycle → opt-in build tag only.

**Single-binary tension.** Default build adds nothing; Gemini explicit is behind
`//go:build gemini_cachedcontent`.

**Additional DoD.** Prefix lane is no longer dead code; Anthropic `cache_control`
is injected on confirmed boundaries; keying/isolation unchanged; README states
exactly what is "driven" vs automatic.

---

### M17 — Durable + cluster-global control plane  ·  P1b · effort M · deps: M11 (shutdown ctx)

**Objective.** Make per-route mode overrides + per-path defaults survive restarts
and propagate across a cluster, so a drift auto-demote or dashboard kill-switch is
global and durable, not per-pod and amnesiac. Off by default (in-memory); fails
toward the in-memory registry on any backend error.

**Current state.** `modes.go:23-37` is in-process maps with no persistence; drift
(`drift.go:121`) and dashboard (`dashboard.go:105-108`) write only in-memory; the
bus carries only `invalidate` + `vec` channels (`distributed.go:29-30`). Restarts
revert to config defaults; cluster demotions/kill-switches are per-pod.

**Tasks.**
1. `cache/control_plane.go` (new) — `type ModeEvent {Op, Path, Provider, Tenant,
   Mode}` (JSON), `type ControlPlane interface { Apply(ModeEvent); Load()
   ([]ModeEvent, error) }`; nil default = zero-cost in-memory path.
2. `cache/modes.go` — `cp ControlPlane` field + `SetControlPlane(cp)` (no `NewModes`
   widening); split each mutator into a public method (memory-mutate → `cp.Apply`)
   and an unexported `applyLocal` (memory only).
3. `cache/modes.go` — `Hydrate() error` (boot replay via `applyLocal`); a persisted
   demotion **overlays/wins over** a config `live` default.
4. `controlplane/control_plane.go` (new pkg, imports cache+store — no cycle) —
   `ModeControlPlane{kv, bus, log}` implementing `cache.ControlPlane`; per R6 persist
   the **whole** registry snapshot under `acmode:state` (one `Get` on Load);
   broadcast per-change deltas on `agentcache.modes`; `Listen` replays via `ApplyRemote`.
5–6. Isolation-safe single state key (`acmode:state`, no user bytes; snapshot fields
   carry path/provider/tenant separately); `ttl 0`.
7. `cache/modes.go` — `ApplyRemote(ev)` (loop-safe, memory-only, no re-broadcast).
8. `config.go` — `ControlPlane{Durable bool}` (default false); cross-instance leg
   additionally needs `storage.redis.distributed`. `durable && !distributed` =
   restart-durability on bbolt with no broadcast (a valid mode).
9. `main.go` — when durable: `SetControlPlane`, `Hydrate` (after config defaults
   seeded), `Listen` if bus exists.
10. `drift.go` — **no code change** (inherits persistence via `Set`); one doc note.
11–13. Tests: fake bus + fake KV (Apply persists+publishes; Load round-trips;
   Hydrate sees a peer's override; `ApplyRemote` doesn't re-publish);
   **restart-precedence** (persisted shadow demotion wins over config live;
   untouched tenant keeps config default — isolation); **cluster e2e** over
   miniredis (propagation + no loop + isolation); best-effort failure (backend error
   never panics/blocks `Set`).
14. `agentcache.yaml` — document `control_plane.durable` + the `agentcache.modes`
   channel.

**New contracts.** `cache.ModeEvent`, `cache.ControlPlane`, `Modes.SetControlPlane`/
`Hydrate`/`ApplyRemote`/`applyLocal`; `controlplane.New`/`Apply`/`Load`/`Listen`;
`store.modesChannel`; `config.ControlPlane`.

**New config.** `control_plane.durable=false`; reuses `storage.redis.distributed`.

**Risks (6).** Broadcast loop → `ApplyRemote` never calls `Apply`. No KV iteration →
single snapshot key (R6). Hydrate ordering re-promotes a demoted route → Hydrate
**after** config seed; dedicated precedence test. Permanent shadow pin → drift
demotions are re-armable; a re-promotion is itself persisted (single durable
recovery action). Slow Redis stalls `Set` → Apply is best-effort, swallow+log.
Snapshot RMW race → serialize under the controlplane mutex.

**Single-binary tension.** Low — default off is byte-identical; durable-only reuses
the existing bbolt; the broadcast leg only activates under the existing distributed
opt-in; bus is nil-tolerant.

**Additional DoD.** `cache.Modes` contract unchanged; an override survives a
simulated restart and wins over config; a `Set` on one instance propagates to a
second without looping; tenant isolation holds at the control plane.

---

### M18 — Security & compliance  ·  P2 · effort L · deps: M11 (shares `*http.Server` for TLS)

**Objective.** Four independently-toggleable, default-off features that preserve
isolation and the static binary: (1) AES-256-GCM encryption-at-rest as a transparent
KV wrapper; (2) field-level PII redaction at the Store boundary (per R3); (3) a
token-gated purge/invalidation admin API (by tenant / tenant+provider+model / key)
backed by `store.Scanner` + a tenant→keys index (R6); (4) in-binary TLS/mTLS +
Redis TLS+AUTH.

**Current state.** bbolt writes plaintext (`l2_bbolt.go:100-124`, only `0o600`);
Redis has no TLS/AUTH (`redis.go:32`); stored values are full transcripts incl.
`Raw`+`StreamChunks` (`types.go:99-100`); `store.KV` is Get/Set/Del only — no
enumeration, keys are `SHA-256(body)` so purge-by-tenant isn't composable;
`main.go:250` is plain HTTP; `KeyStore.Delete` unused.

**Tasks.**
1. `store/encrypted.go` (new) — `Encrypted{inner KV; aead}`, `NewEncrypted(inner,
   key)` (require 32-byte key); `Set` prepends a random nonce, seals the **value**
   (keys pass through — they're digests, and encrypting them would break purge +
   determinism); `Get` treats any non-decryptable value (too short / bad tag /
   legacy plaintext) as a **clean miss** (self-heals, never crashes, never leaks).
2. `store/keyloader.go` (new) — `LoadEncryptionKey(cfg)` (64-hex or base64, or
   `key_file`); never logged.
3. `store/store.go` — add **optional** `type Scanner interface { Scan(ctx, prefix,
   fn) error }` (do NOT widen KV); Encrypted/Tiered/Distributed forward to inner.
4. `store/l2_bbolt.go` — `Scan` via cursor `Seek(prefix)` (byte-ordered, O(matches)).
5. `store/redis.go` — `Scan` via non-blocking `SCAN`+`MATCH`; `NewRedisWithOptions(
   addr, password, db, tlsCfg)`; keep `NewRedis(addr)` delegating.
6. `store/indexed.go` (new) — tenant→keys `Indexed` decorator (`tenantOfKey` parses
   the documented schemas); `PurgeTenant(ctx, tenant, del)`; best-effort index,
   Scanner fallback authoritative; never cross-tenant.
7. `redact/redact.go` (new pkg) — `Redactor` + default-off `Scrubber` (email/phone/
   cc/ip + custom regexes); **deterministic** (same input → same output → stable
   key); nil = no-op; doc that redaction is lossy and changes the keyspace.
8. `handler.go` — `SetRedactor(r)`; per R3, scrub the **request before keying** and
   a **Store-only copy** of the response (client gets the true upstream bytes).
9. `admin/admin.go` (new pkg) — token-gated `POST /admin/purge`,
   `POST/DELETE /admin/keys`; reuse `dashboard.TokenAuthorizer` (constant-time,
   fail-closed on empty token); log tenant+count, never bodies.
10. `store/purge.go` (new) — `KVPurger.PurgeTenant`/`PurgeRoute`/`PurgeKey`; builds
   the tenant-first length-prefixed prefix per path; Scanner or Indexed; calls a
   `SemanticPurgeHook` so purged value keys also drop in-process vectors.
11. `semantic/semantic.go` — `PurgeNamespacePrefix(tenantPrefix)` removes in-process
   vectors/docs for a tenant's namespaces.
12. `main.go` — `http.Server` + optional `ListenAndServeTLS` (+ mTLS
   `RequireAndVerifyClientCert`); (note: M11 already built the server — this adds
   the TLS branch).
13. `main.go` — wire Encrypted (before Tiered, so bbolt + Redis both encrypt),
   Indexed (when purge enabled), Redis password/TLS, Redactor, admin (mounted only
   when `admin.enabled && admin.token != ""`, else fail-closed warning).
14. `config.go` — `Server.TLS{Enabled, CertFile, KeyFile, ClientCAFile}`;
   `Redis.{Password, DB, TLS}`; `Security{Encryption{Enabled, Key, KeyFile},
   Redaction{Enabled, Emails, Phones, CreditCards, IPs, Patterns, Placeholder}}`;
   `Admin{Enabled, Token, Purge}` — **all zero/false** in `Default()`.
15. `agentcache.yaml` — commented default-off blocks with the isolation note.
16–20. Tests: encryption round-trip + ciphertext-on-disk + nonce-uniqueness +
   wrong-key/truncated/legacy → clean miss; **purge tenant isolation** (PurgeTenant(A)
   removes only A across tool/sem/fail prefixes, B intact — bbolt Scanner + in-memory
   Indexed); route scoping; distributed purge broadcast; redaction determinism +
   key-stability + client-fidelity; semantic purge removes the vector; admin
   auth/method/fail-closed/`KeyStore.Delete`; TLS+mTLS smoke; default-build regression.

**New contracts.** `store.Encrypted`/`NewEncrypted`; `store.Scanner`;
`store.Indexed`/`PurgeTenant`; `store.KVPurger`; `store.NewRedisWithOptions`;
`redact.Redactor`/`New`/`ScrubRequest`/`ScrubResponse`; `Handler.SetRedactor`;
`semantic.Path.PurgeNamespacePrefix`; `admin.Server`/`admin.Purger`.

**New config.** `server.tls.{enabled,cert_file,key_file,client_ca_file}`;
`storage.redis.{password,tls,db}`; `security.encryption.{enabled,key,key_file}`;
`security.redaction.{enabled,emails,phones,credit_cards,ips,patterns,placeholder}`;
`admin.{enabled,token,purge}` — all default-off.

**Risks (7).** Encryption changes on-disk format → decrypt failure = clean miss +
self-heal; document "enabling encryption invalidates the existing DB; use a fresh
path" (ties to M22 cache-format versioning). Lost key → misses are safe; `key_file`,
never logged. Redaction before keying changes keys → default off, deterministic,
key-stability test, scrub a Store-only copy. Index drift → Scanner fallback is
authoritative; prefix is tenant-first so never over-deletes. Open admin endpoint →
mounted only with token, constant-time, fail-closed, never on default build.
Purged value with live vector → `PurgeNamespacePrefix`; a missing value key already
returns a clean miss. `http.Server` switch → keep plain-HTTP default branch (M11
already did this); TLS is separate opt-in.

**Single-binary tension.** None — crypto/tls/x509/aes/regexp are all stdlib; Redis
password/TLS lives inside the already-opt-in distributed branch.

**Additional DoD.** All four default off; AES-256-GCM transparent; redaction
deterministic + client-faithful; purge token-gated, fail-closed, broadcast,
**never crosses tenants**; in-binary TLS/mTLS works; default build unchanged.

---

### M19 — Observability: correlation, tracing, audit log  ·  P2 · effort L · deps: M13, M17 (audit records real events)

**Objective.** (1) Every request carries a correlation ID flowing into slog, the
`X-AgentCache-Request-Id` response header, and optionally upstream; (2) OpenTelemetry
spans wrap classify/lookup/upstream/store **behind `//go:build otel`** (no-op
default, per R7); (3) a structured audit log records who/what/when for mode changes
(drift + dashboard), proxy-key mint/revoke/use-failure, and purges, to slog + an
optional sink. All off/safe by default; tenant is a logged field, never a key.

**Current state.** Only `middleware.Recoverer` (`main.go:203`); no RequestID; no
otel/TraceID; no audit trail; drift `Alert` just logs (`engine.go:66-72`).

**Tasks.**
1. `obs/trace.go` (new) — no-op `Tracer`/`Span` (zero deps, default build).
2. `obs/trace_otel.go` (new, `//go:build otel`) — otel-backed tracer + shutdown
   flush; `//go:build !otel` twin resolves `NewTracer()` per build.
3. `obs/reqlog.go` (new) — `WithLogger`/`LoggerFrom` + `RequestLogger(base)`
   middleware (reads `middleware.GetReqID`, sets `X-AgentCache-Request-Id`).
4. `obs/audit.go` (new) — `AuditEvent{Time, ReqID, Actor, Action, Path, Provider,
   Tenant, Before, After, Detail}`, `AuditSink`, `AuditLog{log, sink}`,
   `Record(e)` (slog + optional sink), `NopAuditSink`.
5. `cache/modes.go` — `SetAuditHook(fn)`; invoke **outside** the lock (mirror
   drift's discipline); nil = no behavior change.
6. `shadow/engine.go` — `SetAudit(a)`; `onDemote` records an `ActionModeChange`
   (Actor `drift-detector`, live→shadow, match_rate+samples).
7. `handler.go` — `tracer obs.Tracer` field (no-op default); enrich the context
   logger with `tenant` after auth; bracket Classify/Lookup/upstream/Store with
   spans; replace `h.log` warns with `LoggerFrom(ctx)`; emit `ActionAuthDenied`
   (redacted key prefix only) on auth failure.
8. `handler.go` — `SetObservability(tracer, audit)` (both nil-safe).
9. `stream.go` — use `LoggerFrom`; tracer spans around open/Store.
10. `handler.go` — optional outbound `X-AgentCache-Request-Id` in `buildUpstream`
    when `forward_request_id` (never tenant/credential).
11. `dashboard/dashboard.go` — emit `ActionModeChange` attributed to `dashboard:reqID`.
12. `handler.go`/`main.go` — `ActionKeyMint` per seeded key (replace bare log);
    document the revoke seam (the runtime mint/revoke API itself is M13/M18).
13. `main.go` — `audit := NewAuditLog(log, nil)`; `modesReg.SetAuditHook(...)`;
    `tracer := NewTracer()` (or otel when built+configured); `SetObservability`;
    `eng.SetAudit`; chi chain: `RequestID` → `RequestLogger` → `Recoverer`.
14. `config.go` — `Obs{ForwardRequestID, Tracing{Enabled, Endpoint, ServiceName,
    SampleRatio}, Audit{Enabled}}` — all off; `service_name="agentcache"`.
15. `agentcache.yaml` — commented `obs:` block (tracing requires `-tags otel`).
16–17. Tests: audit (nil sink → one slog record; sink fan-out; **credential never
    present**); no-op tracer safe + default `go list -deps` has no otel; modes hook
    fires once outside the lock (under -race); e2e request-id on every response;
    inbound `X-Request-Id` honored; **upstream-forward isolation** (header has the id,
    never tenant/credential); drift/dashboard/auth-denied audit events.

**New contracts.** `obs.Span`/`Tracer`/`NewTracer`/(otel)`NewOtelTracer`;
`obs.RequestLogger`/`WithLogger`/`LoggerFrom`; `obs.AuditEvent`/`AuditSink`/
`AuditLog`/`NewAuditLog`/`Record`/`NopAuditSink`; `Modes.SetAuditHook`;
`Engine.SetAudit`; `Handler.SetObservability`; `upstreamReq.reqID`.

**New config.** `obs.forward_request_id=false`; `obs.tracing.{enabled=false,
endpoint, service_name=agentcache, sample_ratio=0}`; `obs.audit.enabled=false`.

**Risks (5).** otel bloats default binary → R7 (build tag + deps-purity CI). Logs
leak a credential → audit carries only the opaque tenant id + redacted key prefix;
secrecy test. Audit hook under lock deadlocks → invoke outside lock; -race test.
Middleware ordering masks panics → keep Recoverer after RequestID/RequestLogger.
Hot-path/async-drift cost → `reqID` is one string copy; async drift falls back to
`slog.Default()`.

**Single-binary tension.** otel only — resolved by R7. Correlation + audit add no deps.

**Additional DoD.** Both `go build ./...` and `go build -tags otel ./...` succeed;
default deps have no otel; every response carries `X-AgentCache-Request-Id`; drift +
dashboard mode changes each emit exactly one attributed `ActionModeChange`; the
upstream correlation header carries neither tenant nor credential.

---

### M20 — Quota, backpressure & shadow-sample cost ceiling  ·  P2 · effort M · deps: none (R8 applies)

**Objective.** Replace the per-instance fixed-window limiter with a bounded,
reaped token-bucket that also works in passthrough; add an opt-in Redis distributed
limiter (fail-open); and cap the billable live shadow-sampling path with a per-route
rate + global USD/min ceiling. All default-off / default-same.

**Current state.** `quota.go:44-61` fixed-window (2× boundary burst), per-instance,
unbounded tenant map, only in proxy_keys mode; passthrough has no quota. Shadow
live-sampling (`config.go` default 0.05; `handler.go:275-278`→`fetch`) makes
billable upstream re-calls with no ceiling (`engine.go:93-95`).

**Tasks.**
1. `auth/quota.go` — `type Limiter interface { Allow(tenant string, limit int) bool }`;
   `var _ Limiter = (*QuotaLimiter)(nil)` (so `SetAuth` call sites are unchanged, R8).
2. `auth/quota.go` — rework `QuotaLimiter` to a **token bucket** (removes 2× burst);
   keep the `now` seam; `NewQuotaLimiter(window)` unchanged + `NewQuotaLimiterWithReaper(
   window, idleTTL, reapEvery)` (background reaper bounds the map) + `Close()`.
   **Update `TestQuotaLimiter_FixedWindow`** to smoothed semantics.
3. `auth/quota.go` — `quotaKey(tenant)` = `q:{len}:{tenant}` (tenant-first, length-prefixed).
4. `auth/quota_redis.go` (new) — `RedisLimiter` via `INCR`+`EXPIRE NX` (or sliding-window
   Lua), 250ms ctx, **fail-open** to the in-process fallback on error; only constructed
   when distributed.
5. `main.go` — build `lim auth.Limiter` once; in-process reaper variant; Redis when
   `distributed && quota.distributed`; widen `SetAuth(a, lim)` (R8); install
   passthrough quota when `passthrough_per_min>0`; `Close` on shutdown.
6. `auth/proxykeys.go` — `PassthroughAuthWithQuota{PerMin}` (zero-value
   `PassthroughAuth` unchanged).
7. `config.go` — `Auth.Quota{Window=1m, IdleTTL=10m, Distributed=false,
   PassthroughPerMin=0}`.
8. `shadow/sampling.go` (new) — `samplingGovernor` with per-route token bucket +
   global rolling USD/min budget; `CostEstimator interface { SavedUSD(model, Usage)
   float64 }` (satisfied by `*cost.Engine`); `<=0` = unlimited.
9. `shadow/engine.go` — `ShouldSampleLive(route, estUSD) bool` (budget-aware;
   gov nil → probabilistic only); `RecordSampleSpend(usd)`; `SetSamplingCost(c)`;
   `SampleRoutePerMin`/`SampleUSDPerMin` config (default 0).
10. `handler.go` — compute `estUSD` at the sample call site; record actual spend
    after `driftSample`.
11. `obs/obs.go` — `QuotaDenied` (label mode), `SampleSpendUSD`, `SampleDenied`.
12. `agentcache.yaml` — document `auth.quota.*` + `learning.sample_*` (defaults
    off/unlimited; distributed quota needs `storage.redis.distributed`).
13. `auth/quota_test.go` — token-bucket smoothing (no 2× burst); reaper evicts idle
    tenants (map shrinks); `Close` stops the goroutine; interface conformance;
    RedisLimiter fail-open.

**New contracts.** `auth.Limiter`; `NewQuotaLimiterWithReaper`/`Close`;
`auth.RedisLimiter`/`NewRedisLimiter`; `auth.PassthroughAuthWithQuota`;
`Handler.SetAuth(a, auth.Limiter)` (widened param, R8); `Engine.ShouldSampleLive(
route, estUSD)` (**caller update at `handler.go:275`**)/`RecordSampleSpend`/
`SetSamplingCost`; `shadow.CostEstimator`.

**New config.** `auth.quota.{window=1m, idle_ttl=10m, distributed=false,
passthrough_per_min=0}`; `learning.sample_route_per_min=0`, `learning.sample_usd_per_min=0`.

**Tests.** token-bucket smoothing; reaper eviction (test hook) + `Close` no-leak
under -race; interface conformance; RedisLimiter cluster-correct over miniredis +
fail-open; passthrough quota 429; governor route cap + USD ceiling;
**tenant isolation** (Redis quota keys tenant-first; A's exhaustion never 429s B);
default-off proof.

**Risks (6).** Token-bucket breaks the old test → rewrite it same PR. Widening
`SetAuth` breaks an untyped nil caller → none exist; compile assertion + e2e. Reaper
leak → only the reaper variant starts a goroutine, exposes `Close`. Redis adds a
hop → 250ms ctx + fail-open. `SavedUSD==0` for unknown models → still charge the
route token bucket (model-agnostic). Redis key churn → `EXPIRE` self-expires keys.

**Single-binary tension.** Low — in-process limiter/governor are pure-Go; Redis
limiter reuses go-redis only under the existing distributed opt-in.

**Additional DoD.** Token bucket with bounded reaped map + `Close`; `auth.Limiter`
satisfied by both impls; passthrough quota configurable (default unlimited); live
sampling gated by route + USD ceilings (defaults unlimited → identical to today);
new metrics wired; isolation regression green.

---

### M21 — Benchmark credibility  ·  P2 · effort L · deps: **M14 (embedder)** · last on critical path

**Objective.** Make the numbers defensible: replace token-shuffle "paraphrases"
with a real reworded-prompt workload (labeled ground truth, only a genuine embedder
passes it); wire one external baseline (LiteLLM/GPTCache) behind the Runner seam;
report Wilson 95% CIs on live FP; add a cross-family judge + a human-gold path; and
reframe the reports so the headline is presented as a repeat-ratio ceiling, not a
field estimate. Per R4, `GenReworded` is a DIAGNOSTIC on the bag build and MEASURED
only under `-tags onnx`/remote.

**Current state.** Headline ~87% = `1 − 1/repeats`; synthetic `variant()`
(`workload.go:71-84`) and live `surfaceVariant()` (`live.go:194-203`) only shuffle
order/case/space → cosine ~1.0 on the bag embedder (exact dupes in disguise); live
"0% FP" is N=12 (`max-judge` default 12) judged by Claude on those tautologies; no
external baseline despite `PLAN.md:371`; "4,000–20,000×" is memory-vs-network.

**Tasks.**
1. `internal/bench/testdata/reworded.json` (new) — human-labeled clusters
   (disjoint-vocabulary paraphrases) + shared-vocabulary hard negatives, with a
   `_provenance` field. The gold ground truth.
2. `internal/bench/reworded.go` (new) — `//go:embed` loader + `GenReworded(seed)`
   (canonical-first so it misses+stores; paraphrases hit IFF semantic; hard negatives
   get their own answer so a hit on them is a provable FP).
3. `runner.go` + build-tagged `embedder_default.go` (`!onnx` → bag,false) /
   `embedder_onnx.go` (`onnx` → real,true); the bool labels report rows DIAGNOSTIC/MEASURED.
4. `cmd/bench/main.go` — run `GenReworded`; `-require-semantic` flag; on the bag
   build **assert hit-rate < 0.10** (proves the workload is genuinely hard).
5. `internal/bench/external.go` (new) — `ExternalRunner` POSTs to an OpenAI-compatible
   URL and reads an **explicit hit header** (`x-litellm-cache-hit` / a GPTCache wrapper
   header); the external proxy points at the same fake upstream so FP scoring stays exact.
6. `run.go` — `RunWorkloadWithExternal(...)` (3-runner; nil-safe = `RunWorkload`).
7. `cmd/bench/main.go` — `-external-url`/`-external-name`; default run stays
   network-free; report renders the row or "not run".
8. `report.go` — render the external row; **always** append a "## What this benchmark
   does NOT prove" section (87.5% = `1−1/repeats` ceiling; bag build is a DIAGNOSTIC;
   FP exact only vs the fake upstream; baseline not run if absent); replace the
   misleading note at `report.go:88-90`.
9. `internal/bench/stats.go` (new) — `WilsonInterval(successes, n, z)`.
10. `live.go` — report Wilson CI on live FP (e.g. `0/12 → [0%, 24.7%]`); relabel the
    latency ratio "memory hit vs network round-trip."
11. `cmd/livebench/main.go` — raise `-max-judge` 12→60 (documented billable);
    `-workload {surface,reworded}`.
12. `live.go` — `NewGeminiJudge` (different family) + `NewReferenceAwareJudge`
    (3-way SAME/DIFFERENT/UNSURE); run both, count FP on primary, record agreement.
13. `internal/bench/gold.go` (new) — `LoadGold`/`ScoreGold` (human-labeled JSONL,
    Wilson CI); `-gold` flag → FP from human labels, zero live judge calls (the
    credible, non-tautological number).
14. `live.go` — render two judges + CI + gold; keys never logged (unchanged).
15–16. `bench/README.md` methodology + regenerate `bench/REPORT.md`/`LIVE_REPORT.md`;
    relabel README "~4,000–20,000×" and footnote the 87.5% ceiling + N=12 CI.
17. `credibility_test.go` — corpus loads; **bag fails to hit** (<0.10); reworded FP
    exact; Wilson table; external hit-header scoring; report-framing present;
    `(onnx)` reworded MEASURED — recalibrated against a real all-MiniLM-L6-v2 run
    (2026-06-02): recall ≥30% at the recall gate (materially beats the bag DIAGNOSTIC
    <10%), entity-swap hard negatives DO serve at that gate (the cosine-inseparability
    residual, 6/6), and only at the FP-free gate do they stop — where recall collapses
    to ≤10%. (The original "FP≤budget, hard negatives don't hit at one threshold" was
    an unvalidated assumption this build disproved; see bench/README.md §"Measured
    ONNX run".) **reworded tenant isolation**; determinism.

**New contracts.** `GenReworded`/`RewordedCorpus`/`LoadReworded`; `ExternalRunner`/
`NewExternal`; `RunWorkloadWithExternal`; `WilsonInterval`; `NewGeminiJudge`/
`NewReferenceAwareJudge`; `GoldLabel`/`LoadGold`/`ScoreGold`; build-tagged
`defaultBenchEmbedder() (Embedder, bool)`; `LiveResult.FPLo/FPHi/JudgeAgreement`,
`LiveOpts.Judge2`, `Meta.ExternalRan/EmbedderSemantic`.

**New config (flags).** `-require-semantic=false`, `-external-url=""`,
`-external-name=litellm`, `-workload=surface`, `-judge2=""`, `-gold=""`,
`-max-judge=60`.

**Risks (5).** Reworded looks like a regression on bag → DIAGNOSTIC asserting low
hit-rate; MEASURED only under onnx (R4). External baseline pulls a Python service →
opt-in `-external-url`, never linked, default network-free. Higher N → billable →
`-max-judge` cap + `-gold` needs zero judge calls; keys unlogged. Cross-family judge
disagrees → that's the point; report agreement + CI. Mislabeled hard negatives →
loader test asserts distinct intents; the onnx test asserts they DO hit at the recall
gate (the cosine-inseparability residual) and stop only at the FP-free gate where
recall collapses — a real embedder cannot separate entity swaps by cosine alone.

**Single-binary tension.** Real on two fronts, both out of the default build:
GenReworded MEASURED needs the real embedder (onnx tag); external baseline is an
external process behind `-external-url`. Default `go build ./...` stays pure-Go and
the default run produces a complete, honest report.

**Additional DoD.** `go test -race -tags onnx ./internal/bench/` passes MEASURED
reworded assertions; bag build is a DIAGNOSTIC proving no genuine-rewording hits;
external baseline wired (network-free default prints "not run"); every live FP
carries a Wilson CI; a cross-family judge + `-gold` path exist; reports reframed
(repeat ceiling, memory-vs-network, "does NOT prove" section); isolation +
determinism green.

---

## 6. M22 — Program backstops (the gaps the workstreams missed)  ·  cross-cutting

These ten items are not owned by any single milestone but are load-bearing. Treat
M22 as a standing checklist woven through P0–P2; the per-task "attach to" notes when
each must land.

1. **CI / release pipeline (no CI exists today).** Add a GitHub Actions matrix that
   runs the DoD gate for the **default** build *and* each tagged build (`onnx`,
   `otel`, `gemini_cachedcontent`), plus a **deps-purity job** asserting the default
   `go list -deps ./...` contains no `onnxruntime` / `go.opentelemetry.io` path.
   *Without this, a stray import silently breaks the single-binary headline.*
   **Attach to:** M11 (first), enforced from then on; gates M14/M19/M16 tags.
2. **Cache on-disk format migration / versioning.** Encryption (M18), the
   `acmode:state` key (M17), and any `CanonicalResponse` schema change (M15
   StopReason handling, redaction) can make old bbolt entries undecodable. Add a
   **1-byte format/version prefix** to persisted values (mirrors the existing 8-byte
   TTL header) and document "enabling encryption / bumping format invalidates the DB;
   point at a fresh path." **Attach to:** M15/M18.
3. **Load / soak testing.** M11's semaphore + graceful drain and M20's reaped bucket
   have no concurrency/soak harness proving the reaper doesn't leak, that shutdown
   drains in-flight **SSE** streams, and the semaphore degrades correctly under
   overload. Add a focused load/soak test (or extend `cmd/bench`). **Attach to:** M11/M20.
4. **Operational runbook (`OPERATIONS.md`).** No workstream produces ops docs for the
   two most foot-gun-prone operations: **enabling encryption** (key rotation, fresh-DB
   requirement) and the **graceful semantic promotion procedure** (shadow → accumulate
   evidence → check learned threshold + match-rate → promote → watch drift), plus
   distributed bring-up, TLS/mTLS cert setup, and purge API usage. **Attach to:** M18 (+ references M14/M17/M21).
5. **Config schema versioning + strict unknown-key rejection.** Every workstream
   appends config keys; YAML silently ignores unknowns today, so a fat-fingered
   *security* key silently leaves a feature OFF — a dangerous failure mode. Add a
   top-level `schema_version` and `yaml.KnownFields(true)` validation. **Attach to:**
   M13 (so the self-check + strict parsing land together).
6. **The semantic-promotion gate as CODE, not just docs.** M14 mentions the warning,
   but the actual guarded promotion path spans embedder+control-plane+shadow. Spec an
   explicit gate that **refuses live semantic** when (a) the embedder is the bag
   baseline or (b) the route's learned threshold has insufficient support — fail
   toward shadow. (`main.go:142` only wires `SetThresholdFunc` when
   `threshold==learned`.) **Attach to:** M14 + M17.
7. **Pattern 5 (tool-selection live) has NO test file.** `shadow` has
   `pattern4_test.go`/`pattern6_test.go` but no `pattern5_test.go`, yet Pattern 5
   ships **live** (`main.go:142-146`, PLAN §10) and serves a tool *decision*. Backfill
   wrong-tool-below-threshold-never-served + drift-auto-demote tests for Pattern 5 —
   the riskiest, least-tested lane. **Attach to:** M15 (correctness phase).
8. **Vector-index scalability ceiling.** `store.NewBrute` is brute-force (fine
   <10k vectors per PLAN §8); a real embedder (M14) makes semantic actually usable,
   driving corpus growth → an unbounded brute index is a latency + memory DoS. Add a
   **per-namespace vector cap + LRU eviction** (cheap); note HNSW as a follow-on.
   **Attach to:** M14.
9. **Embedder/index dimension mismatch on distributed hydration.** M14 validates
   `dim==index dim` for one instance, but `RedisVectorReplicator.Hydrate`
   (`distributed.go:244`) would let a peer running a different embedder/dim hydrate
   wrong-dimension vectors into the brute index, silently corrupting cosine. Persist
   the **embedder identity + dim** in the vec namespace metadata and **refuse to
   hydrate mismatched-dim vectors** (fail toward empty namespace). **Attach to:** M14.
10. **Redaction/encryption interaction with the live drift sample.** `handler.go:418`
    `driftSample` re-fetches upstream and compares served-vs-real. If redaction (M18)
    rewrites the canonical request/response, the `CanonicalComparator` compares
    redacted-vs-real and mis-scores divergence — biasing the FP-rate measurement (the
    product's central safety claim). Ensure redaction is applied **consistently on both
    sides** of any shadow/drift comparison. **Attach to:** M18.

**M22 DoD.** CI matrix + deps-purity job green; persisted values carry a format byte;
a soak test proves no reaper leak and SSE drains on shutdown; `OPERATIONS.md` covers
encryption + semantic promotion + distributed + TLS + purge; config rejects unknown
keys; the semantic-promotion gate refuses live-on-bag and live-on-insufficient-support
in code; `pattern5_test.go` exists; per-namespace vector cap + LRU; distributed
hydration refuses mismatched-dim vectors; drift comparison is redaction-consistent.

---

## 7. Whole-program acceptance gate

The program is "done" when, in addition to every milestone's DoD:

- **The headline claim is true.** With `embedder.provider=remote` (or `-tags onnx`),
  the semantic lane matches genuine paraphrases and the negation guard / threshold
  learner keep FP under budget; `bench` MEASURED rows (R4) show real paraphrase recall
  with a Wilson-bounded FP, and a cross-family/gold FP number corroborates it.
- **The binary is production-survivable.** Graceful shutdown drains SSE, server
  timeouts + body cap + overload protection are in place, `/readyz` reflects
  dependencies, and a soak test passes.
- **It is safe to cache aggressively.** The validity gate blocks poisoning; the
  control plane is durable + cluster-global so demotions/kill-switches persist; live
  shadow sampling is cost-bounded.
- **It is enterprise-deployable.** Optional encryption-at-rest, PII redaction,
  tenant-scoped purge (right-to-be-forgotten), in-binary TLS/mTLS, request
  correlation, OTel tracing, and a control-plane audit log — all default-off,
  isolation-preserving.
- **The docs match the code.** No README/CLAUDE/ARCHITECTURE/CODE_FLOW sentence or
  config key describes behavior the binary doesn't perform; roadmap items are labeled.
- **The single static binary is intact.** Default `go build ./...` is pure-Go,
  cgo-free, dependency-free; CI's deps-purity job proves no `onnxruntime`/otel leak.
- **Tenant isolation is provably preserved** across every new surface (purge,
  control-plane persistence, quota keys, redaction, bench workloads, distributed
  hydration), each with a green isolation regression.

---

## 8. Suggested PR sequence (one milestone ≈ one or two PRs)

```
PR1   M11 http-hardening        + M22.1 (CI matrix + deps-purity), M22.3 (soak skeleton)
PR2   M12 adaptive-ttl
PR3   M13 docs-deadcode         + M22.5 (config schema_version + strict keys)
PR4   M14 embedder              + M22.6 (promotion gate), M22.8 (vector cap), M22.9 (dist dim guard)
PR5   M15 cache-correctness     + M22.2 (cache format byte), M22.7 (pattern5 tests)
PR6   M16 prefix
PR7   M17 control-plane
PR8   M18 security              + M22.2 (format byte for encryption), M22.4 (OPERATIONS.md), M22.10 (redaction/drift)
PR9   M19 observability
PR10  M20 quota-abuse           + M22.3 (limiter soak)
PR11  M21 benchmark
```

Each PR is independently shippable, default-off, and leaves `go test -race ./...`
green. Land P0 (PR1–3) before P1; land M14 before M21.

---

*Cache aggressively. Stay correct. Prove it. — now with the embedder, the armor,
and the honesty to back all three.*
