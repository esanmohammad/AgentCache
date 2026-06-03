# OPERATIONS.md

Operator runbook for the foot-gun-prone AgentCache features. Every feature here is
**default-off**; this document is what you read before turning one on. See
[CLAUDE.md](./CLAUDE.md) for the invariants and [configs/agentcache.yaml](./configs/agentcache.yaml)
for every knob.

---

## 1. Encryption-at-rest (M18)

AES-256-GCM seals **values** in the durable tier (bbolt or shared Redis). L1 (RAM)
stays plaintext; keys stay plaintext (they are SHA-256 digests — sealing them would
break purge prefixes and determinism).

**Enabling invalidates an existing plaintext DB.** A value sealed under a key cannot
be opened by a binary that wasn't given that key — and a *plaintext* value written
before encryption was enabled is also undecryptable. AgentCache treats every
undecryptable value as a **clean miss** (it self-heals: the entry is re-fetched
upstream and re-stored sealed), so nothing crashes — but on first enable the cache
is effectively cold.

Procedure:
1. Generate a 32-byte key: `openssl rand -hex 32` (64 hex chars) or `-base64 32`.
2. Put it in `security.encryption.key` **or** a `key_file` (exactly one). The key is
   never logged.
3. Point `storage.l2.path` at a **fresh** file (or accept a cold cache on the old one).
4. Boot. The log shows `encryption-at-rest enabled`.

**Key rotation** = re-key. There is no envelope/multi-key support: change the key →
all existing sealed values become clean misses and re-populate under the new key.
Rotate during a low-traffic window and expect a cold cache afterward. Losing the key
is safe (misses only), never a crash.

Distributed note: vectors replicated via the bus are **not** value-encrypted (they
are embeddings, not transcripts); only the KV (response bodies, control-plane state,
proxy-key records) is sealed.

---

## 2. PII redaction (M18)

Scrubs PII at the Store boundary: the request is scrubbed **before keying** and the
response is stored as a **scrubbed copy**. The client still gets the true upstream
bytes on a miss; **a cache HIT serves the scrubbed copy** (placeholders, not the
original caller's values).

It is **lossy and changes the keyspace**: two requests differing only in PII collide
to one cache entry. That is the point (PII-insensitive caching) but means a served
hit will contain `[REDACTED]` where a caller's email/phone/etc. would have been.
Turn it on only when that tradeoff is acceptable. It is deterministic, so the cache
key stays stable.

Enable `security.redaction.enabled` and pick the built-in classes
(`emails`/`phones`/`credit_cards`/`ips`) plus any custom `patterns` (Go regexes,
validated at boot). Redaction is applied consistently to both sides of every
shadow/drift comparison, so it does not bias the FP-rate measurement.

---

## 3. Tenant-scoped purge & the admin API (M18)

Mounted at `/admin` **only** when `admin.enabled && admin.token != ""` (fail closed).
Auth: `Authorization: Bearer <token>`, `X-Dashboard-Token`, or `?token=`
(constant-time compare).

```
POST   /admin/purge   {"tenant":"acme"}                                  # whole tenant
POST   /admin/purge   {"tenant":"acme","provider":"anthropic","model":"m"} # one route
POST   /admin/purge   {"key":"acme:tool:anthropic:m:<hash>"}             # one exact key
POST   /admin/keys    {"key":"pxk-1","tenant":"acme","upstream_key":"sk-…","quota_per_min":600}
DELETE /admin/keys    {"key":"pxk-1"}
```

Purge **never crosses tenants**: it scans the tenant-first per-lane prefixes and
deletes a key only when the parsed tenant exactly matches. In distributed mode each
delete broadcasts an invalidation so peers evict their L1 too. Purge requires a
Scanner-capable durable tier (bbolt or Redis); it returns `{"purged":N}`. Set
`admin.purge: true` to enable the purge routes; key mint/revoke needs
`auth.mode: proxy_keys`.

---

## 4. In-binary TLS / mTLS (M18)

`server.tls.enabled` serves HTTPS from `cert_file`/`key_file`. A non-empty
`client_ca_file` additionally turns on **mTLS** (`RequireAndVerifyClientCert`): only
clients presenting a certificate signed by that CA may connect. The CA file is read
at boot (a bad file fails fast). Plain HTTP is the default when `tls.enabled` is
false. TLS 1.2 is the floor.

Redis TLS+AUTH: set `storage.redis.{password,tls,db}` (only meaningful in the
distributed branch). The password is never logged.

---

## 5. Distributed bring-up (M9 / M15 / M17 / M24)

1. Stand up Redis; set `storage.redis.addr` and `storage.redis.distributed: true`.
2. Optionally harden it: `storage.redis.{password,tls}` (§4).
3. For a durable, cluster-global control plane add `control_plane.durable: true`
   (drift demotions / dashboard kill-switches persist and propagate). M24 makes it
   converge via a per-route logical version (an LWW-register CRDT): each route is
   persisted under its own versioned key (`acmode:r:` / `acmode:d:`) and a write is
   applied only if its `(version, node-id)` supersedes what is stored — atomically on
   shared Redis (`SetIfNewer`). A late-arriving older delta is dropped, and same-route
   writes converge to the greatest version on every node. This is strong eventual
   consistency, **not linearizable consensus**: two *truly-concurrent conflicting*
   operator writes to one route resolve by last-writer-wins (the lower version is
   discarded), not merged — durable state is still authoritative on restart.
   - **To reset modes to the config file**, point at a fresh bbolt path or clear the
     `acmode:r:` / `acmode:d:` keys in Redis (the persisted state, not the config, is
     authoritative while it exists). M24 changed the on-disk scheme from the old
     single `acmode:state` snapshot to per-route keys; an in-place upgrade does NOT
     migrate the old key, so durable mode state re-seeds from config on the first M24
     boot — re-apply any runtime demotion/kill-switch via the dashboard.
4. `/readyz` PINGs Redis in distributed mode; gate your load balancer on it.

---

## 5b. Gemini explicit cachedContent (M23, default off)

The prefix lane can create a Gemini **explicit** `cachedContents` resource for a
stable system-instruction + tools prefix and reference it on later requests
(stripping system+tools from the outbound body), saving repeated input tokens.

1. It is **billable** (Gemini charges for cached-content storage) and makes outbound
   API calls, so it is OFF by default. Enable with `routes.prefix.gemini_explicit_cache:
   true` **and** `routes.prefix.mode: live`. Tune `routes.prefix.gemini_cache_ttl`.
2. Creation is asynchronous and **fail-open**: a request proceeds normally until a
   resource is ready; a create/reference failure just forgoes the optimization. A
   server-side resource drop self-heals (the next request recreates it).
3. Isolation: each resource is created with the **caller's own** upstream credential
   and tracked tenant-first, so it is never referenced for another tenant. The
   credential is never logged.
4. The lane never serves from cache and never changes the cache key. Validate the
   exact cachedContents field semantics against the live Gemini API on first use.

---

## 6. Graceful semantic promotion (shadow → live)

The semantic lane ships in **shadow** and on the lexical bag baseline is refused at
serve time even if a mode flip says live (the bag-baseline serve veto). To promote
*safely* once a real embedder is built (`-tags onnx` / a remote backend):

1. Run in `shadow` and accumulate evidence (the shadow sampler records
   served-vs-real divergence per route).
2. Check the learned threshold has `min_support` samples and the live match-rate
   clears `drift_bar`.
3. Flip the route to `live` (dashboard or config). Drift auto-demote will return it
   to shadow if the live match-rate later falls below `drift_bar`.
4. Watch `fp_rate` and `shadow_divergence_total`.

Never promote semantic to live on the bag baseline (paraphrases miss; a one-token
negation can false-hit). `allow_bag_live: true` overrides the guard — don't, except
for experiments.

Even a **real** embedder is not a license to skip shadow. The measured ONNX run
(2026-06-02, `bench/README.md` §"Measured ONNX run") found that cosine alone cannot
separate **entity-swap near-duplicates**: "What is the capital of Germany?" scores a
*higher* cosine against a cached "…France?" than a genuine reword does. No fixed
threshold gives recall without serving those FPs — which is the whole point of the
shadow sampler + threshold learner + drift auto-demote. Prove the live match-rate in
shadow per route before promoting, and keep drift demote armed.

### 6b. Automatic promotion (`learning.enable_promotion`, default off)

Step 3 above can be automated: set `learning.enable_promotion: true` and the
controller flips a shadow route to **live** by itself once it has earned it — the
symmetric half of drift auto-demote, and the highest-consequence automated action in
the system (a wrong promotion serves a stale/wrong answer), so it is **strictly
opt-in**. The promotion gate is deliberately conservative:

- Promotes a `(provider, model, tenant)` route only when **every** well-observed
  model under it (≥ `min_promote_support` shadow samples, default 100) has a shadow
  match-rate ≥ `promote_bar` (default 0.99) **and** a learned threshold **and** is
  safe to serve live **and** can be re-checked once live. A single well-observed model
  below the bar disqualifies the whole route (cache modes have no per-model axis, so
  promoting would serve the bad sibling too). Under-observed models are ignored and
  caught by drift after they start serving.
- Because the signal is the whitespace-tolerant **exact-text** match-rate, only
  **deterministic** routes (tool-selection, structured/low-temp outputs) ever reach
  0.99 — free-form chat never auto-promotes, by design.
- **Never** promotes on the bag baseline (the promotability guard consults the lane's
  own `CanServeLive`), and never enables at all unless `promote_bar > drift_bar` (the
  anti-flap dead-band) and `live_sample_rate > 0` (so a promoted route can be watched).
- **No flapping:** an auto-demote is a *sticky* safety trip — an auto-demoted route
  **never auto-re-promotes**; a human must re-promote it (dashboard/config), which
  re-arms detection.
- Audited: every auto-promotion emits a `mode_change` audit event (actor
  `promotion-controller`, shadow→live) and a loud log line; demotions are likewise
  attributed to `drift-detector`. Watch both alongside `fp_rate`.

Leave it off unless you are running a real embedder and want hands-off operation;
manual promotion (§6) gives you a human in the loop.

---

## 7. Remote embedder backend (`provider: remote`, on-when-configured)

A pure-Go alternative to the `-tags onnx` rebuild: it calls an **OpenAI-compatible
`POST /v1/embeddings`** endpoint over HTTP, so a real sentence embedder drops in
with config alone (no cgo, no model file). It is **billable and makes a network
call per embed**, so it is never the default.

Set `embedder.provider: remote` plus:
- **`endpoint`** — the `/v1/embeddings` URL (required).
- **`dim`** — the model's exact output dimensionality (required). A per-call size
  mismatch fails loud rather than silently feeding the vector index wrong-length
  vectors. (OpenAI `text-embedding-3-small` = 1536; Ollama `nomic-embed-text` = 768,
  `mxbai-embed-large` = 1024, `all-minilm` = 384.)
- **`api_key_env`** — the env var holding the API key. The key is read once at boot,
  **never logged and never placed in an error** (it only rides the `Authorization`
  header). Leave empty for a keyless local server. If set but the variable is empty,
  boot **fails loud** (so you don't silently 401 every embed).
- **`timeout`** — per-embed HTTP timeout (default 10s).

Works with any service speaking that wire:
- **OpenAI**: `endpoint: https://api.openai.com/v1/embeddings`, `model:
  text-embedding-3-small`, `dim: 1536`, `api_key_env: OPENAI_API_KEY`.
- **Ollama** (local, free, private): run `ollama pull nomic-embed-text`, then
  `endpoint: http://localhost:11434/v1/embeddings`, `model: nomic-embed-text`,
  `dim: 768`, no `api_key_env`. Ollama serves the OpenAI-compatible route, so no
  special handling is needed.
- **vLLM / Hugging Face text-embeddings-inference**: same shape; point `endpoint` at
  the server.

`remote` is a **real** semantic embedder (it bypasses the bag-live veto), so the
semantic lane *can* be promoted to live with it — but the §6 rule still holds: the
entity-swap residual is the embedder's, not the cache's, so prove the route in
shadow first. **Fail-open:** a network/timeout/non-200 error degrades the lane to
forwarding (a Lookup error is a miss; a Store error is logged and the response is
still returned) — it never 5xxs the client or serves a stale answer. **Drift on a
silent server-side model swap:** if the endpoint's model changes mid-run, stored
vectors and new query vectors land in different spaces (degraded recall, never an
isolation breach — keys are body hashes, independent of the embedding); a TTL cycle
refreshes the corpus, or purge the namespace to force it.

---

## 8. Second-stage serve verifier (`routes.semantic.serve_verifier`, default off)

The measured ONNX run (§6) proved cosine **cannot** separate entity-swap
near-duplicates: "capital of Germany?" scores a *higher* cosine against a cached
"...France?" than a genuine reword does, so a cosine-gated lane cannot serve live
without false positives. The serve verifier is the fix — and it is what makes the
semantic lane **safe to promote to live**.

On a would-be **live** hit that already cleared the cosine threshold, an LLM judge
reads the NEW request and the CACHED ANSWER and decides whether that answer actually
applies. It is a **veto**: a "no", an unparseable verdict, or any error turns the hit
into a **miss** (the request forwards). Because it can only ever forward, it can
**prevent** a false positive but never **cause** one — fail-toward-forwarding holds
even if the judge is wrong or down. It runs only on live serves (never in shadow), so
shadow keeps measuring raw cosine and the judge cost is bounded to hits.

Enabling it does **not** by itself make the lane serve: the route is still whatever
mode you set (shadow by default), and the bag-baseline serve veto still refuses live
serving on the lexical embedder. The verifier makes a live serve *safe* once you
promote — it is not a promotion. Use a real embedder (`onnx`/`remote`), shadow-prove
the route (§6), then flip it to live with the verifier on.

Enable with `routes.semantic.serve_verifier.enabled: true` plus:
- **`endpoint`** — an OpenAI-compatible `/v1/chat/completions` URL.
- **`model`** — a small instruct model is enough; a stronger model improves *recall*
  (it never affects safety — a weaker judge just vetoes more genuine paraphrases,
  which only forwards). Reasoning models work (the `<think>…</think>` preamble is
  stripped) but are slower; prefer a non-reasoning model for low latency.
- **`api_key_env`** — env var with the key (never logged; only on the Authorization
  header; redirects refused). Empty for a local server.
- **`timeout`** — per-verdict timeout (default 5s); on timeout the serve is vetoed.

**Local Ollama recipe** (free, private, no key): `ollama pull gemma3:4b`, then
`endpoint: http://localhost:11434/v1/chat/completions`, `model: gemma3:4b`. Verified
against real Ollama: it vetoes the France/Germany and email/phone entity swaps while
serving genuine disjoint-vocab rewordings (`internal/verify` `TestLLMJudgeOllamaReal`,
run with `AC_OLLAMA_VERIFY=1`).

**The tradeoff — read this before enabling.** The verifier adds **one LLM call per
served hit**, so a hit is no longer microseconds; it is judge latency (~0.1–2s
depending on model/host). That is still far cheaper than the full upstream generation
it replaces (a small/local judge vs. a large remote model) and spends **zero**
generation tokens — but it does erode the raw latency win, and a cloud judge is
billable per hit. The reason to pay it is correctness: it is the only thing that lets
the high-value semantic lane serve live without the entity-swap FP class. Pair it with
shadow-proving (§6) and keep drift demote armed.
