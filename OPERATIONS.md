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

## 5. Distributed bring-up (M9 / M15 / M17)

1. Stand up Redis; set `storage.redis.addr` and `storage.redis.distributed: true`.
2. Optionally harden it: `storage.redis.{password,tls}` (§4).
3. For a durable, cluster-global control plane add `control_plane.durable: true`
   (drift demotions / dashboard kill-switches persist and propagate). Propagation is
   best-effort eventual consistency — durable state is authoritative on restart; a
   drift demote converges (all nodes demote to the same value); a concurrent
   *conflicting* operator write to one route may need the next write or a restart to
   fully converge.
4. `/readyz` PINGs Redis in distributed mode; gate your load balancer on it.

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
