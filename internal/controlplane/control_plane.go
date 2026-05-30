// Package controlplane makes the in-process cache.Modes registry durable and
// cluster-global (M17), and converges it without a consensus protocol (M24). It
// implements cache.ControlPlane over a store.KV (for restart durability) and an
// optional store.Bus (for cross-instance propagation):
//
//   - Apply persists the SINGLE changed route under its own versioned key and
//     broadcasts the delta to peers. Best-effort: a backend error is logged, never
//     surfaced to the caller (the in-memory mutation has already happened).
//   - Load scans the per-route keys for boot-time Hydrate.
//   - Listen subscribes to peers' deltas and replays them via Modes.ApplyRemote
//     (local-only — never re-broadcast, so deltas cannot loop).
//
// It is default-off: only constructed when control_plane.durable is set. The
// cross-instance leg additionally needs storage.redis.distributed (a non-nil bus);
// durable-only on bbolt gives restart durability with no broadcast.
//
// Isolation: each route is persisted under a key that length-prefixes its
// (path, provider, tenant) triple, and the stored payload re-carries the triple, so
// a replayed event lands on the exact route the resolver consults — one tenant's
// override can never land on another's route.
//
// # Consistency model (M24 — read before relying on it)
//
// The registry is an LWW-register CRDT: every ModeEvent carries a logical version
// (a Lamport counter + the originating node id, see cache.EventVersion), and BOTH
// the in-memory apply (cache.Modes.ApplyRemote) and the durable write are
// version-gated, so:
//
//   - A late-arriving OLDER delta is dropped, in memory and durably. The M17 bug —
//     "a late delta with an older value can win until the next write/restart" — is
//     fixed: deltas no longer apply in receive order.
//   - Each Apply persists only the ONE route it changed (a per-route key), never a
//     whole-registry snapshot. The M17 bug — "node B's blind full-snapshot overwrite
//     drops node A's just-made override" — is fixed structurally: B never writes A's
//     route key.
//   - Same-route writes converge to the greatest (Ver, Origin). On a shared Redis
//     tier that implements store.VersionedKV the compare-and-write is one atomic
//     EVAL, so two instances racing on one route cannot leave the lower version
//     durable. On a tier without it (a single-process bbolt, or an encrypted tier
//     that hides the version header) the durable write degrades to a process-local
//     read-compare-write under cp.mu — correct for a lone writer, best-effort across
//     processes (the in-memory broadcast still converges, and the next write to that
//     route reconciles the durable value).
//
// What this is NOT: a replicated state machine / linearizable consensus (Raft).
// Truly-concurrent conflicting writes to one route are RESOLVED (last-writer-wins by
// version), not merged or totally-ordered — the lower-versioned write is discarded
// by design. That is strong eventual consistency, sufficient for the actual control
// signals here (drift auto-demote converges idempotently; a human kill-switch is the
// last writer). A full consensus layer remains out of scope.
package controlplane

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"sync"

	"agentcache/internal/cache"
	"agentcache/internal/store"
)

// Per-route key namespaces. Route overrides (OpSet/OpUnset) share one key per
// (path, provider, tenant); path defaults (OpSetDefault) get their own namespace so
// a default and a same-path override keep independent versions. Both carry no
// user-supplied bytes beyond the length-prefixed route triple, so they cannot
// collide across tenants.
const (
	routeKeyPrefix   = "acmode:r:"
	defaultKeyPrefix = "acmode:d:"
)

// ModeControlPlane implements cache.ControlPlane.
type ModeControlPlane struct {
	kv    store.KV     // durable store (RAW shared Redis in distributed mode, RAW bbolt otherwise — not the encrypted/tiered cache wrapper; mode flags are not user data)
	bus   store.Bus    // broadcast bus; nil = durable-only (no cross-instance propagation)
	modes *cache.Modes // target of replayed remote deltas (Listen)
	log   *slog.Logger
	mu    sync.Mutex // serializes the read-compare-write fallback when the tier is not a store.VersionedKV
}

// New builds a control plane over kv (required) and bus (optional; nil = no
// broadcast). modes is the registry it replays remote deltas onto in Listen. log
// must be non-nil. kv should be the RAW durable backend (so an atomic VersionedKV
// CAS is reachable and the version header is not hidden by encryption).
func New(kv store.KV, bus store.Bus, modes *cache.Modes, log *slog.Logger) *ModeControlPlane {
	return &ModeControlPlane{kv: kv, bus: bus, modes: modes, log: log}
}

var _ cache.ControlPlane = (*ModeControlPlane)(nil)

// Apply persists the single changed route (version-gated) and broadcasts the delta.
// Best-effort: neither step blocks or fails the caller — the in-memory mutation in
// Modes has already happened, and durability/propagation degrading must not break
// serving.
func (cp *ModeControlPlane) Apply(ev cache.ModeEvent) {
	cp.persistEvent(ev)
	cp.broadcast(ev)
}

// persistEvent writes ev's route under its versioned key, keeping the write only if
// ev's (Ver, Origin) supersedes whatever is stored. An unset is persisted as a
// versioned tombstone under the SAME route key as the set it removes, so a delete
// with a higher version cannot be resurrected by a lower-versioned set.
func (cp *ModeControlPlane) persistEvent(ev cache.ModeEvent) {
	key := routeStateKey(ev)
	if key == "" {
		return // unknown op: the in-memory registry already rejected it; nothing to persist
	}
	header := versionHeader(ev.Ver, ev.Origin)
	payload, err := json.Marshal(ev)
	if err != nil {
		cp.log.Warn("control-plane: marshal event failed (state not persisted)", "err", err)
		return
	}
	// Value = "<header>\n<payload>": the header is the sortable version the
	// VersionedKV CAS compares without parsing JSON; the payload is the full event.
	val := make([]byte, 0, len(header)+1+len(payload))
	val = append(val, header...)
	val = append(val, '\n')
	val = append(val, payload...)
	if err := cp.versionedPut(key, header, val); err != nil {
		cp.log.Warn("control-plane: persist failed (in-memory change kept)", "err", err)
	}
}

// versionedPut writes val under key iff header sorts strictly after the stored
// header. It uses an atomic VersionedKV CAS when the tier provides one; otherwise it
// falls back to a read-compare-write serialized by cp.mu (correct for a single
// durable writer; best-effort across processes — see the package consistency note).
// ttl 0 = never expires: control-plane state must outlive any cache entry.
func (cp *ModeControlPlane) versionedPut(key, header string, val []byte) error {
	if vkv, ok := cp.kv.(store.VersionedKV); ok {
		_, err := vkv.SetIfNewer(context.Background(), key, header, val, 0)
		return err
	}
	cp.mu.Lock()
	defer cp.mu.Unlock()
	cur, ok, err := cp.kv.Get(context.Background(), key)
	if err != nil {
		return err
	}
	if ok {
		if i := bytes.IndexByte(cur, '\n'); i >= 0 && string(cur[:i]) >= header {
			return nil // stored version is newer-or-equal: keep it
		}
	}
	return cp.kv.Set(context.Background(), key, val, 0)
}

// broadcast publishes the single delta to peers. No-op without a bus.
func (cp *ModeControlPlane) broadcast(ev cache.ModeEvent) {
	if cp.bus == nil {
		return
	}
	msg, err := json.Marshal(ev)
	if err != nil {
		cp.log.Warn("control-plane: marshal delta failed (not broadcast)", "err", err)
		return
	}
	if err := cp.bus.Publish(context.Background(), store.ModesChannel, string(msg)); err != nil {
		cp.log.Warn("control-plane: broadcast failed (peers will reconcile on their next restart)", "err", err)
	}
}

// Load scans the per-route keys and decodes each into a replayable, versioned event.
// A fresh deployment (no keys) is (nil, nil). A per-key Get/decode error is logged
// and skipped (one corrupt key self-heals on its next write; it must not lose every
// other override). A backend that cannot Scan, or a Scan error, is returned so
// Hydrate can fall back to config defaults. Replay order does not matter — every
// event is version-gated on apply.
func (cp *ModeControlPlane) Load() ([]cache.ModeEvent, error) {
	sc, ok := cp.kv.(store.Scanner)
	if !ok {
		return nil, fmt.Errorf("control-plane: durable store does not support Scan; cannot hydrate")
	}
	ctx := context.Background()
	var events []cache.ModeEvent
	collect := func(key string) error {
		blob, ok, err := cp.kv.Get(ctx, key)
		if err != nil {
			cp.log.Warn("control-plane: hydrate skip (get failed)", "key", key, "err", err)
			return nil
		}
		if !ok || len(blob) == 0 {
			return nil
		}
		ev, err := decodeValue(blob)
		if err != nil {
			cp.log.Warn("control-plane: hydrate skip (decode failed)", "key", key, "err", err)
			return nil
		}
		events = append(events, ev)
		return nil
	}
	for _, prefix := range []string{routeKeyPrefix, defaultKeyPrefix} {
		if err := sc.Scan(ctx, prefix, collect); err != nil {
			return nil, fmt.Errorf("control-plane: scan %q: %w", prefix, err)
		}
	}
	return events, nil
}

// Listen subscribes to peers' mode deltas and replays each onto the local registry
// via ApplyRemote (local-only — never re-persisted or re-broadcast, and
// version-gated so a stale delta is dropped, so a received delta cannot loop or
// regress a route). No-op without a bus. The subscription lives until ctx is
// cancelled (the shared distributed context, cancelled first on shutdown).
func (cp *ModeControlPlane) Listen(ctx context.Context) error {
	if cp.bus == nil {
		return nil
	}
	return cp.bus.Subscribe(ctx, store.ModesChannel, func(message string) {
		var ev cache.ModeEvent
		if err := json.Unmarshal([]byte(message), &ev); err != nil {
			cp.log.Warn("control-plane: dropping malformed mode delta", "err", err)
			return
		}
		cp.modes.ApplyRemote(ev)
	})
}

// routeStateKey returns the durable key for ev's route, or "" for an unknown op.
// OpSet and OpUnset map to the SAME key (an unset tombstones the set it removes).
func routeStateKey(ev cache.ModeEvent) string {
	switch ev.Op {
	case cache.OpSet, cache.OpUnset:
		return routeKeyPrefix + routeField(string(ev.Path), ev.Provider, ev.Tenant)
	case cache.OpSetDefault:
		return defaultKeyPrefix + routeField(string(ev.Path))
	default:
		return ""
	}
}

// routeField length-prefixes each component so the concatenation is injective —
// ("a","bc") and ("ab","c") cannot collide — preserving route (and thus tenant)
// distinctness in the key, mirroring the keying discipline used elsewhere.
func routeField(parts ...string) string {
	var b strings.Builder
	for _, p := range parts {
		b.WriteString(strconv.Itoa(len(p)))
		b.WriteByte(':')
		b.WriteString(p)
	}
	return b.String()
}

// versionHeader renders (ver, origin) as a lexically-sortable byte string: a
// fixed-width zero-padded counter so byte order == numeric order, then the origin
// as the tiebreak. Matches cache.EventVersion.Supersedes ordering.
func versionHeader(ver uint64, origin string) string {
	return fmt.Sprintf("%020d:%s", ver, origin)
}

// decodeValue parses a "<header>\n<payload>" value into its ModeEvent payload.
func decodeValue(b []byte) (cache.ModeEvent, error) {
	i := bytes.IndexByte(b, '\n')
	if i < 0 {
		return cache.ModeEvent{}, fmt.Errorf("control-plane: value missing version header")
	}
	var ev cache.ModeEvent
	if err := json.Unmarshal(b[i+1:], &ev); err != nil {
		return cache.ModeEvent{}, fmt.Errorf("control-plane: decode event payload: %w", err)
	}
	return ev, nil
}
