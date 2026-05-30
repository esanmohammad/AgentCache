// Package controlplane makes the in-process cache.Modes registry durable and
// cluster-global (M17). It implements cache.ControlPlane over a store.KV (for
// restart durability) and an optional store.Bus (for cross-instance propagation):
//
//   - Apply persists the WHOLE registry snapshot under a single isolation-safe key
//     and broadcasts the single changed delta to peers. Best-effort: a backend
//     error is logged, never surfaced to the caller (the in-memory mutation has
//     already happened).
//   - Load reads the persisted snapshot for boot-time Hydrate.
//   - Listen subscribes to peers' deltas and replays them via Modes.ApplyRemote
//     (local-only — never re-broadcast, so deltas cannot loop).
//
// It is default-off: only constructed when control_plane.durable is set. The
// cross-instance leg additionally needs storage.redis.distributed (a non-nil
// bus); durable-only on bbolt gives restart durability with no broadcast.
//
// Isolation: the persisted state is a single key (stateKey) holding no user bytes
// — each entry carries its (path, provider, tenant) triple as separate JSON
// fields, and ApplyRemote rebuilds the exact same routeKey, so one tenant's
// override never lands on another's route.
//
// # Consistency model (read before relying on it)
//
// DURABLE state is authoritative and correct on restart: persist() writes the
// WHOLE registry snapshot under cp.mu, so within a process the last write wins and
// Hydrate recovers it. Cluster PROPAGATION is best-effort eventual consistency, not
// a replicated state machine — there is intentionally no consensus/versioning layer
// here. Three consequences a deployer must know:
//
//   - Concurrent CONFLICTING writes to the SAME route from DIFFERENT nodes (e.g. a
//     dashboard toggle racing a drift demotion with a different target) can leave
//     peers transiently diverged: deltas are applied in receive order with no
//     per-route version, so a late-arriving older delta can win on a peer until the
//     next write to that route or a restart (which re-reads the authoritative
//     snapshot). The headline case — drift auto-demote — is safe: every node demotes
//     to the SAME value (shadow), so concurrent demotions converge idempotently.
//   - persist() is a blind full-snapshot overwrite (no CAS). If node B persists
//     before it has applied node A's just-broadcast override, B's write can drop A's
//     override from the durable blob; A still holds it in memory and re-persists it
//     on its next change, but a whole-cluster restart inside that window can lose it.
//   - A future stateVersion bump makes the FIRST restart of each node fall back to
//     config defaults (Load rejects the old version) until a new change re-persists
//     under the new version — i.e. a format migration un-overlays persisted
//     demotions. Provide a re-apply/migration step when bumping the version.
//
// Versioned/CAS convergence (a per-route logical clock or an optimistic-version
// guard on acmode:state) is the robust fix and is deliberately out of M17's scope.
package controlplane

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"sync"

	"agentcache/internal/cache"
	"agentcache/internal/store"
)

// stateKey is the single KV key the whole registry snapshot is persisted under
// (R6: one Get on Load, no per-route key iteration). It carries no user-supplied
// bytes, so it cannot collide across tenants.
const stateKey = "acmode:state"

// stateVersion tags the persisted blob so a future schema change can refuse an
// incompatible snapshot (fail toward config defaults) instead of misreading it.
const stateVersion = 1

// persistedState is the on-disk shape: a versioned wrapper around the registry
// snapshot. The version prefix mirrors the cache-format-byte discipline used for
// other persisted values.
type persistedState struct {
	Version  int            `json:"version"`
	Snapshot cache.Snapshot `json:"snapshot"`
}

// ModeControlPlane implements cache.ControlPlane.
type ModeControlPlane struct {
	kv    store.KV     // durable store (shared Redis in distributed mode, local bbolt otherwise)
	bus   store.Bus    // broadcast bus; nil = durable-only (no cross-instance propagation)
	modes *cache.Modes // source of the snapshot to persist; target of replayed remote deltas
	log   *slog.Logger
	mu    sync.Mutex // serializes the snapshot read + persist so a slower Apply can't clobber a newer state
}

// New builds a control plane over kv (required) and bus (optional; nil = no
// broadcast). modes is the registry it snapshots on Apply and replays onto in
// Listen. log must be non-nil.
func New(kv store.KV, bus store.Bus, modes *cache.Modes, log *slog.Logger) *ModeControlPlane {
	return &ModeControlPlane{kv: kv, bus: bus, modes: modes, log: log}
}

var _ cache.ControlPlane = (*ModeControlPlane)(nil)

// Apply persists the full current registry snapshot and broadcasts the single
// delta. Best-effort: neither step blocks or fails the caller — the in-memory
// mutation in Modes has already happened, and durability/propagation degrading
// must not break serving.
func (cp *ModeControlPlane) Apply(ev cache.ModeEvent) {
	cp.persist()
	cp.broadcast(ev)
}

// persist writes the whole current snapshot under stateKey. Serialized by cp.mu
// so two concurrent Applies can't interleave their read+write and persist a stale
// snapshot last.
func (cp *ModeControlPlane) persist() {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	blob, err := json.Marshal(persistedState{Version: stateVersion, Snapshot: cp.modes.Snapshot()})
	if err != nil {
		cp.log.Warn("control-plane: marshal snapshot failed (state not persisted)", "err", err)
		return
	}
	// ttl 0 = never expires: the control-plane state must outlive any cache entry.
	if err := cp.kv.Set(context.Background(), stateKey, blob, 0); err != nil {
		cp.log.Warn("control-plane: persist failed (in-memory change kept)", "err", err)
	}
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

// Load reads the persisted snapshot and flattens it into replayable events. A
// missing key is (nil, nil) — a fresh deployment, not an error. A decode error or
// an unsupported version is returned so Hydrate can fall back to config defaults.
func (cp *ModeControlPlane) Load() ([]cache.ModeEvent, error) {
	blob, ok, err := cp.kv.Get(context.Background(), stateKey)
	if err != nil {
		return nil, err
	}
	if !ok || len(blob) == 0 {
		return nil, nil
	}
	var ps persistedState
	if err := json.Unmarshal(blob, &ps); err != nil {
		return nil, fmt.Errorf("control-plane: decode persisted state: %w", err)
	}
	if ps.Version != stateVersion {
		return nil, fmt.Errorf("control-plane: unsupported state version %d (want %d)", ps.Version, stateVersion)
	}
	return snapshotToEvents(ps.Snapshot), nil
}

// snapshotToEvents flattens a registry snapshot into the events that reconstruct
// it: a SetDefault per path default and a Set per route override.
func snapshotToEvents(s cache.Snapshot) []cache.ModeEvent {
	events := make([]cache.ModeEvent, 0, len(s.Defaults)+len(s.Overrides))
	for path, mode := range s.Defaults {
		events = append(events, cache.ModeEvent{Op: cache.OpSetDefault, Path: path, Mode: mode})
	}
	for _, o := range s.Overrides {
		events = append(events, cache.ModeEvent{Op: cache.OpSet, Path: o.Path, Provider: o.Provider, Tenant: o.Tenant, Mode: o.Mode})
	}
	return events
}

// Listen subscribes to peers' mode deltas and replays each onto the local
// registry via ApplyRemote (local-only — never re-persisted or re-broadcast, so a
// received delta cannot loop). No-op without a bus. The subscription lives until
// ctx is cancelled (the shared distributed context, cancelled first on shutdown).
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
