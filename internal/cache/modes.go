package cache

import (
	"sync"
	"sync/atomic"
)

// routeKey identifies a cache route at the finest granularity the system gates
// on: a (path, provider, tenant) triple. See PLAN.md §6 ("per route×provider×tenant").
type routeKey struct {
	path     Name
	provider string
	tenant   string
}

// Modes is the thread-safe, runtime-mutable registry of per-route cache modes.
//
// It resolves the effective mode for a (path, provider, tenant) route in
// precedence order: an explicit per-route override if one has been installed
// (by drift auto-demote or the dashboard), otherwise the per-path default,
// otherwise ModeOff.
//
// Overrides are scoped to the full (path, provider, tenant) triple, so demoting
// one tenant's route can never affect another tenant's — preserving the cardinal
// tenant-isolation invariant at the control plane as well as the data plane.
type Modes struct {
	mu        sync.RWMutex
	defaults  map[Name]Mode
	overrides map[routeKey]Mode
	// cp, when set, makes mutations durable + cluster-global (M17). Each public
	// mutator applies the change to the local maps and then calls cp.Apply to
	// persist + broadcast it. Remote/persisted changes come back via ApplyRemote /
	// Hydrate, which use the local-only path (no re-broadcast — that would loop).
	// nil (the default) is a pure in-memory registry. It is an atomic pointer so a
	// SetControlPlane that races a mutator (off the documented wiring-time path) is
	// still race-free rather than a torn interface read.
	cp atomic.Pointer[ControlPlane]
	// auditHook, when set, is invoked once per committed mutation (local, remote, or
	// hydrate) OUTSIDE the lock — the low-level "modes changed" signal the audit log
	// (M19) wires onto. nil = no hook. Atomic so a wiring-time SetAuditHook is
	// race-free against a mutator on the documented path.
	auditHook atomic.Pointer[func(ModeEvent)]

	// M24 versioned convergence. Each route carries a logical version so a peer's
	// delta is applied in last-writer-wins order rather than receive order, making
	// cluster propagation an LWW-register CRDT (strong eventual consistency): every
	// node converges to the same per-route winner regardless of the order deltas
	// arrive, and a late-arriving OLDER delta can no longer overwrite a newer one.
	// All three fields are guarded by m.mu.
	nodeID   string                  // this process's origin id for version tiebreaks ("" for a lone in-memory node)
	lamport  uint64                  // monotonic logical clock, advanced past every local AND observed-remote version
	versions map[verKey]EventVersion // per-route last-applied version (present overrides and unset tombstones alike)
}

// verKey namespaces a route's version. OpSet and OpUnset on the same route SHARE a
// key (isDefault=false) so an unset can supersede the set it removes; OpSetDefault
// gets its own namespace (isDefault=true) so a path default and a same-path
// override keep independent version histories.
type verKey struct {
	isDefault bool
	rk        routeKey
}

// maxVersions bounds the per-route version map. Present overrides are already
// bounded by maxOverrides; this additionally caps the tombstone versions left
// behind by unsets so route churn cannot grow the map without limit. Past the cap
// a brand-new route is simply not version-tracked — that one route degrades to
// receive-order (pre-M24 behavior); already-tracked routes always update. Fail-safe.
const maxVersions = 2 * maxOverrides

// NewModes builds a registry seeded with the given per-path defaults. The map is
// copied; later mutation of the caller's map has no effect on the registry.
func NewModes(defaults map[Name]Mode) *Modes {
	cp := make(map[Name]Mode, len(defaults))
	for k, v := range defaults {
		cp[k] = v
	}
	return &Modes{
		defaults:  cp,
		overrides: make(map[routeKey]Mode),
		versions:  make(map[verKey]EventVersion),
	}
}

// SetNodeID sets this process's origin id, used as the deterministic tiebreak when
// two nodes version the same route with the same Lamport counter (M24). It should
// be stable and unique per process (e.g. hostname+pid). CONTRACT: wiring-time only,
// before serving and before Hydrate. "" (the default) is fine for a single
// in-memory node — versions stay monotonic, there is just no peer to tiebreak with.
func (m *Modes) SetNodeID(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nodeID = id
}

// nextVersionLocked advances the Lamport clock and stamps it with this node's
// origin, yielding the version for a fresh LOCAL mutation. Caller holds m.mu.
func (m *Modes) nextVersionLocked() EventVersion {
	m.lamport++
	return EventVersion{Ver: m.lamport, Origin: m.nodeID}
}

// observeLocked advances the Lamport clock past a version observed from a peer (the
// Lamport receive rule) so this node's next local version is causally newer than
// anything it has seen — even if the observed event itself is dropped as stale.
// Caller holds m.mu.
func (m *Modes) observeLocked(ver uint64) {
	if ver > m.lamport {
		m.lamport = ver
	}
}

// supersedesLocked reports whether ver should be applied to the route given the
// version already recorded. An untracked route (no recorded version) is always
// superseded — the first writer wins trivially. Caller holds m.mu.
func (m *Modes) supersedesLocked(vk verKey, ver EventVersion) bool {
	cur, ok := m.versions[vk]
	if !ok {
		return true
	}
	return ver.Supersedes(cur)
}

// recordVersionLocked stores ver as the route's last-applied version, enforcing
// maxVersions on a NEW route (an already-tracked route always updates). Caller
// holds m.mu.
func (m *Modes) recordVersionLocked(vk verKey, ver EventVersion) {
	if _, exists := m.versions[vk]; !exists && len(m.versions) >= maxVersions {
		return // version map full: this new route degrades to unversioned (fail-safe)
	}
	m.versions[vk] = ver
}

// SetControlPlane installs the durable/cluster control plane (M17). After this,
// every Set/Unset/SetDefault is persisted and broadcast via cp; remote and
// persisted changes are replayed locally via ApplyRemote/Hydrate.
//
// CONTRACT: wiring-time only — call once before serving and before Hydrate. The
// atomic pointer keeps it race-free even so. nil leaves the registry in-memory.
func (m *Modes) SetControlPlane(cp ControlPlane) { m.cp.Store(&cp) }

// controlPlane returns the installed control plane, or nil if none.
func (m *Modes) controlPlane() ControlPlane {
	if p := m.cp.Load(); p != nil {
		return *p
	}
	return nil
}

// SetAuditHook installs a callback fired once per committed mutation, outside the
// lock (mirroring the drift detector's discipline so a hook that re-enters the
// registry cannot deadlock). It is the generic mode-change signal the audit log
// can attach to. nil leaves auditing off — no behavior change.
//
// CONTRACT: wiring-time only — call once before serving. The atomic pointer keeps
// it race-free even so. The hook must not block (it runs synchronously on the
// mutating goroutine).
func (m *Modes) SetAuditHook(fn func(ModeEvent)) {
	if fn == nil {
		m.auditHook.Store(nil)
		return
	}
	m.auditHook.Store(&fn)
}

// fireAudit invokes the audit hook if one is installed. Callers MUST invoke it
// after releasing m.mu so the hook runs outside the lock.
func (m *Modes) fireAudit(ev ModeEvent) {
	if p := m.auditHook.Load(); p != nil {
		(*p)(ev)
	}
}

// Mode resolves the effective mode for the route: override > path default > Off.
func (m *Modes) Mode(path Name, provider, tenant string) Mode {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if md, ok := m.overrides[routeKey{path, provider, tenant}]; ok {
		return md
	}
	if md, ok := m.defaults[path]; ok {
		return md
	}
	return ModeOff
}

// maxOverrides bounds the per-route override map so repeated control-plane writes
// with distinct (provider, tenant) values cannot grow it without limit. Updating
// an existing override is always allowed; only creating a new key past the cap is
// refused.
const maxOverrides = 8192

// Set installs an explicit per-route override. Used by drift auto-demote and the
// dashboard's live controls. Creating a new override beyond maxOverrides is a
// no-op (existing overrides can always be updated), bounding memory against an
// abusive or buggy control-plane caller. The change is stamped with a fresh local
// version (M24) and, when a control plane is installed, persisted + broadcast.
func (m *Modes) Set(path Name, provider, tenant string, mode Mode) {
	committed, ver := m.localMutate(OpSet, routeKey{path, provider, tenant}, mode, false)
	ev := ModeEvent{Op: OpSet, Path: path, Provider: provider, Tenant: tenant, Mode: mode, Ver: ver.Ver, Origin: ver.Origin}
	// Fire the audit hook only when the mutation actually committed, honoring the
	// "once per committed mutation" contract — a new key rejected by the
	// maxOverrides cap is a no-op and must not emit a phantom audit record.
	if committed {
		m.fireAudit(ev)
	}
	if cp := m.controlPlane(); cp != nil {
		cp.Apply(ev)
	}
}

// Unset removes a per-route override so the route falls back to its path default.
// It leaves a versioned tombstone (M24) so a later LOWER-versioned Set for the same
// route — local, broadcast, or hydrated — cannot resurrect the override.
func (m *Modes) Unset(path Name, provider, tenant string) {
	removed, ver := m.localMutate(OpUnset, routeKey{path, provider, tenant}, ModeOff, false)
	ev := ModeEvent{Op: OpUnset, Path: path, Provider: provider, Tenant: tenant, Ver: ver.Ver, Origin: ver.Origin}
	// Audit only a real removal — unsetting an absent override is a no-op and must
	// not emit a phantom audit record. cp.Apply stays unconditional: the tombstone
	// must still persist + broadcast so the delete converges cluster-wide.
	if removed {
		m.fireAudit(ev)
	}
	if cp := m.controlPlane(); cp != nil {
		cp.Apply(ev)
	}
}

// Default returns the configured per-path default mode (or ModeOff if unset).
func (m *Modes) Default(path Name) Mode {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if md, ok := m.defaults[path]; ok {
		return md
	}
	return ModeOff
}

// SetDefault changes a path's default mode (the value used when no per-route
// override applies). Used by the dashboard's global live controls. A change here
// affects every tenant that has no explicit override for the path.
func (m *Modes) SetDefault(path Name, mode Mode) {
	_, ver := m.localMutate(OpSetDefault, routeKey{path: path}, mode, true)
	ev := ModeEvent{Op: OpSetDefault, Path: path, Mode: mode, Ver: ver.Ver, Origin: ver.Origin}
	m.fireAudit(ev)
	if cp := m.controlPlane(); cp != nil {
		cp.Apply(ev)
	}
}

// localMutate assigns a fresh local version, applies op to the maps, and records
// the version — all under m.mu — returning whether the in-memory state changed and
// the version stamped onto the broadcast event. A mutation refused by the
// maxOverrides cap returns committed=false; the Lamport clock still advanced, which
// is harmless (versions stay monotonic).
func (m *Modes) localMutate(op string, rk routeKey, mode Mode, isDefault bool) (bool, EventVersion) {
	m.mu.Lock()
	defer m.mu.Unlock()
	ver := m.nextVersionLocked()
	return m.mutateLocked(op, rk, mode, isDefault, ver), ver
}

// mutateLocked applies one op to the maps and records ver as the route's version,
// under the assumption the caller holds m.mu. It is the single place the
// maxOverrides bound is enforced, so the local, remote, and hydrate paths respect
// it identically. It does NOT itself version-gate — callers decide first whether
// ver should win. It returns whether the override/default state actually changed
// (the audit-commit signal): a cap-refused new override and an unset of an absent
// override both return false, while every applied set/default returns true.
func (m *Modes) mutateLocked(op string, rk routeKey, mode Mode, isDefault bool, ver EventVersion) bool {
	vk := verKey{isDefault: isDefault, rk: rk}
	switch op {
	case OpSet:
		if _, exists := m.overrides[rk]; !exists && len(m.overrides) >= maxOverrides {
			return false
		}
		m.overrides[rk] = mode
		m.recordVersionLocked(vk, ver)
		return true
	case OpUnset:
		_, existed := m.overrides[rk]
		delete(m.overrides, rk)
		// Record the tombstone version even when nothing was present, so a later
		// lower-versioned Set for this exact route is gated out (LWW for deletes).
		m.recordVersionLocked(vk, ver)
		return existed
	case OpSetDefault:
		m.defaults[rk.path] = mode
		m.recordVersionLocked(vk, ver)
		return true
	}
	return false
}

// ApplyRemote applies a mode change that originated elsewhere (a peer's broadcast
// or boot-time replay) to the local maps ONLY — it never re-broadcasts, so an
// applied delta cannot echo back into a publish loop. It version-gates the event
// (M24): the change is applied only if its (Ver, Origin) supersedes the version
// already recorded for the route, so a late-arriving OLDER delta is dropped and
// every node converges to the same per-route winner regardless of receive order;
// re-applying a change the registry already reflects (a self-echo or a replay) is a
// no-op. Remote writes go through the same mutateLocked helper as local writes, so
// the routeKey triple and the maxOverrides bound are enforced identically —
// preserving tenant isolation at the control plane.
func (m *Modes) ApplyRemote(ev ModeEvent) { m.applyEventLocal(ev) }

func (m *Modes) applyEventLocal(ev ModeEvent) {
	committed := m.remoteMutate(ev)
	// remoteMutate released m.mu before returning, so the audit hook runs outside
	// the lock for the remote/hydrate path too — and only on a real commit.
	if committed {
		m.fireAudit(ev)
	}
}

// remoteMutate version-gates ev and applies it iff its (Ver, Origin) supersedes the
// route's recorded version. It advances the Lamport clock past ev.Ver REGARDLESS of
// whether the event wins (the Lamport receive rule, so this node's next local
// version outranks anything it has observed). It fails CLOSED on an unrecognized op
// — dropped rather than allowed to flip a route toward live. Returns whether the
// in-memory override/default state changed.
func (m *Modes) remoteMutate(ev ModeEvent) bool {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.observeLocked(ev.Ver)

	isDefault := ev.Op == OpSetDefault
	var rk routeKey
	if isDefault {
		rk = routeKey{path: ev.Path}
	} else {
		rk = routeKey{ev.Path, ev.Provider, ev.Tenant}
	}
	switch ev.Op {
	case OpSet, OpUnset, OpSetDefault:
		// recognized op
	default:
		return false // unknown op: ignored (the controlplane Listen layer logs it)
	}
	vk := verKey{isDefault: isDefault, rk: rk}
	incoming := EventVersion{Ver: ev.Ver, Origin: ev.Origin}
	if !m.supersedesLocked(vk, incoming) {
		return false // an older/equal delta: drop (the route has already converged)
	}
	return m.mutateLocked(ev.Op, rk, ev.Mode, isDefault, incoming)
}

// Hydrate replays the control plane's persisted state onto the registry at boot,
// AFTER the config defaults have been seeded (so a persisted demotion overlays —
// and wins over — a config-live default, while an untouched route keeps its
// config default). Replay is local-only (no re-broadcast). A nil control plane or
// an empty store is a no-op; a backend/decode error is returned so the caller can
// fall back to the config defaults rather than crash.
func (m *Modes) Hydrate() error {
	cp := m.controlPlane()
	if cp == nil {
		return nil
	}
	events, err := cp.Load()
	if err != nil {
		return err
	}
	for _, ev := range events {
		m.applyEventLocal(ev)
	}
	return nil
}

// Override is one per-route mode override in a Snapshot.
type Override struct {
	Path     Name   `json:"path"`
	Provider string `json:"provider"`
	Tenant   string `json:"tenant"`
	Mode     Mode   `json:"mode"`
}

// Snapshot is a serializable, point-in-time view of the registry for the
// dashboard: the per-path defaults plus every installed (path, provider, tenant)
// override.
type Snapshot struct {
	Defaults  map[Name]Mode `json:"defaults"`
	Overrides []Override    `json:"overrides"`
}

// Snapshot returns a copy of the current defaults and overrides. The returned
// maps/slices are owned by the caller.
func (m *Modes) Snapshot() Snapshot {
	m.mu.RLock()
	defer m.mu.RUnlock()
	defaults := make(map[Name]Mode, len(m.defaults))
	for k, v := range m.defaults {
		defaults[k] = v
	}
	overrides := make([]Override, 0, len(m.overrides))
	for k, v := range m.overrides {
		overrides = append(overrides, Override{Path: k.path, Provider: k.provider, Tenant: k.tenant, Mode: v})
	}
	return Snapshot{Defaults: defaults, Overrides: overrides}
}
