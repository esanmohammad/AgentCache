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
}

// NewModes builds a registry seeded with the given per-path defaults. The map is
// copied; later mutation of the caller's map has no effect on the registry.
func NewModes(defaults map[Name]Mode) *Modes {
	cp := make(map[Name]Mode, len(defaults))
	for k, v := range defaults {
		cp[k] = v
	}
	return &Modes{defaults: cp, overrides: make(map[routeKey]Mode)}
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
// abusive or buggy control-plane caller. When a control plane is installed the
// change is persisted + broadcast after the local mutation.
func (m *Modes) Set(path Name, provider, tenant string, mode Mode) {
	m.setLocal(path, provider, tenant, mode)
	if cp := m.controlPlane(); cp != nil {
		cp.Apply(ModeEvent{Op: OpSet, Path: path, Provider: provider, Tenant: tenant, Mode: mode})
	}
}

// setLocal performs only the in-memory override mutation (no broadcast). It is
// the single place the maxOverrides bound is enforced, so the local, remote, and
// hydrate paths all respect it identically.
func (m *Modes) setLocal(path Name, provider, tenant string, mode Mode) {
	m.mu.Lock()
	defer m.mu.Unlock()
	k := routeKey{path, provider, tenant}
	if _, exists := m.overrides[k]; !exists && len(m.overrides) >= maxOverrides {
		return
	}
	m.overrides[k] = mode
}

// Unset removes a per-route override so the route falls back to its path default.
// Used by the dashboard to clear a previously-installed override (and to keep the
// override map from accumulating stale entries).
func (m *Modes) Unset(path Name, provider, tenant string) {
	m.unsetLocal(path, provider, tenant)
	if cp := m.controlPlane(); cp != nil {
		cp.Apply(ModeEvent{Op: OpUnset, Path: path, Provider: provider, Tenant: tenant})
	}
}

func (m *Modes) unsetLocal(path Name, provider, tenant string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.overrides, routeKey{path, provider, tenant})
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
	m.setDefaultLocal(path, mode)
	if cp := m.controlPlane(); cp != nil {
		cp.Apply(ModeEvent{Op: OpSetDefault, Path: path, Mode: mode})
	}
}

func (m *Modes) setDefaultLocal(path Name, mode Mode) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.defaults[path] = mode
}

// ApplyRemote applies a mode change that originated elsewhere (a peer's broadcast
// or boot-time replay) to the local maps ONLY — it never re-broadcasts, so an
// applied delta cannot echo back into a publish loop. It is idempotent: applying
// a change the registry already reflects is a no-op. Remote writes go through the
// same setLocal/unsetLocal/setDefaultLocal helpers, so the routeKey triple and
// the maxOverrides bound are enforced identically to local writes — preserving
// tenant isolation at the control plane.
func (m *Modes) ApplyRemote(ev ModeEvent) { m.applyEventLocal(ev) }

func (m *Modes) applyEventLocal(ev ModeEvent) {
	// Fail CLOSED on an unrecognized op (a forward-incompatible peer, a corrupted
	// bus message, or a corrupted persisted blob): drop it rather than fall open to
	// an override that could flip a route toward live. Only the three known ops
	// mutate state.
	switch ev.Op {
	case OpSet:
		m.setLocal(ev.Path, ev.Provider, ev.Tenant, ev.Mode)
	case OpSetDefault:
		m.setDefaultLocal(ev.Path, ev.Mode)
	case OpUnset:
		m.unsetLocal(ev.Path, ev.Provider, ev.Tenant)
	default:
		// Unknown op: ignored (the controlplane Listen layer logs malformed input).
	}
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
