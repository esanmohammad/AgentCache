package cache

import "sync"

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
// abusive or buggy control-plane caller.
func (m *Modes) Set(path Name, provider, tenant string, mode Mode) {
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
	m.mu.Lock()
	defer m.mu.Unlock()
	m.defaults[path] = mode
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
