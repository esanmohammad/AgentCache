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

// Set installs an explicit per-route override. Used by drift auto-demote and the
// dashboard's live controls.
func (m *Modes) Set(path Name, provider, tenant string, mode Mode) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.overrides[routeKey{path, provider, tenant}] = mode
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
