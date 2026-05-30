package cache

// control_plane.go defines the seam that lets the in-process Modes registry be
// made durable and cluster-global (M17) WITHOUT the cache package importing any
// storage/transport backend. A concrete ControlPlane (see internal/controlplane)
// persists the registry and broadcasts deltas; Modes calls it on every local
// mutation and replays remote/persisted events back through its own local-only
// path. The nil ControlPlane (the default) is a zero-cost in-memory registry.

// Mode-event operations. A ModeEvent carries exactly one of these.
const (
	// OpSet installs/updates a per-route override (path, provider, tenant -> mode).
	OpSet = "set"
	// OpUnset removes a per-route override so the route falls back to its default.
	OpUnset = "unset"
	// OpSetDefault changes a per-path default mode (affects every tenant without an
	// explicit override). Provider/Tenant are unused.
	OpSetDefault = "default"
)

// ModeEvent is a single, serializable mode change. It is the unit a ControlPlane
// broadcasts to peers and the unit Hydrate/ApplyRemote replay locally. The route
// is the registry's 3-tuple (path, provider, tenant) — Model is deliberately NOT
// part of it, matching routeKey, so a replayed event lands on the exact route the
// resolver consults (preserving tenant isolation across the control plane).
type ModeEvent struct {
	Op       string `json:"op"`
	Path     Name   `json:"path"`
	Provider string `json:"provider,omitempty"`
	Tenant   string `json:"tenant,omitempty"`
	Mode     Mode   `json:"mode,omitempty"`
}

// ControlPlane persists and propagates Modes changes. It is implemented outside
// the cache package (over a KV + pub/sub bus) and installed via
// Modes.SetControlPlane. All methods must be safe for concurrent use.
type ControlPlane interface {
	// Apply records a local mode change durably and broadcasts it to peers. It is
	// best-effort: it must never block or panic the caller (the in-memory mutation
	// has already happened), so a backend failure is swallowed/logged, not returned.
	Apply(ev ModeEvent)
	// Load returns the persisted mode events for boot-time replay (Hydrate). A
	// missing/empty store is (nil, nil), not an error; a real backend/decode failure
	// is returned so the caller can fall back to the config-seeded defaults.
	Load() ([]ModeEvent, error)
}
