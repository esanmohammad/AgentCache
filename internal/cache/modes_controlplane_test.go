package cache

import (
	"sync"
	"testing"
)

// recordingCP is a fake ControlPlane: it records every Apply and serves a fixed
// Load list, so tests can assert what the registry broadcasts vs. replays.
type recordingCP struct {
	mu      sync.Mutex
	applied []ModeEvent
	load    []ModeEvent
	loadErr error
}

func (c *recordingCP) Apply(ev ModeEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.applied = append(c.applied, ev)
}
func (c *recordingCP) Load() ([]ModeEvent, error) { return c.load, c.loadErr }
func (c *recordingCP) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.applied)
}

// TestPublicMutatorsBroadcast: Set/Unset/SetDefault each mutate memory AND emit
// exactly one Apply carrying the right op + route.
func TestPublicMutatorsBroadcast(t *testing.T) {
	cp := &recordingCP{}
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.SetControlPlane(cp)

	m.Set(PathTool, "anthropic", "acme", ModeShadow)
	m.SetDefault(PathSemantic, ModeLive)
	m.Unset(PathTool, "anthropic", "acme")

	cp.mu.Lock()
	defer cp.mu.Unlock()
	if len(cp.applied) != 3 {
		t.Fatalf("Apply count = %d, want 3: %+v", len(cp.applied), cp.applied)
	}
	want := []ModeEvent{
		{Op: OpSet, Path: PathTool, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow},
		{Op: OpSetDefault, Path: PathSemantic, Mode: ModeLive},
		{Op: OpUnset, Path: PathTool, Provider: "anthropic", Tenant: "acme"},
	}
	for i, w := range want {
		// Compare op + route only; the M24 version is asserted separately below.
		got := cp.applied[i]
		got.Ver, got.Origin = 0, ""
		if got != w {
			t.Errorf("event[%d] = %+v, want %+v (ignoring version)", i, cp.applied[i], w)
		}
	}
	// M24: each local mutation stamps a strictly-increasing nonzero Lamport version
	// (origin "" — no node id configured in this test).
	if cp.applied[0].Ver == 0 {
		t.Error("first local mutation must carry a nonzero version")
	}
	for i := 1; i < len(cp.applied); i++ {
		if cp.applied[i].Ver <= cp.applied[i-1].Ver {
			t.Errorf("versions must strictly increase: event[%d].Ver=%d <= event[%d].Ver=%d",
				i, cp.applied[i].Ver, i-1, cp.applied[i-1].Ver)
		}
		if cp.applied[i].Origin != "" {
			t.Errorf("event[%d].Origin = %q, want \"\" (no node id set)", i, cp.applied[i].Origin)
		}
	}
	// Memory reflects the mutations (Unset cleared the override -> back to default).
	if got := m.Mode(PathTool, "anthropic", "acme"); got != ModeLive {
		t.Errorf("after Unset, Mode = %q, want live (default)", got)
	}
	if got := m.Default(PathSemantic); got != ModeLive {
		t.Errorf("SetDefault not applied locally: %q", got)
	}
}

// TestApplyRemoteDoesNotRebroadcast: a remote/replayed event mutates memory but
// MUST NOT call Apply — otherwise received deltas would echo into a publish loop.
func TestApplyRemoteDoesNotRebroadcast(t *testing.T) {
	cp := &recordingCP{}
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.SetControlPlane(cp)

	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathTool, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow})
	m.ApplyRemote(ModeEvent{Op: OpSetDefault, Path: PathSemantic, Mode: ModeOff})

	if n := cp.count(); n != 0 {
		t.Fatalf("ApplyRemote re-broadcast %d event(s); must be 0 (no echo loop)", n)
	}
	if got := m.Mode(PathTool, "anthropic", "acme"); got != ModeShadow {
		t.Errorf("ApplyRemote(set) not applied: %q", got)
	}
	if got := m.Default(PathSemantic); got != ModeOff {
		t.Errorf("ApplyRemote(default) not applied: %q", got)
	}
	// Idempotent: re-applying the same event is harmless and still no broadcast.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathTool, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow})
	if n := cp.count(); n != 0 {
		t.Fatalf("re-applied event broadcast %d; want 0", n)
	}
}

// TestHydratePrecedenceAndIsolation: a persisted shadow override overlays — and
// wins over — a config-live default for its route, while an untouched tenant
// keeps the config default. The cardinal isolation invariant at the control plane.
func TestHydratePrecedenceAndIsolation(t *testing.T) {
	cp := &recordingCP{
		load: []ModeEvent{
			// A prior drift demotion of acme's tool route, persisted.
			{Op: OpSet, Path: PathTool, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow},
		},
	}
	// Config seeds tool=live by default.
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.SetControlPlane(cp)
	if err := m.Hydrate(); err != nil {
		t.Fatalf("Hydrate: %v", err)
	}

	if got := m.Mode(PathTool, "anthropic", "acme"); got != ModeShadow {
		t.Errorf("persisted demotion must win over config-live default: got %q, want shadow", got)
	}
	if got := m.Mode(PathTool, "anthropic", "other"); got != ModeLive {
		t.Errorf("untouched tenant must keep config default: got %q, want live (isolation)", got)
	}
	// Hydrate replays locally — it must not broadcast.
	if n := cp.count(); n != 0 {
		t.Fatalf("Hydrate broadcast %d event(s); must be 0", n)
	}
}

func TestHydrateErrorFallsBack(t *testing.T) {
	cp := &recordingCP{loadErr: errLoad}
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.SetControlPlane(cp)
	if err := m.Hydrate(); err == nil {
		t.Fatal("Hydrate should surface the Load error so the caller can fall back")
	}
	// Registry is untouched -> config default stands.
	if got := m.Mode(PathTool, "anthropic", "acme"); got != ModeLive {
		t.Errorf("after a failed Hydrate the config default must stand: %q", got)
	}
}

type loadError struct{}

func (loadError) Error() string { return "load failed" }

var errLoad = loadError{}

// TestNilControlPlaneIsInert: with no control plane the mutators behave exactly as
// before (pure in-memory) and never panic.
func TestNilControlPlaneIsInert(t *testing.T) {
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.Set(PathTool, "anthropic", "acme", ModeShadow)
	m.SetDefault(PathSemantic, ModeLive)
	if err := m.Hydrate(); err != nil { // nil cp -> no-op
		t.Fatalf("Hydrate with nil cp should be a no-op, got %v", err)
	}
	if got := m.Mode(PathTool, "anthropic", "acme"); got != ModeShadow {
		t.Errorf("Set not applied: %q", got)
	}
}

// TestApplyRemoteRespectsMaxOverrides: replayed overrides go through the same
// bounded mutateLocked, so a flood of remote events cannot grow the map past the
// cap. Each carries a distinct ascending version so the version gate admits it.
func TestApplyRemoteRespectsMaxOverrides(t *testing.T) {
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	for i := 0; i < maxOverrides+100; i++ {
		m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathTool, Provider: "p", Tenant: tenantN(i), Mode: ModeShadow, Ver: uint64(i + 1), Origin: "peer"})
	}
	m.mu.RLock()
	n := len(m.overrides)
	m.mu.RUnlock()
	if n > maxOverrides {
		t.Fatalf("remote overrides grew past cap: %d > %d", n, maxOverrides)
	}
}

func tenantN(i int) string {
	// Distinct tenant strings without importing strconv into this test file.
	const digits = "0123456789"
	if i == 0 {
		return "t0"
	}
	var b []byte
	for i > 0 {
		b = append([]byte{digits[i%10]}, b...)
		i /= 10
	}
	return "t" + string(b)
}

// TestApplyRemoteUnknownOpFailsClosed: an unrecognized op (forward-incompatible
// peer / corrupted message) must be DROPPED, not fall open to an override.
func TestApplyRemoteUnknownOpFailsClosed(t *testing.T) {
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.ApplyRemote(ModeEvent{Op: "totally-unknown", Path: PathTool, Provider: "anthropic", Tenant: "acme", Mode: ModeLive})
	m.mu.RLock()
	n := len(m.overrides)
	m.mu.RUnlock()
	if n != 0 {
		t.Fatalf("unknown op installed %d override(s); must fail closed (0)", n)
	}
	// The three known ops still mutate.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathTool, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow})
	if m.Mode(PathTool, "anthropic", "acme") != ModeShadow {
		t.Errorf("OpSet stopped working after the fail-closed change")
	}
}
