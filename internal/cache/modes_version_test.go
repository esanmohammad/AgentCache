package cache

import "testing"

// M24 versioned-convergence tests. The registry is an LWW-register CRDT: a route's
// winner is the event with the greatest (Ver, Origin), regardless of the order
// deltas arrive. These exercise the gate that M17 lacked.

// TestRemoteOlderDeltaDropped is the headline fix: once a route holds a high
// version, a late-arriving LOWER-versioned delta for it is dropped rather than
// overwriting the newer value (M17's "a late older delta can win" bug).
func TestRemoteOlderDeltaDropped(t *testing.T) {
	m := NewModes(map[Name]Mode{PathSemantic: ModeOff})

	// A newer demotion to live at version 5.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "anthropic", Tenant: "acme", Mode: ModeLive, Ver: 5, Origin: "nodeA"})
	if got := m.Mode(PathSemantic, "anthropic", "acme"); got != ModeLive {
		t.Fatalf("setup: route = %q, want live", got)
	}

	// A STALE delta at version 3 (it was in flight, arrives late). Must be ignored.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow, Ver: 3, Origin: "nodeB"})
	if got := m.Mode(PathSemantic, "anthropic", "acme"); got != ModeLive {
		t.Errorf("stale (ver 3) delta overwrote a newer (ver 5) value: got %q, want live", got)
	}

	// A genuinely newer delta at version 6 wins.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "anthropic", Tenant: "acme", Mode: ModeShadow, Ver: 6, Origin: "nodeB"})
	if got := m.Mode(PathSemantic, "anthropic", "acme"); got != ModeShadow {
		t.Errorf("newer (ver 6) delta did not win: got %q, want shadow", got)
	}
}

// TestConvergenceOrderIndependent: two nodes write the SAME route concurrently
// (same Lamport counter, different origin). Applied in opposite orders on two
// registries, both must converge to the same winner — the greater origin.
func TestConvergenceOrderIndependent(t *testing.T) {
	eA := ModeEvent{Op: OpSet, Path: PathTool, Provider: "openai-chat", Tenant: "acme", Mode: ModeShadow, Ver: 1, Origin: "nodeA"}
	eB := ModeEvent{Op: OpSet, Path: PathTool, Provider: "openai-chat", Tenant: "acme", Mode: ModeLive, Ver: 1, Origin: "nodeB"}

	m1 := NewModes(nil)
	m1.ApplyRemote(eA)
	m1.ApplyRemote(eB)

	m2 := NewModes(nil)
	m2.ApplyRemote(eB) // opposite order
	m2.ApplyRemote(eA)

	g1 := m1.Mode(PathTool, "openai-chat", "acme")
	g2 := m2.Mode(PathTool, "openai-chat", "acme")
	if g1 != g2 {
		t.Errorf("registries diverged: m1=%q m2=%q (must converge regardless of order)", g1, g2)
	}
	// The deterministic winner is the greater origin ("nodeB" > "nodeA") => live.
	if g1 != ModeLive {
		t.Errorf("converged value = %q, want live (origin nodeB wins the tie)", g1)
	}
}

// TestTombstoneBlocksLowerVersionedSet: an Unset leaves a versioned tombstone, so a
// later but LOWER-versioned Set cannot resurrect the override (LWW for deletes); a
// higher-versioned Set does resurrect it.
func TestTombstoneBlocksLowerVersionedSet(t *testing.T) {
	m := NewModes(map[Name]Mode{PathSemantic: ModeOff}) // default off

	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "g", Tenant: "t", Mode: ModeLive, Ver: 2, Origin: "n"})
	m.ApplyRemote(ModeEvent{Op: OpUnset, Path: PathSemantic, Provider: "g", Tenant: "t", Ver: 5, Origin: "n"})
	if got := m.Mode(PathSemantic, "g", "t"); got != ModeOff {
		t.Fatalf("after unset (ver 5) route should fall back to default off, got %q", got)
	}

	// A stale Set at version 4 (< tombstone 5) must NOT resurrect the override.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "g", Tenant: "t", Mode: ModeLive, Ver: 4, Origin: "n"})
	if got := m.Mode(PathSemantic, "g", "t"); got != ModeOff {
		t.Errorf("stale set (ver 4) resurrected an override deleted at ver 5: got %q, want off", got)
	}

	// A newer Set at version 6 (> tombstone 5) does win.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "g", Tenant: "t", Mode: ModeLive, Ver: 6, Origin: "n"})
	if got := m.Mode(PathSemantic, "g", "t"); got != ModeLive {
		t.Errorf("newer set (ver 6) did not resurrect: got %q, want live", got)
	}
}

// TestLamportAdvancesPastRemote: after observing a high remote version, this node's
// next LOCAL mutation must carry a strictly greater version, so its change outranks
// everything it has seen (the Lamport receive rule). Without this a local change
// could be silently dropped by peers as "older".
func TestLamportAdvancesPastRemote(t *testing.T) {
	cp := &recordingCP{}
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	m.SetNodeID("local")
	m.SetControlPlane(cp)

	// Observe a peer event at version 100 (dropped or applied — irrelevant; the
	// clock must still advance past it).
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathTool, Provider: "p", Tenant: "x", Mode: ModeShadow, Ver: 100, Origin: "peer"})

	// A local change now must be stamped > 100.
	m.Set(PathTool, "p", "y", ModeShadow)
	cp.mu.Lock()
	defer cp.mu.Unlock()
	last := cp.applied[len(cp.applied)-1]
	if last.Ver <= 100 {
		t.Errorf("local version %d did not advance past observed remote 100", last.Ver)
	}
	if last.Origin != "local" {
		t.Errorf("local event origin = %q, want \"local\"", last.Origin)
	}
}

// TestVersionGateIsPerRoute: the version recorded for one (path,provider,tenant)
// route must NOT gate another route — including another tenant's. A high version on
// acme's route cannot suppress a low-versioned first write to bravo's route. This
// keeps tenant isolation intact at the version layer.
func TestVersionGateIsPerRoute(t *testing.T) {
	m := NewModes(map[Name]Mode{PathSemantic: ModeOff})

	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "g", Tenant: "acme", Mode: ModeLive, Ver: 50, Origin: "n"})
	// bravo's route has never been versioned; a ver-1 write must still apply.
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "g", Tenant: "bravo", Mode: ModeShadow, Ver: 1, Origin: "n"})

	if got := m.Mode(PathSemantic, "g", "bravo"); got != ModeShadow {
		t.Errorf("bravo's first write was wrongly gated by acme's high version: got %q, want shadow", got)
	}
	if got := m.Mode(PathSemantic, "g", "acme"); got != ModeLive {
		t.Errorf("acme route changed unexpectedly: got %q, want live", got)
	}
}

// TestDefaultAndOverrideVersionsIndependent: a path default and a same-path override
// keep separate version histories (verKey.isDefault), so a high override version
// does not gate a low-versioned default change and vice-versa.
func TestDefaultAndOverrideVersionsIndependent(t *testing.T) {
	m := NewModes(nil)
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathTool, Provider: "p", Tenant: "t", Mode: ModeLive, Ver: 99, Origin: "n"})
	// A ver-1 default change must still take effect (independent version namespace).
	m.ApplyRemote(ModeEvent{Op: OpSetDefault, Path: PathTool, Mode: ModeShadow, Ver: 1, Origin: "n"})
	if got := m.Default(PathTool); got != ModeShadow {
		t.Errorf("default change was gated by an override version: got %q, want shadow", got)
	}
}
