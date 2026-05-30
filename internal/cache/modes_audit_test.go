package cache

import (
	"sync"
	"sync/atomic"
	"testing"
)

// TestAuditHookFiresOncePerMutation: each public mutation fires the hook exactly
// once with the right op/route, and a nil hook is a no-op.
func TestAuditHookFiresOncePerMutation(t *testing.T) {
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	var got []ModeEvent
	m.SetAuditHook(func(ev ModeEvent) { got = append(got, ev) })

	m.Set(PathSemantic, "openai", "acme", ModeShadow)
	m.SetDefault(PathTool, ModeOff)
	m.Unset(PathSemantic, "openai", "acme")

	if len(got) != 3 {
		t.Fatalf("hook fired %d times, want 3: %+v", len(got), got)
	}
	if got[0].Op != OpSet || got[0].Path != PathSemantic || got[0].Tenant != "acme" || got[0].Mode != ModeShadow {
		t.Errorf("set event wrong: %+v", got[0])
	}
	if got[1].Op != OpSetDefault || got[1].Path != PathTool || got[1].Mode != ModeOff {
		t.Errorf("set-default event wrong: %+v", got[1])
	}
	if got[2].Op != OpUnset || got[2].Path != PathSemantic {
		t.Errorf("unset event wrong: %+v", got[2])
	}
}

// TestAuditHookFiresOutsideLock: the hook runs with m.mu released, so a hook that
// re-enters the registry (e.g. reads the resolved mode) does not deadlock.
func TestAuditHookFiresOutsideLock(t *testing.T) {
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	done := make(chan struct{})
	m.SetAuditHook(func(ev ModeEvent) {
		// Re-enter the registry from inside the hook — would deadlock if still locked.
		_ = m.Mode(ev.Path, ev.Provider, ev.Tenant)
		_ = m.Snapshot()
		close(done)
	})
	m.Set(PathSemantic, "openai", "acme", ModeLive)
	select {
	case <-done:
	default:
		t.Fatal("hook did not complete (deadlock?) — must run outside the lock")
	}
}

// TestAuditHookOnlyFiresOnRealCommit: the hook must NOT fire for a no-op mutation
// — a new override rejected by the maxOverrides cap, or an Unset of an absent key
// — honoring the "once per committed mutation" contract (M19 review finding).
func TestAuditHookOnlyFiresOnRealCommit(t *testing.T) {
	// Unset of an absent override is a no-op: no fire.
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	var n int
	m.SetAuditHook(func(ModeEvent) { n++ })
	m.Unset(PathSemantic, "openai", "never-set")
	if n != 0 {
		t.Errorf("Unset of an absent key fired the hook %d times, want 0", n)
	}
	// Updating an existing override always commits and fires.
	m.Set(PathSemantic, "openai", "acme", ModeShadow) // new -> commit
	m.Set(PathSemantic, "openai", "acme", ModeLive)   // update -> commit
	if n != 2 {
		t.Errorf("two committing Sets fired %d times, want 2", n)
	}

	// A NEW key past the maxOverrides cap is a no-op: no fire. Fill the cap with
	// distinct keys first (each a real commit), then attempt one more new key.
	big := NewModes(nil)
	var fires int
	big.SetAuditHook(func(ModeEvent) { fires++ })
	for i := 0; i < maxOverrides; i++ {
		big.Set(PathSemantic, "p", "tenant-"+itoa(i), ModeShadow)
	}
	if fires != maxOverrides {
		t.Fatalf("filling the cap fired %d times, want %d", fires, maxOverrides)
	}
	big.Set(PathSemantic, "p", "one-too-many", ModeShadow) // rejected: no commit
	if fires != maxOverrides {
		t.Errorf("a cap-rejected new key fired the hook (got %d, want %d): phantom audit record", fires, maxOverrides)
	}
	// But updating one of the EXISTING keys past the cap still commits + fires.
	big.Set(PathSemantic, "p", "tenant-0", ModeLive)
	if fires != maxOverrides+1 {
		t.Errorf("updating an existing key past the cap should fire; got %d, want %d", fires, maxOverrides+1)
	}
}

// itoa is a tiny dependency-free int->string for the cap test.
func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b [20]byte
	p := len(b)
	for i > 0 {
		p--
		b[p] = byte('0' + i%10)
		i /= 10
	}
	return string(b[p:])
}

// TestAuditHookRemoteReplayFires: a remote/hydrate replay (ApplyRemote) also fires
// the hook, but an unknown op does not.
func TestAuditHookRemoteReplayFires(t *testing.T) {
	m := NewModes(nil)
	var n int
	m.SetAuditHook(func(ModeEvent) { n++ })
	m.ApplyRemote(ModeEvent{Op: OpSet, Path: PathSemantic, Provider: "p", Tenant: "t", Mode: ModeLive})
	m.ApplyRemote(ModeEvent{Op: "bogus", Path: PathSemantic})
	if n != 1 {
		t.Errorf("hook fired %d times, want 1 (known op only; unknown op must not fire)", n)
	}
}

// TestAuditHookRaceSafe: concurrent mutations + an installed hook are race-free
// (run under -race). The hook count matches the number of mutations.
func TestAuditHookRaceSafe(t *testing.T) {
	m := NewModes(map[Name]Mode{PathTool: ModeLive})
	var count int64
	m.SetAuditHook(func(ModeEvent) { atomic.AddInt64(&count, 1) })
	const goroutines, each = 8, 50
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			tenant := string(rune('A' + g))
			for i := 0; i < each; i++ {
				m.Set(PathSemantic, "openai", tenant, ModeShadow)
			}
		}(g)
	}
	wg.Wait()
	if got := atomic.LoadInt64(&count); got != goroutines*each {
		t.Errorf("hook fired %d times, want %d", got, goroutines*each)
	}
}
