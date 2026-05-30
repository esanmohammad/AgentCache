package store

import "testing"

func unit(i int) []float32 { return []float32{float32(i), 0, 0, 0} }

func has(b *Brute, id string) bool {
	b.mu.RLock()
	defer b.mu.RUnlock()
	_, ok := b.pos[id]
	return ok
}

// TestBruteCapEvictsLRU (M22.8): at the cap, inserting a NEW id evicts the
// least-recently-WRITTEN entry, bounding the per-namespace index.
func TestBruteCapEvictsLRU(t *testing.T) {
	b := NewBruteCapped(4, 2)
	b.Add("a", unit(1), nil)
	b.Add("b", unit(1), nil)
	if b.Len() != 2 {
		t.Fatalf("len = %d, want 2", b.Len())
	}
	b.Add("c", unit(1), nil) // over cap: evicts the LRU (a, oldest write)
	if b.Len() != 2 {
		t.Fatalf("len after eviction = %d, want 2 (cap)", b.Len())
	}
	if has(b, "a") {
		t.Error("a (least-recently-written) should have been evicted")
	}
	if !has(b, "b") || !has(b, "c") {
		t.Error("b and c should remain")
	}
}

// TestBruteCapRefreshOnReStore: re-storing an entry refreshes its recency, so it
// survives an eviction that would otherwise have removed it.
func TestBruteCapRefreshOnReStore(t *testing.T) {
	b := NewBruteCapped(4, 2)
	b.Add("a", unit(1), nil)
	b.Add("b", unit(1), nil)
	b.Add("a", unit(2), nil) // refresh a's recency (now b is the LRU)
	b.Add("c", unit(1), nil) // evicts b, not a
	if !has(b, "a") {
		t.Error("a was refreshed and must survive")
	}
	if has(b, "b") {
		t.Error("b (now least-recently-written) should have been evicted")
	}
	if !has(b, "c") {
		t.Error("c should be present")
	}
}

// TestBruteUncappedNeverEvicts: the default NewBrute is unbounded (no behavior
// change from pre-M22.8).
func TestBruteUncappedNeverEvicts(t *testing.T) {
	b := NewBrute(4)
	for i := 0; i < 100; i++ {
		b.Add(string(rune('A'+i%26))+string(rune('0'+i/26)), unit(1), nil)
	}
	if b.Len() != 100 {
		t.Errorf("uncapped index len = %d, want 100", b.Len())
	}
}

// TestBruteCapRemoveKeepsUsedConsistent: Remove on a capped index keeps the
// parallel used[] slice consistent so later eviction still works.
func TestBruteCapRemoveKeepsUsedConsistent(t *testing.T) {
	b := NewBruteCapped(4, 3)
	b.Add("a", unit(1), nil)
	b.Add("b", unit(1), nil)
	b.Add("c", unit(1), nil)
	b.Remove("b")
	if b.Len() != 2 || len(b.used) != 2 {
		t.Fatalf("after remove len=%d used=%d, want 2/2", b.Len(), len(b.used))
	}
	b.Add("d", unit(1), nil) // back to 3, no eviction
	b.Add("e", unit(1), nil) // over cap (3): evicts LRU (a)
	if b.Len() != 3 {
		t.Fatalf("len = %d, want 3", b.Len())
	}
	if has(b, "a") {
		t.Error("a (oldest) should have been evicted after the cap was reached again")
	}
}
