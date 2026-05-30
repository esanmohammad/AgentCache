package store

import (
	"context"
	"testing"
	"time"
)

// TestDistributedOverwriteInvalidatesPeerL1: with SetInvalidateOnOverwrite(true),
// rewriting a key with different bytes on A evicts B's stale L1 copy so B re-reads
// the new value from the shared L2. With the flag off, B keeps serving the stale
// L1 copy (the gap the opt-in closes).
func TestDistributedOverwriteInvalidatesPeerL1(t *testing.T) {
	run := func(t *testing.T, onOverwrite bool, wantStale string) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		_, c := newMiniRedis(t)
		shared := NewRedisFromClient(c)

		a := NewDistributed(newFakeKV(), shared, NewRedisBus(c))
		a.SetInvalidateOnOverwrite(onOverwrite)
		b := NewDistributed(newFakeKV(), shared, NewRedisBus(c))
		if err := b.Listen(ctx); err != nil {
			t.Fatal(err)
		}

		if err := a.Set(ctx, "k", []byte("v1"), time.Minute); err != nil {
			t.Fatal(err)
		}
		// Populate B's local L1 with v1 so there is a stale copy to invalidate.
		if err := b.Set(ctx, "k", []byte("v1"), time.Minute); err != nil {
			t.Fatal(err)
		}
		// Overwrite the SAME key with different bytes on A.
		if err := a.Set(ctx, "k", []byte("v2"), time.Minute); err != nil {
			t.Fatal(err)
		}

		if onOverwrite {
			eventually(t, "overwrite invalidation propagates to B", func() bool {
				v, ok, _ := b.Get(ctx, "k")
				return ok && string(v) == "v2"
			})
		} else {
			// No broadcast: B keeps serving its stale L1 copy.
			if v, ok, _ := b.Get(ctx, "k"); !ok || string(v) != wantStale {
				t.Fatalf("flag off: B.Get = (%q, %v), want stale %q", v, ok, wantStale)
			}
		}
	}

	t.Run("on: peer sees the new value", func(t *testing.T) { run(t, true, "") })
	t.Run("off: peer stays stale", func(t *testing.T) { run(t, false, "v1") })
}
