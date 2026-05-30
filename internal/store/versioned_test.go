package store

import (
	"context"
	"fmt"
	"testing"
	"time"
)

// hdr renders the same sortable version header the control plane uses
// ("%020d:<origin>"), so these tests exercise the exact ordering SetIfNewer relies
// on.
func hdr(ver uint64, origin string) string { return fmt.Sprintf("%020d:%s", ver, origin) }

func val(ver uint64, origin, payload string) []byte {
	return []byte(hdr(ver, origin) + "\n" + payload)
}

// TestSetIfNewerOrdering: the atomic CAS keeps the higher (ver, origin) regardless
// of the order writes arrive — the convergence guarantee the M24 control plane
// builds on. Equal versions do not overwrite (idempotent).
func TestSetIfNewerOrdering(t *testing.T) {
	_, c := newMiniRedis(t)
	r := NewRedisFromClient(c)
	ctx := context.Background()
	const key = "acmode:r:route1"

	// First write (nothing stored) always wins.
	if wrote, err := r.SetIfNewer(ctx, key, hdr(5, "A"), val(5, "A", "v5"), 0); err != nil || !wrote {
		t.Fatalf("first write: wrote=%v err=%v, want true/nil", wrote, err)
	}

	// A LOWER version is rejected (the headline: a late older delta cannot win).
	if wrote, err := r.SetIfNewer(ctx, key, hdr(3, "B"), val(3, "B", "v3"), 0); err != nil || wrote {
		t.Errorf("lower-version write: wrote=%v err=%v, want false/nil", wrote, err)
	}
	if got, _, _ := r.Get(ctx, key); string(got) != string(val(5, "A", "v5")) {
		t.Errorf("after rejected lower write, value = %q, want the ver-5 value", got)
	}

	// Equal version, lower origin -> rejected.
	if wrote, _ := r.SetIfNewer(ctx, key, hdr(5, "A"), val(5, "A", "again"), 0); wrote {
		t.Error("equal (ver,origin) must not overwrite (idempotent)")
	}
	// Equal version, GREATER origin -> wins (deterministic tiebreak).
	if wrote, _ := r.SetIfNewer(ctx, key, hdr(5, "B"), val(5, "B", "v5b"), 0); !wrote {
		t.Error("equal ver, greater origin must win the tie")
	}

	// A genuinely higher version wins.
	if wrote, _ := r.SetIfNewer(ctx, key, hdr(6, "A"), val(6, "A", "v6"), 0); !wrote {
		t.Error("higher version must win")
	}
	if got, _, _ := r.Get(ctx, key); string(got) != string(val(6, "A", "v6")) {
		t.Errorf("final value = %q, want the ver-6 value", got)
	}
}

// TestSetIfNewerHealsHeaderlessValue: a value with no version header (an old/foreign
// format) is treated as supersedable, so the first versioned write reclaims the key
// rather than being blocked forever.
func TestSetIfNewerHealsHeaderlessValue(t *testing.T) {
	_, c := newMiniRedis(t)
	r := NewRedisFromClient(c)
	ctx := context.Background()
	const key = "acmode:r:legacy"

	if err := r.Set(ctx, key, []byte("legacy-no-header"), 0); err != nil {
		t.Fatal(err)
	}
	if wrote, err := r.SetIfNewer(ctx, key, hdr(1, "A"), val(1, "A", "v1"), 0); err != nil || !wrote {
		t.Fatalf("versioned write over a header-less value: wrote=%v err=%v, want true/nil", wrote, err)
	}
}

// TestSetIfNewerTTL: a positive ttl expires the key; ttl<=0 persists.
func TestSetIfNewerTTL(t *testing.T) {
	mr, c := newMiniRedis(t)
	r := NewRedisFromClient(c)
	ctx := context.Background()

	if _, err := r.SetIfNewer(ctx, "k", hdr(1, "A"), val(1, "A", "x"), 50*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	mr.FastForward(80 * time.Millisecond)
	if _, ok, _ := r.Get(ctx, "k"); ok {
		t.Error("key should have expired after its ttl")
	}
}
