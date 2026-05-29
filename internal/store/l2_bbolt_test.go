package store

import (
	"bytes"
	"context"
	"path/filepath"
	"testing"
	"time"
)

// bboltNewStore opens a fresh Bbolt store in a per-test temp dir and registers
// cleanup. The helper name is prefixed to avoid clashing with sibling test
// files in package store.
func bboltNewStore(t *testing.T) *Bbolt {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cache.db")
	b, err := OpenBbolt(path)
	if err != nil {
		t.Fatalf("OpenBbolt: %v", err)
	}
	t.Cleanup(func() {
		if cerr := b.Close(); cerr != nil {
			t.Errorf("Close: %v", cerr)
		}
	})
	return b
}

func TestBboltRoundTrip(t *testing.T) {
	ctx := context.Background()
	b := bboltNewStore(t)

	want := []byte("hello world")
	if err := b.Set(ctx, "k1", want, 0); err != nil {
		t.Fatalf("Set: %v", err)
	}

	got, ok, err := b.Get(ctx, "k1")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if !ok {
		t.Fatalf("Get: ok = false, want true")
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("Get: got %q, want %q", got, want)
	}

	if err := b.Del(ctx, "k1"); err != nil {
		t.Fatalf("Del: %v", err)
	}
	if _, ok, err := b.Get(ctx, "k1"); err != nil || ok {
		t.Fatalf("Get after Del: ok = %v, err = %v, want ok=false, err=nil", ok, err)
	}
}

func TestBboltOverwrite(t *testing.T) {
	ctx := context.Background()
	b := bboltNewStore(t)

	if err := b.Set(ctx, "k", []byte("first"), 0); err != nil {
		t.Fatalf("Set first: %v", err)
	}
	if err := b.Set(ctx, "k", []byte("second"), 0); err != nil {
		t.Fatalf("Set second: %v", err)
	}

	got, ok, err := b.Get(ctx, "k")
	if err != nil || !ok {
		t.Fatalf("Get: ok = %v, err = %v", ok, err)
	}
	if string(got) != "second" {
		t.Fatalf("Get: got %q, want %q", got, "second")
	}
}

func TestBboltTTLExpiry(t *testing.T) {
	ctx := context.Background()
	b := bboltNewStore(t)

	if err := b.Set(ctx, "ephemeral", []byte("v"), 30*time.Millisecond); err != nil {
		t.Fatalf("Set: %v", err)
	}

	// Immediately present.
	if _, ok, err := b.Get(ctx, "ephemeral"); err != nil || !ok {
		t.Fatalf("Get before expiry: ok = %v, err = %v, want ok=true", ok, err)
	}

	time.Sleep(80 * time.Millisecond)

	got, ok, err := b.Get(ctx, "ephemeral")
	if err != nil {
		t.Fatalf("Get after expiry: %v", err)
	}
	if ok {
		t.Fatalf("Get after expiry: ok = true (got %q), want false", got)
	}

	// The expired entry should have been lazily reclaimed; a second Get also
	// misses cleanly.
	if _, ok, err := b.Get(ctx, "ephemeral"); err != nil || ok {
		t.Fatalf("Get after reclaim: ok = %v, err = %v, want ok=false", ok, err)
	}
}

func TestBboltMissingKey(t *testing.T) {
	ctx := context.Background()
	b := bboltNewStore(t)

	got, ok, err := b.Get(ctx, "nope")
	if err != nil {
		t.Fatalf("Get missing: %v", err)
	}
	if ok {
		t.Fatalf("Get missing: ok = true (got %q), want false", got)
	}
}

func TestBboltSetEmptyValue(t *testing.T) {
	ctx := context.Background()
	b := bboltNewStore(t)

	if err := b.Set(ctx, "empty", []byte{}, 0); err != nil {
		t.Fatalf("Set empty: %v", err)
	}
	got, ok, err := b.Get(ctx, "empty")
	if err != nil || !ok {
		t.Fatalf("Get empty: ok = %v, err = %v, want ok=true", ok, err)
	}
	if len(got) != 0 {
		t.Fatalf("Get empty: got %q, want empty slice", got)
	}
}

func TestBboltDelMissingKey(t *testing.T) {
	ctx := context.Background()
	b := bboltNewStore(t)

	// Deleting an absent key is not an error.
	if err := b.Del(ctx, "absent"); err != nil {
		t.Fatalf("Del absent: %v", err)
	}
}

func TestBboltPersistsAcrossReopen(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "persist.db")

	b1, err := OpenBbolt(path)
	if err != nil {
		t.Fatalf("OpenBbolt #1: %v", err)
	}
	if err := b1.Set(ctx, "durable", []byte("payload"), 0); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if err := b1.Close(); err != nil {
		t.Fatalf("Close #1: %v", err)
	}

	b2, err := OpenBbolt(path)
	if err != nil {
		t.Fatalf("OpenBbolt #2: %v", err)
	}
	defer b2.Close()

	got, ok, err := b2.Get(ctx, "durable")
	if err != nil || !ok {
		t.Fatalf("Get after reopen: ok = %v, err = %v", ok, err)
	}
	if string(got) != "payload" {
		t.Fatalf("Get after reopen: got %q, want %q", got, "payload")
	}
}
