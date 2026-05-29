package store

import (
	"bytes"
	"context"
	"testing"
	"time"
)

// ristrettoNewT builds a Ristretto for tests and registers cleanup.
func ristrettoNewT(t *testing.T) *Ristretto {
	t.Helper()
	r, err := NewRistretto(1 << 20) // 1 MiB cost budget
	if err != nil {
		t.Fatalf("NewRistretto: %v", err)
	}
	t.Cleanup(r.Close)
	return r
}

// ristrettoInterfaceSatisfied asserts at compile time that *Ristretto is a KV.
var ristrettoInterfaceSatisfied KV = (*Ristretto)(nil)

func TestRistrettoSetGetDelRoundTrip(t *testing.T) {
	_ = ristrettoInterfaceSatisfied
	r := ristrettoNewT(t)
	ctx := context.Background()

	key := "k1"
	want := []byte("hello world")

	if err := r.Set(ctx, key, want, 0); err != nil {
		t.Fatalf("Set: %v", err)
	}

	got, ok, err := r.Get(ctx, key)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if !ok {
		t.Fatalf("Get: expected ok=true after Set")
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("Get: got %q want %q", got, want)
	}

	if err := r.Del(ctx, key); err != nil {
		t.Fatalf("Del: %v", err)
	}

	// ristretto Del is buffered like Set; wait so the read observes it.
	r.c.Wait()

	if _, ok, err := r.Get(ctx, key); err != nil {
		t.Fatalf("Get after Del: %v", err)
	} else if ok {
		t.Fatalf("Get after Del: expected ok=false")
	}
}

func TestRistrettoGetMissing(t *testing.T) {
	r := ristrettoNewT(t)
	ctx := context.Background()

	got, ok, err := r.Get(ctx, "does-not-exist")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if ok {
		t.Fatalf("Get missing: expected ok=false")
	}
	if got != nil {
		t.Fatalf("Get missing: expected nil value, got %q", got)
	}
}

func TestRistrettoSetTTLExpires(t *testing.T) {
	r := ristrettoNewT(t)
	ctx := context.Background()

	key := "ttl-key"
	val := []byte("transient")

	if err := r.Set(ctx, key, val, 100*time.Millisecond); err != nil {
		t.Fatalf("Set: %v", err)
	}

	// Immediately after Set (which calls Wait) the value should be present.
	if _, ok, err := r.Get(ctx, key); err != nil {
		t.Fatalf("Get before expiry: %v", err)
	} else if !ok {
		t.Fatalf("Get before expiry: expected ok=true")
	}

	// ristretto's TTL bookkeeping is coarse; sleep generously past the TTL so
	// the entry is reliably expired before we read again.
	time.Sleep(300 * time.Millisecond)

	if _, ok, err := r.Get(ctx, key); err != nil {
		t.Fatalf("Get after expiry: %v", err)
	} else if ok {
		t.Fatalf("Get after expiry: expected ok=false (entry should have expired)")
	}
}

func TestRistrettoSetNoTTLPersists(t *testing.T) {
	r := ristrettoNewT(t)
	ctx := context.Background()

	key := "no-ttl"
	val := []byte("durable")

	if err := r.Set(ctx, key, val, 0); err != nil {
		t.Fatalf("Set: %v", err)
	}

	// A short sleep that comfortably exceeds the TTL used in the expiry test;
	// a zero-TTL entry must still be present.
	time.Sleep(300 * time.Millisecond)

	got, ok, err := r.Get(ctx, key)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if !ok {
		t.Fatalf("Get: expected ok=true for zero-TTL entry")
	}
	if !bytes.Equal(got, val) {
		t.Fatalf("Get: got %q want %q", got, val)
	}
}
