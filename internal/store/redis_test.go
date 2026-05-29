package store

import (
	"context"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
)

// newMiniRedis starts an in-process Redis and returns a client wired to it.
func newMiniRedis(t *testing.T) (*miniredis.Miniredis, *redis.Client) {
	t.Helper()
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatalf("miniredis: %v", err)
	}
	t.Cleanup(mr.Close)
	c := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = c.Close() })
	return mr, c
}

func TestRedisKV_RoundTripAndTTL(t *testing.T) {
	ctx := context.Background()
	mr, c := newMiniRedis(t)
	kv := NewRedisFromClient(c)

	// Miss on an absent key (redis.Nil -> clean miss, not an error).
	if _, ok, err := kv.Get(ctx, "absent"); ok || err != nil {
		t.Fatalf("absent key: ok=%v err=%v", ok, err)
	}

	// Round-trip a binary value (NUL byte) to prove byte-fidelity.
	val := []byte{0x00, 'a', 0xff, 'z'}
	if err := kv.Set(ctx, "k", val, time.Minute); err != nil {
		t.Fatal(err)
	}
	got, ok, err := kv.Get(ctx, "k")
	if err != nil || !ok {
		t.Fatalf("get: ok=%v err=%v", ok, err)
	}
	if string(got) != string(val) {
		t.Fatalf("round-trip mismatch: got %v want %v", got, val)
	}

	// TTL is honoured: after the window elapses the key is gone.
	mr.FastForward(2 * time.Minute)
	if _, ok, _ := kv.Get(ctx, "k"); ok {
		t.Fatal("expected expiry after TTL elapsed")
	}

	// ttl<=0 stores without expiry.
	if err := kv.Set(ctx, "perm", []byte("x"), 0); err != nil {
		t.Fatal(err)
	}
	mr.FastForward(24 * time.Hour)
	if _, ok, _ := kv.Get(ctx, "perm"); !ok {
		t.Fatal("ttl<=0 entry should never expire")
	}

	// Del removes it.
	if err := kv.Del(ctx, "perm"); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := kv.Get(ctx, "perm"); ok {
		t.Fatal("expected miss after Del")
	}
}
