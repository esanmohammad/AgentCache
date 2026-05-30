package store

import (
	"context"
	"encoding/binary"
	"testing"

	bolt "go.etcd.io/bbolt"
)

// TestBboltFormatByteRoundTrip: a value written by Set carries the current format
// version and reads back intact.
func TestBboltFormatByteRoundTrip(t *testing.T) {
	ctx := context.Background()
	b := openTempBbolt(t)
	if err := b.Set(ctx, "k", []byte("hello"), 0); err != nil {
		t.Fatal(err)
	}
	v, ok, err := b.Get(ctx, "k")
	if err != nil || !ok || string(v) != "hello" {
		t.Fatalf("round-trip: v=%q ok=%v err=%v", v, ok, err)
	}
}

// TestBboltForeignFormatIsCleanMiss (M22.2): a value written in a DIFFERENT
// on-disk format (here: the pre-M22.2 8-byte header with no version byte, and a
// future version byte) reads as a CLEAN MISS and is lazily reclaimed — so a format
// bump self-heals instead of mis-parsing the bytes.
func TestBboltForeignFormatIsCleanMiss(t *testing.T) {
	ctx := context.Background()
	b := openTempBbolt(t)

	put := func(key string, raw []byte) {
		if err := b.db.Update(func(tx *bolt.Tx) error {
			return tx.Bucket(bboltBucket).Put([]byte(key), raw)
		}); err != nil {
			t.Fatal(err)
		}
	}

	// Pre-M22.2 layout: 8-byte expiry header (no version byte), "never expires".
	old := make([]byte, 8+3)
	binary.BigEndian.PutUint64(old[:8], 0) // expiry 0
	copy(old[8:], "old")
	put("legacy", old)

	// A future format version byte.
	future := make([]byte, bboltHeaderLen+3)
	future[0] = bboltFormatVersion + 7
	copy(future[bboltHeaderLen:], "new")
	put("future", future)

	for _, k := range []string{"legacy", "future"} {
		v, ok, err := b.Get(ctx, k)
		if err != nil {
			t.Fatalf("get %q: %v", k, err)
		}
		if ok {
			t.Errorf("foreign-format key %q must read as a clean miss, got value %q", k, v)
		}
	}
	// Reclaimed (best-effort) — the keys are gone after the miss.
	if err := b.db.View(func(tx *bolt.Tx) error {
		if raw := tx.Bucket(bboltBucket).Get([]byte("legacy")); raw != nil {
			t.Error("legacy key should have been lazily reclaimed")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
