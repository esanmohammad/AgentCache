package store

import (
	"bytes"
	"context"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// keyA / keyB are two distinct 32-byte AES-256 keys.
func keyA() []byte { b, _ := hex.DecodeString(strings.Repeat("ab", 32)); return b }
func keyB() []byte { b, _ := hex.DecodeString(strings.Repeat("cd", 32)); return b }

func openTempBbolt(t *testing.T) *Bbolt {
	t.Helper()
	db, err := OpenBbolt(filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatalf("open bbolt: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestEncryptedRoundTripAndCiphertextOnDisk(t *testing.T) {
	ctx := context.Background()
	inner := newFakeKV()
	e, err := NewEncrypted(inner, keyA())
	if err != nil {
		t.Fatal(err)
	}
	plaintext := []byte(`{"secret":"alice@example.com transcript"}`)
	if err := e.Set(ctx, "k", plaintext, 0); err != nil {
		t.Fatal(err)
	}
	// On disk (inner) the value must NOT contain the plaintext.
	raw, ok, _ := inner.Get(ctx, "k")
	if !ok {
		t.Fatal("inner missing value")
	}
	if bytes.Contains(raw, []byte("alice@example.com")) || bytes.Equal(raw, plaintext) {
		t.Errorf("value stored in plaintext on disk: %q", raw)
	}
	// Reading back through Encrypted recovers the plaintext.
	got, ok, err := e.Get(ctx, "k")
	if err != nil || !ok || !bytes.Equal(got, plaintext) {
		t.Errorf("round-trip = (%q, %v, %v), want plaintext", got, ok, err)
	}
}

func TestEncryptedNonceIsUnique(t *testing.T) {
	ctx := context.Background()
	inner := newFakeKV()
	e, _ := NewEncrypted(inner, keyA())
	_ = e.Set(ctx, "k", []byte("same value"), 0)
	first, _, _ := inner.Get(ctx, "k")
	first = append([]byte(nil), first...)
	_ = e.Set(ctx, "k", []byte("same value"), 0)
	second, _, _ := inner.Get(ctx, "k")
	if bytes.Equal(first, second) {
		t.Error("nonce reuse: identical plaintext produced identical ciphertext")
	}
	// Both still decrypt to the same plaintext.
	if v, _, _ := e.Get(ctx, "k"); string(v) != "same value" {
		t.Errorf("decrypt after re-Set = %q", v)
	}
}

func TestEncryptedUndecryptableIsCleanMiss(t *testing.T) {
	ctx := context.Background()
	inner := newFakeKV()
	e := mustEncrypted(t, inner, keyA())

	// Wrong key: a value sealed under keyA cannot be opened under keyB.
	_ = e.Set(ctx, "wrongkey", []byte("v"), 0)
	eOther := mustEncrypted(t, inner, keyB())
	if v, ok, err := eOther.Get(ctx, "wrongkey"); ok || err != nil || v != nil {
		t.Errorf("wrong key must be a clean miss, got (%q, %v, %v)", v, ok, err)
	}

	// Legacy plaintext (written before encryption was enabled): clean miss.
	_ = inner.Set(ctx, "legacy", []byte("plaintext written before encryption"), 0)
	if _, ok, err := e.Get(ctx, "legacy"); ok || err != nil {
		t.Errorf("legacy plaintext must be a clean miss, got (ok=%v, err=%v)", ok, err)
	}

	// Truncated value (shorter than a nonce): clean miss, never a panic.
	_ = inner.Set(ctx, "short", []byte("x"), 0)
	if _, ok, err := e.Get(ctx, "short"); ok || err != nil {
		t.Errorf("truncated value must be a clean miss, got (ok=%v, err=%v)", ok, err)
	}
}

func TestNewEncryptedRejectsBadKeyLength(t *testing.T) {
	if _, err := NewEncrypted(newFakeKV(), make([]byte, 16)); err == nil {
		t.Error("a 16-byte key must be rejected (AES-256 needs 32)")
	}
}

func TestEncryptedScanForwardsPlaintextKeys(t *testing.T) {
	ctx := context.Background()
	db := openTempBbolt(t) // bbolt is a Scanner
	e := mustEncrypted(t, db, keyA())
	_ = e.Set(ctx, "acme:tool:anthropic:m:h1", []byte("v1"), 0)
	_ = e.Set(ctx, "acme:tool:anthropic:m:h2", []byte("v2"), 0)
	_ = e.Set(ctx, "other:tool:anthropic:m:h", []byte("v"), 0)

	var got []string
	if err := e.Scan(ctx, "acme:", func(k string) error { got = append(got, k); return nil }); err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Errorf("scan saw %d keys, want 2 (keys are plaintext through the encryption layer): %v", len(got), got)
	}
}

func TestLoadEncryptionKey(t *testing.T) {
	hexKey := strings.Repeat("ab", 32) // 64 hex chars = 32 bytes
	if k, err := LoadEncryptionKey(hexKey, ""); err != nil || len(k) != 32 {
		t.Errorf("hex key: (%d bytes, %v), want 32", len(k), err)
	}
	// key_file
	dir := t.TempDir()
	kf := filepath.Join(dir, "k.hex")
	if err := os.WriteFile(kf, []byte(hexKey+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if k, err := LoadEncryptionKey("", kf); err != nil || len(k) != 32 {
		t.Errorf("key_file: (%d bytes, %v), want 32", len(k), err)
	}
	// both set -> error; neither -> error; wrong length -> error
	if _, err := LoadEncryptionKey(hexKey, kf); err == nil {
		t.Error("both key and key_file set must error")
	}
	if _, err := LoadEncryptionKey("", ""); err == nil {
		t.Error("no key/key_file must error")
	}
	if _, err := LoadEncryptionKey(strings.Repeat("ab", 16), ""); err == nil {
		t.Error("a 16-byte key must error")
	}
}

func mustEncrypted(t *testing.T, inner KV, key []byte) *Encrypted {
	t.Helper()
	e, err := NewEncrypted(inner, key)
	if err != nil {
		t.Fatal(err)
	}
	return e
}
