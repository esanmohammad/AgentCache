package store

import (
	"context"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"fmt"
	"io"
	"time"
)

// Encrypted is a transparent KV decorator that seals VALUES with AES-256-GCM at
// rest (M18). KEYS pass through unchanged: they are SHA-256 digests / tenant-first
// composite keys that must stay stable for lookup, deterministic coalescing, and
// purge prefixes, and they carry no plaintext payload — encrypting them would
// break all three. Only a durable tier (bbolt / shared Redis) should be wrapped;
// wrapping the in-memory L1 would burn CPU on data that never reaches disk.
//
// On-disk value layout: nonce (gcm.NonceSize bytes) || GCM(ciphertext+tag). Get
// treats ANY value it cannot open — too short, a bad tag (wrong key or corruption),
// or a legacy plaintext value written before encryption was enabled — as a CLEAN
// MISS: it self-heals (the entry is simply re-fetched upstream and re-stored
// sealed), never panics, and never leaks plaintext or key material. Enabling
// encryption therefore invalidates a pre-existing plaintext DB rather than
// corrupting reads (point encryption at a fresh path; see OPERATIONS.md).
type Encrypted struct {
	inner KV
	aead  cipher.AEAD
}

var _ KV = (*Encrypted)(nil)

// NewEncrypted wraps inner, sealing values under key, which must be exactly 32
// bytes (AES-256).
func NewEncrypted(inner KV, key []byte) (*Encrypted, error) {
	if len(key) != 32 {
		return nil, fmt.Errorf("store: encryption key must be 32 bytes (AES-256), got %d", len(key))
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, fmt.Errorf("store: aes cipher: %w", err)
	}
	aead, err := cipher.NewGCM(block)
	if err != nil {
		return nil, fmt.Errorf("store: gcm: %w", err)
	}
	return &Encrypted{inner: inner, aead: aead}, nil
}

// Get fetches and opens the value. A value that cannot be opened is a clean miss.
func (e *Encrypted) Get(ctx context.Context, key string) ([]byte, bool, error) {
	sealed, ok, err := e.inner.Get(ctx, key)
	if err != nil || !ok {
		return nil, ok, err
	}
	ns := e.aead.NonceSize()
	if len(sealed) < ns {
		return nil, false, nil // too short to be ciphertext → clean miss (self-heal)
	}
	nonce, ct := sealed[:ns], sealed[ns:]
	plain, oerr := e.aead.Open(nil, nonce, ct, nil)
	if oerr != nil {
		// Bad tag (wrong key / corruption) or legacy plaintext → clean miss.
		return nil, false, nil
	}
	return plain, true, nil
}

// Set seals val with a fresh random nonce and stores nonce||ciphertext.
func (e *Encrypted) Set(ctx context.Context, key string, val []byte, ttl time.Duration) error {
	nonce := make([]byte, e.aead.NonceSize())
	if _, err := io.ReadFull(rand.Reader, nonce); err != nil {
		return fmt.Errorf("store: gcm nonce: %w", err)
	}
	// Seal appends the ciphertext+tag to the nonce prefix, so the stored value is
	// self-describing: nonce || ciphertext. Each Set uses a unique nonce.
	sealed := e.aead.Seal(nonce, nonce, val, nil)
	return e.inner.Set(ctx, key, sealed, ttl)
}

// Del removes key (keys are unencrypted, so this is a straight forward).
func (e *Encrypted) Del(ctx context.Context, key string) error { return e.inner.Del(ctx, key) }

// Scan forwards to the inner store if it supports enumeration (keys are
// plaintext, so a prefix scan works through the encryption layer unchanged).
func (e *Encrypted) Scan(ctx context.Context, prefix string, fn func(key string) error) error {
	if s, ok := e.inner.(Scanner); ok {
		return s.Scan(ctx, prefix, fn)
	}
	return ErrScanUnsupported
}
