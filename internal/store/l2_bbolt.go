package store

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"time"

	bolt "go.etcd.io/bbolt"
)

var _ Scanner = (*Bbolt)(nil)

// bboltBucket is the single bucket all cache entries live in.
var bboltBucket = []byte("cache")

// Persisted-value header layout (M22.2):
//
//	[0]      1-byte format version
//	[1:9]    8-byte big-endian Unix-nanosecond expiry (0 = never)
//	[9:]     the payload verbatim
//
// The leading version byte lets a future on-disk format change (encryption, a
// CanonicalResponse schema change, a new TTL encoding) be detected on read: a
// value whose version does not match bboltFormatVersion is treated as a CLEAN
// MISS and lazily reclaimed — the same self-healing behavior as an expired entry
// or an undecryptable encrypted value. So bumping the format invalidates old
// entries safely (they re-populate) rather than mis-parsing them. Operators who
// want a hard cutover should point at a fresh DB path; the version byte is the
// soft, automatic guard. Pre-M22.2 entries (8-byte header, no version byte) do
// not match version 1 — their first byte is the high byte of a Unix-nano expiry
// (~0x17) or 0x00 for "never", never 0x01 — so they are reclaimed as stale.
const (
	bboltFormatVersion byte = 1
	bboltVersionLen         = 1
	bboltExpiryLen          = 8
	bboltHeaderLen          = bboltVersionLen + bboltExpiryLen // 9
)

// Bbolt is an L2 (on-disk) KV store backed by go.etcd.io/bbolt. It persists the
// cache across process restarts and serves as the durable tier behind the
// in-memory L1 store. bbolt has no native TTL, so each value is prefixed with an
// 8-byte big-endian Unix-nanosecond expiry that is checked on Get and lazily
// reclaimed on read. See PLAN.md §8.
type Bbolt struct {
	db *bolt.DB
}

// Compile-time assertion that *Bbolt satisfies the KV interface.
var _ KV = (*Bbolt)(nil)

// OpenBbolt opens (creating if necessary) the bbolt database file at path and
// ensures the cache bucket exists. The returned *Bbolt must be closed with
// Close when no longer needed.
func OpenBbolt(path string) (*Bbolt, error) {
	db, err := bolt.Open(path, 0o600, &bolt.Options{Timeout: time.Second})
	if err != nil {
		return nil, fmt.Errorf("store: open bbolt %q: %w", path, err)
	}
	if err := db.Update(func(tx *bolt.Tx) error {
		_, berr := tx.CreateBucketIfNotExists(bboltBucket)
		return berr
	}); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("store: create bucket %q: %w", bboltBucket, err)
	}
	return &Bbolt{db: db}, nil
}

// Close releases the underlying database file.
func (b *Bbolt) Close() error {
	return b.db.Close()
}

// Get returns the value stored under key. ok is false if the key is absent or
// has expired. Expired entries are deleted lazily on a best-effort basis (a
// failure to delete is ignored and does not affect the miss result).
func (b *Bbolt) Get(ctx context.Context, key string) (val []byte, ok bool, err error) {
	if err = ctx.Err(); err != nil {
		return nil, false, err
	}

	var reclaim bool // expired OR a foreign/old format version: clean miss + lazy delete
	err = b.db.View(func(tx *bolt.Tx) error {
		bkt := tx.Bucket(bboltBucket)
		if bkt == nil {
			return nil
		}
		raw := bkt.Get([]byte(key))
		if raw == nil || len(raw) < bboltHeaderLen {
			return nil
		}
		if raw[0] != bboltFormatVersion {
			// A value written in a different on-disk format: treat as a clean miss and
			// reclaim it, so a format bump self-heals instead of mis-parsing the bytes.
			reclaim = true
			return nil
		}
		expiry := int64(binary.BigEndian.Uint64(raw[bboltVersionLen:bboltHeaderLen]))
		if expiry != 0 && time.Now().UnixNano() > expiry {
			reclaim = true
			return nil
		}
		// Copy the payload: the slice returned by bbolt is only valid for the
		// lifetime of the transaction.
		payload := raw[bboltHeaderLen:]
		val = make([]byte, len(payload))
		copy(val, payload)
		ok = true
		return nil
	})
	if err != nil {
		return nil, false, fmt.Errorf("store: bbolt get %q: %w", key, err)
	}
	if reclaim {
		// Best-effort lazy reclaim; ignore any error.
		_ = b.Del(ctx, key)
		return nil, false, nil
	}
	return val, ok, nil
}

// Set stores val under key with the given TTL. A ttl <= 0 means the entry never
// expires. The value is persisted with an 8-byte big-endian expiry header.
func (b *Bbolt) Set(ctx context.Context, key string, val []byte, ttl time.Duration) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	var expiry int64
	if ttl > 0 {
		expiry = time.Now().Add(ttl).UnixNano()
	}

	buf := make([]byte, bboltHeaderLen+len(val))
	buf[0] = bboltFormatVersion
	binary.BigEndian.PutUint64(buf[bboltVersionLen:bboltHeaderLen], uint64(expiry))
	copy(buf[bboltHeaderLen:], val)

	if err := b.db.Update(func(tx *bolt.Tx) error {
		bkt := tx.Bucket(bboltBucket)
		if bkt == nil {
			return fmt.Errorf("bucket %q missing", bboltBucket)
		}
		return bkt.Put([]byte(key), buf)
	}); err != nil {
		return fmt.Errorf("store: bbolt set %q: %w", key, err)
	}
	return nil
}

// Scan calls fn for every key with the given prefix, in byte-sorted order, using
// a bbolt cursor Seek (O(matches), not a full-bucket scan). It collects matching
// keys under the read transaction and invokes fn AFTER the transaction closes, so
// fn may safely call back into the store (e.g. Del) without a nested-transaction
// deadlock. Expiry is not evaluated here — purge wants every key for the prefix,
// expired or not. Returns ErrScanUnsupported's siblings as plain errors from fn.
func (b *Bbolt) Scan(ctx context.Context, prefix string, fn func(key string) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var keys []string
	err := b.db.View(func(tx *bolt.Tx) error {
		bkt := tx.Bucket(bboltBucket)
		if bkt == nil {
			return nil
		}
		c := bkt.Cursor()
		p := []byte(prefix)
		for k, _ := c.Seek(p); k != nil && bytes.HasPrefix(k, p); k, _ = c.Next() {
			keys = append(keys, string(k)) // copy out (k is tx-scoped)
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("store: bbolt scan %q: %w", prefix, err)
	}
	for _, k := range keys {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := fn(k); err != nil {
			return err
		}
	}
	return nil
}

// Del removes key. Deleting a missing key is not an error.
func (b *Bbolt) Del(ctx context.Context, key string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := b.db.Update(func(tx *bolt.Tx) error {
		bkt := tx.Bucket(bboltBucket)
		if bkt == nil {
			return nil
		}
		return bkt.Delete([]byte(key))
	}); err != nil {
		return fmt.Errorf("store: bbolt del %q: %w", key, err)
	}
	return nil
}
