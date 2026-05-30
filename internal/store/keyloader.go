package store

import (
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"os"
	"strings"
)

// LoadEncryptionKey resolves a 32-byte AES-256 key from either an inline value or
// a key_file path (M18). Each source accepts the key as 64 hex chars or as
// standard base64 that decodes to 32 bytes. Whitespace is trimmed. The key bytes
// are NEVER logged or echoed in an error. Exactly one of inline / keyFile may be
// set.
func LoadEncryptionKey(inline, keyFile string) ([]byte, error) {
	raw := strings.TrimSpace(inline)
	if keyFile != "" {
		if raw != "" {
			return nil, fmt.Errorf("store: set either encryption key or key_file, not both")
		}
		b, err := os.ReadFile(keyFile)
		if err != nil {
			return nil, fmt.Errorf("store: read encryption key_file: %w", err)
		}
		raw = strings.TrimSpace(string(b))
	}
	if raw == "" {
		return nil, fmt.Errorf("store: encryption enabled but no key or key_file provided")
	}
	key, err := decodeEncryptionKey(raw)
	if err != nil {
		return nil, err // never includes the key material
	}
	if len(key) != 32 {
		return nil, fmt.Errorf("store: encryption key must decode to 32 bytes (AES-256), got %d", len(key))
	}
	return key, nil
}

// decodeEncryptionKey accepts 64 hex chars or base64-std. It returns a generic
// error on failure (the key bytes/string are never included).
func decodeEncryptionKey(s string) ([]byte, error) {
	if len(s) == 64 {
		if b, err := hex.DecodeString(s); err == nil {
			return b, nil
		}
	}
	if b, err := base64.StdEncoding.DecodeString(s); err == nil {
		return b, nil
	}
	return nil, fmt.Errorf("store: encryption key must be 64 hex chars or base64 decoding to 32 bytes")
}
