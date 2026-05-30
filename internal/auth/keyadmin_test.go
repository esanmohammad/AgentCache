package auth

import (
	"context"
	"errors"
	"net/http"
	"testing"
)

// TestKeyAdminMintRevokeIsolation proves the runtime Mint/Revoke seam: two minted
// keys resolve to their own tenant and never to each other's, and a revoked key
// stops authenticating (ErrUnknownKey).
func TestKeyAdminMintRevokeIsolation(t *testing.T) {
	ctx := context.Background()
	ks := NewKeyStore(newMemKV())
	a := NewProxyKeyAuth(ks)

	if err := ks.Mint(ctx, "pk_a", "tenant-a", "sk-a", 10); err != nil {
		t.Fatalf("mint a: %v", err)
	}
	if err := ks.Mint(ctx, "pk_b", "tenant-b", "sk-b", 0); err != nil {
		t.Fatalf("mint b: %v", err)
	}

	resolve := func(key string) (string, error) {
		r, _ := http.NewRequest(http.MethodPost, "/v1/messages", nil)
		r.Header.Set("Authorization", "Bearer "+key)
		id, err := a.Authenticate(r)
		return id.Tenant, err
	}

	if tn, err := resolve("pk_a"); err != nil || tn != "tenant-a" {
		t.Fatalf("pk_a resolved to %q, err=%v; want tenant-a", tn, err)
	}
	if tn, err := resolve("pk_b"); err != nil || tn != "tenant-b" {
		t.Fatalf("pk_b resolved to %q, err=%v; want tenant-b", tn, err)
	}

	// Mint must reject a record with no upstream key (would forward the proxy key).
	if err := ks.Mint(ctx, "pk_bad", "tenant-c", "", 0); !errors.Is(err, ErrNoUpstreamKey) {
		t.Fatalf("mint without upstream key: err=%v, want ErrNoUpstreamKey", err)
	}

	// Revoke pk_a -> it no longer authenticates; pk_b is untouched.
	if err := ks.Revoke(ctx, "pk_a"); err != nil {
		t.Fatalf("revoke a: %v", err)
	}
	if _, err := resolve("pk_a"); !errors.Is(err, ErrUnknownKey) {
		t.Fatalf("revoked pk_a: err=%v, want ErrUnknownKey", err)
	}
	if tn, err := resolve("pk_b"); err != nil || tn != "tenant-b" {
		t.Fatalf("pk_b after revoking pk_a resolved to %q, err=%v; want tenant-b", tn, err)
	}
}
