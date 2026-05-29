package auth

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"strings"
	"testing"
)

// expectedTenant recomputes the tenant the way Resolve should, independently of
// the implementation helpers, so the test pins the exact contract:
// "t_" + first 16 hex chars of sha256(key).
func expectedTenant(key string) string {
	sum := sha256.Sum256([]byte(key))
	return "t_" + hex.EncodeToString(sum[:])[:16]
}

func TestPassthroughImplementsResolver(t *testing.T) {
	// Both the value and the pointer returned by NewPassthrough must satisfy
	// Resolver.
	var _ Resolver = Passthrough{}
	var _ Resolver = NewPassthrough()
}

func TestResolveDerivesTenantAndKey(t *testing.T) {
	r := NewPassthrough()

	id, err := r.Resolve("sk-test-123")
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if id.UpstreamKey != "sk-test-123" {
		t.Errorf("UpstreamKey = %q, want %q", id.UpstreamKey, "sk-test-123")
	}
	if want := expectedTenant("sk-test-123"); id.Tenant != want {
		t.Errorf("Tenant = %q, want %q", id.Tenant, want)
	}
	if !strings.HasPrefix(id.Tenant, "t_") {
		t.Errorf("Tenant %q missing %q prefix", id.Tenant, "t_")
	}
	// "t_" (2) + 16 hex chars = 18.
	if len(id.Tenant) != 18 {
		t.Errorf("len(Tenant) = %d, want 18", len(id.Tenant))
	}
}

func TestResolveSameKeySameTenant(t *testing.T) {
	r := NewPassthrough()

	a, err := r.Resolve("sk-abc")
	if err != nil {
		t.Fatalf("Resolve(a): %v", err)
	}
	b, err := r.Resolve("sk-abc")
	if err != nil {
		t.Fatalf("Resolve(b): %v", err)
	}
	if a.Tenant != b.Tenant {
		t.Errorf("same key produced different tenants: %q != %q", a.Tenant, b.Tenant)
	}
}

func TestResolveDifferentKeysDifferentTenants(t *testing.T) {
	r := NewPassthrough()

	a, err := r.Resolve("sk-one")
	if err != nil {
		t.Fatalf("Resolve(one): %v", err)
	}
	b, err := r.Resolve("sk-two")
	if err != nil {
		t.Fatalf("Resolve(two): %v", err)
	}
	if a.Tenant == b.Tenant {
		t.Errorf("different keys produced the same tenant: %q", a.Tenant)
	}
}

func TestResolveBearerSchemeIsStripped(t *testing.T) {
	r := NewPassthrough()

	withScheme, err := r.Resolve("Bearer sk-x")
	if err != nil {
		t.Fatalf("Resolve(\"Bearer sk-x\"): %v", err)
	}
	bare, err := r.Resolve("sk-x")
	if err != nil {
		t.Fatalf("Resolve(\"sk-x\"): %v", err)
	}

	if withScheme.UpstreamKey != "sk-x" {
		t.Errorf("UpstreamKey = %q, want %q (scheme not stripped)", withScheme.UpstreamKey, "sk-x")
	}
	if withScheme != bare {
		t.Errorf("\"Bearer sk-x\" resolved to %+v, want %+v", withScheme, bare)
	}
}

func TestResolveBearerCaseInsensitive(t *testing.T) {
	r := NewPassthrough()

	bare, err := r.Resolve("sk-x")
	if err != nil {
		t.Fatalf("Resolve(\"sk-x\"): %v", err)
	}

	for _, hdr := range []string{"bearer sk-x", "BEARER sk-x", "BeArEr sk-x", "  Bearer   sk-x  "} {
		id, err := r.Resolve(hdr)
		if err != nil {
			t.Fatalf("Resolve(%q): %v", hdr, err)
		}
		if id != bare {
			t.Errorf("Resolve(%q) = %+v, want %+v", hdr, id, bare)
		}
	}
}

func TestResolveEmptyAndWhitespaceError(t *testing.T) {
	r := NewPassthrough()

	cases := []struct {
		name string
		hdr  string
	}{
		{"empty", ""},
		{"spaces", "   "},
		{"tabs and newlines", "\t\n "},
		{"scheme only", "Bearer "},
		{"scheme only no trailing space", "Bearer"}, // no separating space: treated as the key itself
		{"scheme then spaces", "Bearer    "},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			id, err := r.Resolve(tc.hdr)
			if tc.name == "scheme only no trailing space" {
				// "Bearer" with no trailing space is not the "Bearer " scheme;
				// it is itself a (non-empty) credential.
				if err != nil {
					t.Fatalf("Resolve(%q): unexpected error: %v", tc.hdr, err)
				}
				if id.UpstreamKey != "Bearer" {
					t.Errorf("UpstreamKey = %q, want %q", id.UpstreamKey, "Bearer")
				}
				return
			}
			if !errors.Is(err, ErrNoCredentials) {
				t.Errorf("Resolve(%q) error = %v, want ErrNoCredentials", tc.hdr, err)
			}
			if id != (Identity{}) {
				t.Errorf("Resolve(%q) identity = %+v, want zero value", tc.hdr, id)
			}
		})
	}
}

func TestResolveInnerSpacesPreserved(t *testing.T) {
	// Only a single leading "Bearer " scheme is stripped; the key after it is
	// trimmed but its internal characters are preserved verbatim.
	r := NewPassthrough()

	id, err := r.Resolve("Bearer  sk-with-leading-space")
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if id.UpstreamKey != "sk-with-leading-space" {
		t.Errorf("UpstreamKey = %q, want %q", id.UpstreamKey, "sk-with-leading-space")
	}
}
