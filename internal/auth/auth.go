// Package auth resolves an inbound request's identity (tenant + upstream key)
// from the HTTP Authorization header.
//
// AgentCache is a caching proxy in front of LLM provider APIs. In the simplest
// (single-tenant) deployment there is no key store: the operator points the
// proxy at a provider, hands it their provider key via the client's
// Authorization header, and the proxy forwards that same key upstream. The
// Passthrough resolver implements exactly this "passthrough" model — it derives
// a stable tenant identifier directly from the upstream key so per-tenant cache
// partitioning works without any external configuration.
package auth

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/url"
	"strings"
)

// ErrNoCredentials is returned when the Authorization header is empty (or
// contains only a scheme/whitespace) and therefore yields no usable key.
var ErrNoCredentials = errors.New("auth: no credentials in authorization header")

// tenantHexLen is the number of leading hex characters of the key's SHA-256
// digest used to build the tenant identifier. 16 hex chars = 64 bits, which is
// ample to avoid collisions across the small number of keys a single proxy
// instance ever sees while keeping the identifier short and log-friendly.
const tenantHexLen = 16

// tenantPrefix is prepended to every derived tenant identifier so tenant IDs
// are visually distinct and namespaced.
const tenantPrefix = "t_"

// Identity is the result of resolving an inbound request.
//
// Tenant is a stable, opaque identifier used to partition cache entries and
// metrics. UpstreamKey is the provider credential to forward on the proxied
// request.
type Identity struct {
	// Tenant is the per-tenant cache/metrics partition key. For the
	// passthrough resolver it is deterministically derived from UpstreamKey,
	// so the same key always maps to the same tenant.
	Tenant string
	// UpstreamKey is the provider API key to send upstream.
	UpstreamKey string
	// QuotaPerMin is the tenant's per-minute request budget; 0 means unlimited.
	// Passthrough leaves it 0; proxy-keys mode populates it from the key's Record.
	QuotaPerMin int
}

// Resolver turns a raw HTTP Authorization header value into an Identity.
//
// Implementations must be safe for concurrent use: the proxy calls Resolve on
// every request from many goroutines.
type Resolver interface {
	// Resolve parses the given Authorization header value and returns the
	// associated Identity. It returns an error (e.g. ErrNoCredentials) when no
	// usable credential is present.
	Resolve(authorizationHeader string) (Identity, error)
}

// Passthrough is a zero-config Resolver that treats the credential in the
// Authorization header as the upstream provider key and derives the tenant
// from it. It needs no key store, making it the default for single-tenant
// deployments.
type Passthrough struct{}

// Compile-time assertion that Passthrough satisfies Resolver. The contract
// pins the value (non-pointer) receiver form, so assert on the value type.
var _ Resolver = Passthrough{}

// NewPassthrough returns a ready-to-use Passthrough resolver.
func NewPassthrough() *Passthrough {
	return &Passthrough{}
}

// Resolve strips a leading case-insensitive "Bearer " scheme and surrounding
// whitespace from authorizationHeader, treats the remainder as the upstream
// key, and derives a deterministic tenant from it.
//
// The tenant is tenantPrefix + the first tenantHexLen hex characters of
// SHA-256(key). Identical keys therefore always resolve to identical tenants,
// and "Bearer sk-x" resolves identically to a bare "sk-x".
//
// If the resulting key is empty (header blank, whitespace-only, or just the
// scheme), Resolve returns ErrNoCredentials.
func (Passthrough) Resolve(authorizationHeader string) (Identity, error) {
	key := extractKey(authorizationHeader)
	if key == "" {
		return Identity{}, ErrNoCredentials
	}
	return Identity{
		Tenant:      deriveTenant(key),
		UpstreamKey: key,
	}, nil
}

// extractKey trims whitespace, removes a leading case-insensitive "Bearer "
// scheme if present, and trims again so the returned key never carries the
// scheme or stray spaces.
func extractKey(authorizationHeader string) string {
	// Trim only LEADING whitespace, so a trailing space after the scheme stays
	// observable: it distinguishes "Bearer " (the scheme with no key -> empty)
	// from the bare token "Bearer" (which is itself a credential).
	s := strings.TrimLeft(authorizationHeader, " \t\r\n")
	const scheme = "bearer"
	// The scheme is only recognized when "bearer" is followed by a whitespace
	// separator; this both preserves the bare "Bearer" token and avoids
	// truncating a key that merely begins with "bearer" (e.g. "bearerXYZ").
	if len(s) > len(scheme) && strings.EqualFold(s[:len(scheme)], scheme) {
		if c := s[len(scheme)]; c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			return strings.TrimSpace(s[len(scheme):])
		}
	}
	// No scheme separator: the whole trimmed value is the key.
	return strings.TrimSpace(s)
}

// deriveTenant returns tenantPrefix + the first tenantHexLen hex characters of
// SHA-256(key). The caller must ensure key is non-empty.
func deriveTenant(key string) string {
	return TenantFromKey(key)
}

// TenantFromKey derives a stable, opaque tenant identifier from an upstream
// credential: tenantPrefix + the first tenantHexLen hex chars of SHA-256(key).
// The same key always maps to the same tenant. It returns "" for an empty key.
func TenantFromKey(key string) string {
	if key == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(key))
	return tenantPrefix + hex.EncodeToString(sum[:])[:tenantHexLen]
}

// CredentialFromRequest extracts the upstream provider credential from wherever
// the provider places it, so passthrough works across all wire protocols:
//
//   - Authorization: Bearer <key>  (OpenAI chat + responses)
//   - x-api-key: <key>             (Anthropic)
//   - x-goog-api-key: <key> or ?key=<key>  (Gemini)
//
// It returns "" when no credential is present.
func CredentialFromRequest(r *http.Request) string {
	if h := r.Header.Get("Authorization"); h != "" {
		if k := stripBearer(h); k != "" {
			return k
		}
	}
	if k := strings.TrimSpace(r.Header.Get("x-api-key")); k != "" {
		return k
	}
	if k := strings.TrimSpace(r.Header.Get("x-goog-api-key")); k != "" {
		return k
	}
	if r.URL != nil {
		return CredentialFromQuery(r.URL.Query())
	}
	return ""
}

// CredentialFromQuery returns the Gemini "key" query parameter, trimmed.
func CredentialFromQuery(q url.Values) string {
	return strings.TrimSpace(q.Get("key"))
}

// stripBearer removes a leading case-insensitive "Bearer " scheme; if no scheme
// separator is present the trimmed value is returned as-is.
func stripBearer(h string) string {
	s := strings.TrimLeft(h, " \t\r\n")
	const scheme = "bearer"
	if len(s) > len(scheme) && strings.EqualFold(s[:len(scheme)], scheme) {
		if c := s[len(scheme)]; c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			return strings.TrimSpace(s[len(scheme):])
		}
	}
	return strings.TrimSpace(s)
}
