package auth

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"agentcache/internal/store"
)

// ErrUnknownKey is returned by a proxy-key Authenticator when the presented
// credential is not a minted proxy key.
var ErrUnknownKey = errors.New("auth: unknown proxy key")

// ErrNoUpstreamKey is returned when a minted proxy key resolves to a record with
// no upstream credential. Authentication then FAILS CLOSED: the request is
// rejected rather than forwarded with the client's proxy key (which would leak
// the proxy key upstream). It signals operator misconfiguration, not a bad
// client credential.
var ErrNoUpstreamKey = errors.New("auth: proxy key record has no upstream key")

// ErrTenantHasColon rejects a tenant id containing the cache-key separator ':'.
// A colon-bearing tenant would break tenant-prefix purge isolation on the
// colon-joined tool lane (see store.tenantOfKey). Passthrough tenants are hex, so
// this only constrains operator-minted proxy-key tenants.
var ErrTenantHasColon = errors.New("auth: tenant must not contain ':'")

// Record is what a minted proxy key maps to (PLAN.md §12). A proxy key is issued
// by the operator (or the dashboard) and handed to a tenant; the proxy resolves
// it to the tenant's cache partition, the real upstream provider credential to
// forward, and the tenant's request quota.
type Record struct {
	Tenant      string `json:"tenant"`
	UpstreamKey string `json:"upstream_key"`
	// QuotaPerMin is the tenant's request budget per minute; 0 means unlimited.
	QuotaPerMin int `json:"quota_per_min,omitempty"`
}

// Authenticator resolves an inbound HTTP request to an Identity, or returns an
// error to reject it. Implementations must be safe for concurrent use.
type Authenticator interface {
	Authenticate(r *http.Request) (Identity, error)
}

// PassthroughAuth is the zero-config Authenticator for single-tenant
// deployments: the client's provider credential is forwarded upstream verbatim
// and the tenant is derived from it (so the same key always maps to the same
// cache partition). It needs no key store and imposes no quota.
type PassthroughAuth struct{}

var _ Authenticator = PassthroughAuth{}

// Authenticate derives the tenant from the request's provider credential.
func (PassthroughAuth) Authenticate(r *http.Request) (Identity, error) {
	cred := CredentialFromRequest(r)
	if cred == "" {
		return Identity{}, ErrNoCredentials
	}
	// UpstreamKey == the client credential, so the forward path leaves it
	// untouched; QuotaPerMin 0 means no quota in passthrough mode.
	return Identity{Tenant: TenantFromKey(cred), UpstreamKey: cred}, nil
}

// PassthroughAuthWithQuota is passthrough auth that ALSO imposes a per-tenant
// request budget (M20). It is the only difference from PassthroughAuth: the
// resolved Identity carries PerMin as its QuotaPerMin, so the handler's limiter
// throttles each tenant (a tenant in passthrough is the hash of its provider
// key). PerMin<=0 is unlimited — making the zero value behave exactly like
// PassthroughAuth.
type PassthroughAuthWithQuota struct {
	PerMin int
}

var _ Authenticator = PassthroughAuthWithQuota{}

// Authenticate derives the tenant from the credential and attaches the per-minute
// request budget.
func (p PassthroughAuthWithQuota) Authenticate(r *http.Request) (Identity, error) {
	cred := CredentialFromRequest(r)
	if cred == "" {
		return Identity{}, ErrNoCredentials
	}
	return Identity{Tenant: TenantFromKey(cred), UpstreamKey: cred, QuotaPerMin: p.PerMin}, nil
}

// KeyStore persists proxyKey -> Record in a store.KV (bbolt locally, Redis in a
// cluster), so minted keys survive restarts and, in distributed mode, are shared
// across instances. The raw proxy key is never used as the storage key — only
// its SHA-256 digest is — so a dump of the backend does not reveal usable keys.
type KeyStore struct {
	kv store.KV
}

// NewKeyStore builds a key store over kv.
func NewKeyStore(kv store.KV) *KeyStore { return &KeyStore{kv: kv} }

// storeKey is the backend key for a proxy key: a fixed prefix plus the hex
// SHA-256 of the proxy key, so the plaintext key is not recoverable from the
// backend and arbitrary key bytes cannot collide with another namespace.
func storeKey(proxyKey string) string {
	sum := sha256.Sum256([]byte(proxyKey))
	return "pk:" + hex.EncodeToString(sum[:])
}

// Put stores (or replaces) the record for proxyKey.
func (s *KeyStore) Put(ctx context.Context, proxyKey string, rec Record) error {
	if proxyKey == "" {
		return errors.New("auth: empty proxy key")
	}
	// A record with no upstream credential is invalid: it could only ever lead to
	// the client's proxy key being forwarded upstream. Reject it at mint time.
	if rec.UpstreamKey == "" {
		return ErrNoUpstreamKey
	}
	// The tenant must not contain ':' — it is the cache-key separator. The tool-lane
	// storage key joins the tenant by a bare colon ({tenant}:tool:...), so a
	// colon-bearing tenant would make a tenant-prefix purge scan mis-attribute
	// another tenant's keys (the length-prefixed semantic/failure lanes are immune,
	// but the tool lane is not). Rejecting ':' at mint time keeps the first-colon
	// segment an injective tenant identity. Passthrough tenants are hex and never
	// contain ':'. See store.tenantOfKey / KVPurger.
	if strings.Contains(rec.Tenant, ":") {
		return ErrTenantHasColon
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("auth: marshal record: %w", err)
	}
	// Minted keys do not expire (ttl 0); revoke explicitly with Delete.
	if err := s.kv.Set(ctx, storeKey(proxyKey), b, 0); err != nil {
		return fmt.Errorf("auth: store proxy key: %w", err)
	}
	return nil
}

// Get returns the record for proxyKey. ok is false when the key is unknown.
func (s *KeyStore) Get(ctx context.Context, proxyKey string) (Record, bool, error) {
	if proxyKey == "" {
		return Record{}, false, nil
	}
	raw, ok, err := s.kv.Get(ctx, storeKey(proxyKey))
	if err != nil {
		return Record{}, false, fmt.Errorf("auth: load proxy key: %w", err)
	}
	if !ok {
		return Record{}, false, nil
	}
	var rec Record
	if err := json.Unmarshal(raw, &rec); err != nil {
		return Record{}, false, fmt.Errorf("auth: unmarshal record: %w", err)
	}
	return rec, true, nil
}

// Delete revokes proxyKey.
func (s *KeyStore) Delete(ctx context.Context, proxyKey string) error {
	if proxyKey == "" {
		return nil
	}
	if err := s.kv.Del(ctx, storeKey(proxyKey)); err != nil {
		return fmt.Errorf("auth: delete proxy key: %w", err)
	}
	return nil
}

// ProxyKeyAuth authenticates the client-supplied credential as a minted proxy
// key, resolving it to the tenant + real upstream key + quota via a KeyStore.
type ProxyKeyAuth struct {
	store *KeyStore
}

var _ Authenticator = (*ProxyKeyAuth)(nil)

// NewProxyKeyAuth builds a proxy-key Authenticator over the given store.
func NewProxyKeyAuth(s *KeyStore) *ProxyKeyAuth { return &ProxyKeyAuth{store: s} }

// Store exposes the backing key store so the dashboard can mint/revoke keys.
func (a *ProxyKeyAuth) Store() *KeyStore { return a.store }

// Authenticate resolves the proxy key. A missing credential is ErrNoCredentials;
// an unrecognised one is ErrUnknownKey (both map to 401 at the proxy). The
// returned UpstreamKey is the real provider credential the proxy substitutes
// before forwarding.
func (a *ProxyKeyAuth) Authenticate(r *http.Request) (Identity, error) {
	cred := CredentialFromRequest(r)
	if cred == "" {
		return Identity{}, ErrNoCredentials
	}
	rec, ok, err := a.store.Get(r.Context(), cred)
	if err != nil {
		return Identity{}, err
	}
	if !ok {
		return Identity{}, ErrUnknownKey
	}
	// Fail closed: a record with no upstream key must never forward the client's
	// proxy key upstream (KeyStore.Put rejects such records, but a key written by
	// another path or a future store could still surface one).
	if rec.UpstreamKey == "" {
		return Identity{}, ErrNoUpstreamKey
	}
	return Identity{Tenant: rec.Tenant, UpstreamKey: rec.UpstreamKey, QuotaPerMin: rec.QuotaPerMin}, nil
}

// InjectCredential rewrites the upstream provider credential the proxy forwards,
// replacing whatever value the client sent (its proxy key) with upstreamKey (the
// real provider key). It overwrites EVERY credential slot the client populated —
// Authorization bearer, x-api-key, x-goog-api-key, and the ?key= query — not just
// the first. This is a tenant-isolation requirement: a client (or an SDK/proxy
// chain) may place the same credential in more than one slot, and rewriting only
// the first would forward the tenant's proxy key upstream in the others, leaking
// it. It returns queryChanged=true when the ?key= slot was rewritten so the
// caller re-encodes the query. When the client populated no recognised slot it
// defaults to an Authorization bearer header.
func InjectCredential(header http.Header, q url.Values, upstreamKey string) (queryChanged bool) {
	found := false
	if stripBearer(header.Get("Authorization")) != "" {
		header.Set("Authorization", "Bearer "+upstreamKey)
		found = true
	}
	if strings.TrimSpace(header.Get("x-api-key")) != "" {
		header.Set("x-api-key", upstreamKey)
		found = true
	}
	if strings.TrimSpace(header.Get("x-goog-api-key")) != "" {
		header.Set("x-goog-api-key", upstreamKey)
		found = true
	}
	if q != nil && strings.TrimSpace(q.Get("key")) != "" {
		q.Set("key", upstreamKey)
		found = true
		queryChanged = true
	}
	if !found {
		header.Set("Authorization", "Bearer "+upstreamKey)
	}
	return queryChanged
}
