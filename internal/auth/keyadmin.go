package auth

import "context"

// Mint and Revoke adapt KeyStore to the dashboard.KeyAdmin seam (M13) so the
// dashboard can manage proxy keys at runtime without importing the auth package's
// Record type. Mint reuses Put (which rejects an empty upstream key, so a minted
// record can never forward the client's proxy key upstream); Revoke reuses
// Delete. These give KeyStore.Delete and ProxyKeyAuth.Store() their first runtime
// callers.

// Mint stores (or replaces) a proxy-key record. An empty key/tenant is rejected
// by the dashboard handler before this is called; an empty upstreamKey is
// rejected here by Put (ErrNoUpstreamKey).
func (s *KeyStore) Mint(ctx context.Context, key, tenant, upstreamKey string, quotaPerMin int) error {
	return s.Put(ctx, key, Record{Tenant: tenant, UpstreamKey: upstreamKey, QuotaPerMin: quotaPerMin})
}

// Revoke deletes a proxy-key record. In distributed mode KeyStore writes go
// through the shared KV, whose Del broadcasts an invalidation so peers evict the
// key from their L1 (subject to the documented eventual-consistency window).
func (s *KeyStore) Revoke(ctx context.Context, key string) error {
	return s.Delete(ctx, key)
}
