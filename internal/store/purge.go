package store

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// SemanticPurgeHook drops a tenant's in-process semantic vectors/docs (M18). The
// KV purge removes the stored response bodies; this hook removes the matching
// in-memory vectors so a hydrated vector can never resolve to a purged body. nil
// is fine (no semantic lane to purge).
type SemanticPurgeHook interface {
	PurgeNamespacePrefix(tenantNamespacePrefix string) int
}

// KVPurger performs tenant-, route-, and key-scoped cache invalidation over a
// Scanner-capable KV (M18 admin purge). It NEVER crosses tenants: it scans the
// per-lane prefixes that narrow the candidate set, but a key is deleted ONLY when
// tenantOfKey(key) EXACTLY equals the target tenant — that parse-and-verify is the
// authoritative isolation guard, so even an over-broad prefix scan cannot delete
// another tenant's entry. Deletion goes through kv.Del, which (on Distributed)
// also broadcasts the eviction to peers.
type KVPurger struct {
	kv  KV
	sem SemanticPurgeHook // optional in-process semantic vector purge
}

// NewKVPurger builds a purger over kv (which must implement Scanner for tenant/
// route purges; PurgeKey works on any KV). sem may be nil.
func NewKVPurger(kv KV, sem SemanticPurgeHook) *KVPurger { return &KVPurger{kv: kv, sem: sem} }

// PurgeTenant removes every cache entry for tenant across the tool, semantic, and
// failure lanes, and drops the tenant's in-process semantic vectors. It returns
// the number of KV keys deleted. The cardinal guarantee: it touches no other
// tenant's data.
func (p *KVPurger) PurgeTenant(ctx context.Context, tenant string) (int, error) {
	if err := validPurgeTenant(tenant); err != nil {
		return 0, err
	}
	n, err := p.purgePrefixes(ctx, tenantLanePrefixes(tenant), tenant)
	if p.sem != nil {
		p.sem.PurgeNamespacePrefix(lenField(tenant)) // ns starts with {len}:{tenant}
	}
	return n, err
}

// PurgeRoute removes entries for one (tenant, provider, model) across lanes
// (every tool set, for the semantic lane). Still verified tenant-exact, so it
// never crosses tenants. Returns the number of keys deleted.
func (p *KVPurger) PurgeRoute(ctx context.Context, tenant, provider, model string) (int, error) {
	if err := validPurgeTenant(tenant); err != nil {
		return 0, err
	}
	lp := lenField(tenant) + lenField(provider) + lenField(model)
	prefixes := []string{
		tenant + ":" + "tool" + ":" + provider + ":" + model + ":", // tool lane
		"sem:" + lp,  // semantic: {len}:{tenant}{len}:{provider}{len}:{model}...
		"fail:" + lp, // negative cache
	}
	n, err := p.purgePrefixes(ctx, prefixes, tenant)
	if p.sem != nil {
		p.sem.PurgeNamespacePrefix(lp)
	}
	return n, err
}

// PurgeKey deletes a single exact key (no scan required). It does NOT verify
// tenancy — the caller supplies a fully-formed key — so it is the one purge that
// works without Scanner support, and the one that can touch any tenant's key.
// That is acceptable ONLY because the admin API is gated by a single, fully-trusted
// admin token; if per-tenant/delegated admin scoping is ever added, PurgeKey MUST
// gain a tenantOfKey==caller-tenant check (or be withheld from scoped tokens).
func (p *KVPurger) PurgeKey(ctx context.Context, key string) error {
	return p.kv.Del(ctx, key)
}

// validPurgeTenant rejects an empty tenant and, defensively, a tenant containing
// the cache-key separator ':'. The tool lane joins the tenant by a bare colon, so a
// colon-bearing target would make tenantOfKey mis-attribute (and a tenant-prefix
// scan over-match) another tenant's tool keys. Mint-time validation
// (auth.KeyStore.Put) already blocks such tenants; this is defense in depth at the
// purge boundary, so even a pre-existing colon tenant cannot trigger a cross-tenant
// purge — it simply refuses.
func validPurgeTenant(tenant string) error {
	if tenant == "" {
		return fmt.Errorf("store: purge: empty tenant")
	}
	if strings.Contains(tenant, ":") {
		return fmt.Errorf("store: purge: tenant must not contain ':' (would break tenant-prefix isolation)")
	}
	return nil
}

// purgePrefixes scans each prefix and deletes a key only when it belongs to
// tenant. Deduplicates across prefixes. Requires kv to implement Scanner.
func (p *KVPurger) purgePrefixes(ctx context.Context, prefixes []string, tenant string) (int, error) {
	sc, ok := p.kv.(Scanner)
	if !ok {
		return 0, ErrScanUnsupported
	}
	seen := make(map[string]struct{})
	n := 0
	for _, pfx := range prefixes {
		serr := sc.Scan(ctx, pfx, func(key string) error {
			if _, dup := seen[key]; dup {
				return nil
			}
			t, ok := tenantOfKey(key)
			if !ok || t != tenant { // authoritative isolation guard
				return nil
			}
			seen[key] = struct{}{}
			if derr := p.kv.Del(ctx, key); derr != nil {
				return derr
			}
			n++
			return nil
		})
		if serr != nil && !errors.Is(serr, ErrScanUnsupported) {
			return n, serr
		}
	}
	return n, nil
}

// tenantLanePrefixes returns the per-lane key prefixes under which a tenant's
// entries live. The tool lane is colon-joined tenant-first ({tenant}:...); the
// semantic and failure lanes are length-prefixed ({len}:{tenant}...) behind a
// lane tag. The scan is only a narrowing optimization — tenantOfKey verifies the
// exact tenant, so an imperfect prefix never over-deletes.
func tenantLanePrefixes(tenant string) []string {
	lp := lenField(tenant)
	return []string{
		tenant + ":", // tool (and any future colon-joined, tenant-first lane)
		"sem:" + lp,  // semantic response bodies
		"fail:" + lp, // negative cache (Pattern 6)
	}
}

// lenField encodes one length-prefixed field exactly as keying.ExactKey / nsKey /
// FailureKey do: "{len}:{value}".
func lenField(s string) string { return strconv.Itoa(len(s)) + ":" + s }

// tenantOfKey extracts the tenant a persisted cache key belongs to, parsing each
// documented lane schema. It is the authoritative tenant check for purge. Returns
// ok=false for a key it cannot attribute (which is then never purged — fail safe).
//
//	tool/prefix lanes : {tenant}:{path}:{provider}:{model}:{hash}   (tenant = first segment)
//	semantic          : sem:{len}:{tenant}{len}:{provider}...#{hash}
//	failure (Pattern6): fail:{len}:{tenant}{len}:{provider}...
func tenantOfKey(key string) (string, bool) {
	for _, pfx := range []string{"sem:", "fail:"} {
		if rest, ok := strings.CutPrefix(key, pfx); ok {
			if t, ok := parseLenField(rest); ok {
				return t, true
			}
			// A length-prefix parse failure means this is not really a sem/fail key
			// (e.g. a tool key whose tenant is literally "sem"/"fail"): fall through
			// to the colon-segment rule below.
		}
	}
	if i := strings.IndexByte(key, ':'); i >= 0 {
		return key[:i], true
	}
	return "", false
}

// parseLenField parses a leading "{len}:{value}" and returns value. It validates
// that len is a non-negative integer and that value has exactly that many bytes,
// so a malformed/garbage prefix is rejected rather than mis-parsed.
func parseLenField(s string) (string, bool) {
	i := strings.IndexByte(s, ':')
	if i <= 0 {
		return "", false
	}
	n, err := strconv.Atoi(s[:i])
	if err != nil || n < 0 || i+1+n > len(s) {
		return "", false
	}
	return s[i+1 : i+1+n], true
}
