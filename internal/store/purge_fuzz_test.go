package store

import (
	"fmt"
	"strings"
	"testing"
)

// FuzzTenantOfKeyIsolation guards the PURGE attribution boundary: tenantOfKey must
// recover a key's owning tenant EXACTLY, because a tenant-scoped purge deletes a key
// only when its parsed tenant matches the target — a misparse would either delete
// (or spare) the WRONG tenant's data, the worst-case cross-tenant action. It builds
// keys the way the real lanes do and asserts the round-trip for adversarial tenant
// bytes.
func FuzzTenantOfKeyIsolation(f *testing.F) {
	f.Add("alice", "rest-of-key")
	f.Add("", "")
	f.Add("a:b", "x")               // colon-bearing tenant (length-prefixed lanes must still work)
	f.Add("sem", "tool:openai:m:h") // tenant literally "sem" (must not be mis-claimed by the sem: branch)
	f.Add("fail", "x")
	f.Add("3:xy", "garbage") // tenant that looks like a length prefix

	f.Fuzz(func(t *testing.T, tenant, rest string) {
		// Length-prefixed keys: semantic value keys ("sem:") and failure keys ("fail:")
		// embed the tenant as {len}:{tenant}. tenantOfKey must recover it exactly for
		// ANY tenant bytes (colons, digits, empty, unicode) — the length prefix makes
		// the boundary unambiguous.
		for _, pfx := range []string{"sem:", "fail:"} {
			key := pfx + fmt.Sprintf("%d:%s", len(tenant), tenant) + rest
			got, ok := tenantOfKey(key)
			if !ok || got != tenant {
				t.Fatalf("PURGE MISATTRIBUTION (%s): tenant %q -> (%q, %v); a purge would hit the wrong tenant",
					pfx, tenant, got, ok)
			}
		}

		// Colon-joined tool keys ("{tenant}:tool:{provider}:{model}:{hash}") recover the
		// tenant by its first colon-segment, which is exact ONLY for a colon-free tenant
		// — precisely why ':' is rejected in a tenant at the auth boundary (KeyStore.Put
		// / passthrough hex). Verify correctness within that enforced constraint, incl.
		// the tricky case of a tenant literally named "sem"/"fail" (which must fall
		// through the length-prefix branch, not be mis-claimed by it).
		if !strings.ContainsRune(tenant, ':') {
			key := tenant + ":tool:openai-chat:some-model:abc123def456"
			got, ok := tenantOfKey(key)
			if !ok || got != tenant {
				t.Fatalf("PURGE MISATTRIBUTION (tool): tenant %q -> (%q, %v)", tenant, got, ok)
			}
		}
	})
}
