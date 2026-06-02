package bench

import (
	"testing"

	"agentcache/internal/auth"
)

// isolationCreds is a spread of credentials used by the isolation property tests,
// including a colon-bearing and a unicode one — the auth boundary normalizes every
// credential to a hex tenant, so even these yield safe, distinct, colon-free tenants.
var isolationCreds = []string{"sk-tenant-A", "sk-tenant-B", "sk-tenant-C", "sk-tenant-D", "sk-we:ird", "sk-uni-é-x"}

// isolationProperty drives the FULL stack (passthrough auth tenant derivation ->
// classifier -> the live lane) and asserts the cardinal invariant end to end: a
// response stored under one tenant is NEVER served to another. For each distinct
// workload body it picks an owning credential, stores under it (miss), confirms the
// owner's exact repeat hits (precondition: the entry exists), then confirms EVERY
// other tenant misses the same body.
func isolationProperty(t *testing.T, w Workload, threshold float64) {
	t.Helper()
	up := NewUpstream(w, 0)
	defer up.Close()
	run := NewAgentCache(up, threshold)
	defer run.Close()

	// De-duplicate sample bodies (workloads repeat bodies; we want each distinct once).
	seen := map[string]bool{}
	var bodies [][]byte
	for _, s := range w.Samples {
		if !seen[string(s.Body)] {
			seen[string(s.Body)] = true
			bodies = append(bodies, s.Body)
		}
	}
	if len(bodies) < 4 {
		t.Fatalf("workload too small to test isolation: %d distinct bodies", len(bodies))
	}

	for i, body := range bodies {
		owner := isolationCreds[i%len(isolationCreds)]
		run.HitAs(owner, body) // first call: store under owner (miss)
		if !run.HitAs(owner, body) {
			t.Fatalf("precondition failed: owner %q exact repeat should hit (body %d)", owner, i)
		}
		for _, other := range isolationCreds {
			if other == owner {
				continue
			}
			if run.HitAs(other, body) {
				t.Fatalf("TENANT ISOLATION BREACH: body %d owned by %q was served to %q", i, owner, other)
			}
		}
	}
}

// TestTenantIsolationProperty_DistinctTenants is a guard for the property tests: the
// credentials must derive DISTINCT, non-empty tenants, else the isolation assertions
// would be vacuous (a "miss" could be trivially guaranteed by colliding tenants).
func TestTenantIsolationProperty_DistinctTenants(t *testing.T) {
	seen := map[string]string{}
	for _, c := range isolationCreds {
		ten := auth.TenantFromKey(c)
		if ten == "" {
			t.Fatalf("credential %q derived an empty tenant", c)
		}
		if prev, ok := seen[ten]; ok {
			t.Fatalf("credentials %q and %q collide to tenant %q — the isolation property would be vacuous", prev, c, ten)
		}
		seen[ten] = c
	}
}

// TestTenantIsolationProperty_ToolLane exercises the exact (tool) lane: keys are
// byte-exact and tenant-first, so isolation is purely structural.
func TestTenantIsolationProperty_ToolLane(t *testing.T) {
	isolationProperty(t, GenToolExact(7, 12, 1), 0.95)
}

// TestTenantIsolationProperty_SemanticLane exercises the semantic lane: each tenant
// has its OWN per-namespace vector + BM25 index, so a cross-tenant lookup cannot even
// see the entry. A strict threshold keeps distinct intents from intra-tenant matching.
func TestTenantIsolationProperty_SemanticLane(t *testing.T) {
	isolationProperty(t, GenSemantic(7, 12, 1), 0.95)
}
