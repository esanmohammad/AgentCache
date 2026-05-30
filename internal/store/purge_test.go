package store

import (
	"context"
	"testing"
)

// fakeSemHook records the prefixes a purge asked it to drop.
type fakeSemHook struct{ prefixes []string }

func (f *fakeSemHook) PurgeNamespacePrefix(prefix string) int {
	f.prefixes = append(f.prefixes, prefix)
	return 0
}

// toolKey / semKey / failKey build a persisted key in each lane's real schema, so
// the purge is tested against the exact formats the cache writes.
func toolKey(tenant, provider, model, hash string) string {
	return tenant + ":tool:" + provider + ":" + model + ":" + hash
}
func semKey(tenant, provider, model, toolset, hash string) string {
	return "sem:" + lenField(tenant) + lenField(provider) + lenField(model) + lenField(toolset) + "#" + hash
}
func failKey(tenant, provider, model, hash string) string {
	return "fail:" + lenField(tenant) + lenField(provider) + lenField(model) + lenField(hash)
}

// TestPurgeTenantIsolation is the cardinal M18 test: PurgeTenant(A) removes ALL of
// A's keys across the tool, semantic, and failure lanes and NOTHING belonging to
// another tenant — including a tenant ("A2") whose name shares A's prefix.
func TestPurgeTenantIsolation(t *testing.T) {
	ctx := context.Background()
	db := openTempBbolt(t) // a real Scanner KV
	put := func(k string) {
		if err := db.Set(ctx, k, []byte("v"), 0); err != nil {
			t.Fatal(err)
		}
	}
	// Tenant A across all three lanes.
	aTool := toolKey("A", "anthropic", "m", "h1")
	aSem := semKey("A", "anthropic", "m", "ts", "h2")
	aFail := failKey("A", "anthropic", "m", "h3")
	put(aTool)
	put(aSem)
	put(aFail)
	// Tenant B (must survive) and tenant "A2" (prefix-shares "A", must survive).
	bTool := toolKey("B", "anthropic", "m", "h")
	bSem := semKey("B", "anthropic", "m", "ts", "h")
	a2Tool := toolKey("A2", "anthropic", "m", "h") // "A2:tool:..." must NOT match "A"
	a2Sem := semKey("A2", "anthropic", "m", "ts", "h")
	put(bTool)
	put(bSem)
	put(a2Tool)
	put(a2Sem)

	sem := &fakeSemHook{}
	p := NewKVPurger(db, sem)
	n, err := p.PurgeTenant(ctx, "A")
	if err != nil {
		t.Fatal(err)
	}
	if n != 3 {
		t.Errorf("PurgeTenant(A) deleted %d keys, want 3 (tool+sem+fail)", n)
	}
	// A's keys gone.
	for _, k := range []string{aTool, aSem, aFail} {
		if _, ok, _ := db.Get(ctx, k); ok {
			t.Errorf("A key survived purge: %q", k)
		}
	}
	// Everyone else intact — the isolation guarantee.
	for _, k := range []string{bTool, bSem, a2Tool, a2Sem} {
		if _, ok, _ := db.Get(ctx, k); !ok {
			t.Errorf("non-A key wrongly purged: %q", k)
		}
	}
	// The semantic in-process purge was asked for A's namespace prefix only.
	if len(sem.prefixes) != 1 || sem.prefixes[0] != lenField("A") {
		t.Errorf("semantic purge prefixes = %v, want [%q]", sem.prefixes, lenField("A"))
	}
}

func TestPurgeRouteScoping(t *testing.T) {
	ctx := context.Background()
	db := openTempBbolt(t)
	put := func(k string) { _ = db.Set(ctx, k, []byte("v"), 0) }
	hit := toolKey("A", "anthropic", "gpt-4", "h1")
	otherModel := toolKey("A", "anthropic", "gpt-4o", "h2") // different model, must survive
	otherProvider := toolKey("A", "openai", "gpt-4", "h3")  // different provider, must survive
	put(hit)
	put(otherModel)
	put(otherProvider)

	p := NewKVPurger(db, nil)
	n, err := p.PurgeRoute(ctx, "A", "anthropic", "gpt-4")
	if err != nil {
		t.Fatal(err)
	}
	if n != 1 {
		t.Errorf("PurgeRoute deleted %d, want 1", n)
	}
	if _, ok, _ := db.Get(ctx, hit); ok {
		t.Error("target route not purged")
	}
	for _, k := range []string{otherModel, otherProvider} {
		if _, ok, _ := db.Get(ctx, k); !ok {
			t.Errorf("a different route was wrongly purged: %q", k)
		}
	}
}

// TestPurgeRejectsColonTenant: a colon in the target tenant would break the
// colon-joined tool-lane prefix isolation (tenantOfKey would mis-attribute), so
// purge refuses it outright — defense in depth on top of the mint-time rejection
// (auth.KeyStore.Put) that prevents a colon tenant from ever existing. Regression
// for the M18 review's cross-tenant-deletion finding.
func TestPurgeRejectsColonTenant(t *testing.T) {
	ctx := context.Background()
	p := NewKVPurger(openTempBbolt(t), nil)
	if _, err := p.PurgeTenant(ctx, "acme:tool:openai"); err == nil {
		t.Error("PurgeTenant must refuse a colon-bearing tenant")
	}
	if _, err := p.PurgeRoute(ctx, "acme:evil", "openai", "gpt4"); err == nil {
		t.Error("PurgeRoute must refuse a colon-bearing tenant")
	}
	// A legitimate colon-free tenant still works (no false refusal).
	if _, err := p.PurgeTenant(ctx, "acme"); err != nil {
		t.Errorf("colon-free tenant must be accepted: %v", err)
	}
}

func TestPurgeKeyAndScanUnsupported(t *testing.T) {
	ctx := context.Background()
	// PurgeKey works on any KV (no Scanner needed).
	fk := newFakeKV()
	_ = fk.Set(ctx, "exact", []byte("v"), 0)
	if err := NewKVPurger(fk, nil).PurgeKey(ctx, "exact"); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := fk.Get(ctx, "exact"); ok {
		t.Error("PurgeKey did not delete")
	}
	// PurgeTenant on a non-Scanner KV reports ErrScanUnsupported (fails safe, no panic).
	if _, err := NewKVPurger(newFakeKV(), nil).PurgeTenant(ctx, "A"); err == nil {
		t.Error("PurgeTenant on a non-Scanner KV should report ErrScanUnsupported")
	}
}

func TestTenantOfKey(t *testing.T) {
	tests := []struct {
		key        string
		wantTenant string
		wantOK     bool
	}{
		{toolKey("acme", "anthropic", "m", "h"), "acme", true},
		{semKey("acme", "anthropic", "m", "ts", "h"), "acme", true},
		{failKey("acme", "anthropic", "m", "h"), "acme", true},
		// A tenant literally named "sem" with a tool key: the length-prefix parse of
		// "tool:..." fails, so it falls back to the first colon segment = "sem".
		{toolKey("sem", "anthropic", "m", "h"), "sem", true},
		// A semantic key for a tenant named "sem".
		{semKey("sem", "anthropic", "m", "ts", "h"), "sem", true},
		{"", "", false},
		{"nocolon", "", false},
	}
	for _, tt := range tests {
		got, ok := tenantOfKey(tt.key)
		if got != tt.wantTenant || ok != tt.wantOK {
			t.Errorf("tenantOfKey(%q) = (%q, %v), want (%q, %v)", tt.key, got, ok, tt.wantTenant, tt.wantOK)
		}
	}
}
