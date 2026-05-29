package tool

import (
	"context"
	"sync"
	"testing"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// memKV is a tiny in-memory store.KV for tests (ttl is ignored).
type memKV struct {
	mu sync.Mutex
	m  map[string][]byte
}

func newMemKV() *memKV { return &memKV{m: map[string][]byte{}} }

func (k *memKV) Get(_ context.Context, key string) ([]byte, bool, error) {
	k.mu.Lock()
	defer k.mu.Unlock()
	v, ok := k.m[key]
	return v, ok, nil
}

func (k *memKV) Set(_ context.Context, key string, val []byte, _ time.Duration) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.m[key] = append([]byte(nil), val...)
	return nil
}

func (k *memKV) Del(_ context.Context, key string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	delete(k.m, key)
	return nil
}

var _ store.KV = (*memKV)(nil)

func sampleReq() *provider.CanonicalRequest {
	return &provider.CanonicalRequest{
		Provider: provider.OpenAIChat,
		Model:    "gpt-4o",
		Tenant:   "t1",
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: "weather?"}}},
		},
	}
}

func TestToolPath_StoreLookupRoundTrip(t *testing.T) {
	ctx := context.Background()
	p := New(newMemKV(), time.Minute)

	if p.Name() != cache.PathTool {
		t.Fatalf("Name() = %q, want %q", p.Name(), cache.PathTool)
	}

	req := sampleReq()
	if _, hit, err := p.Lookup(ctx, req); err != nil || hit {
		t.Fatalf("expected clean miss, got hit=%v err=%v", hit, err)
	}

	resp := &provider.CanonicalResponse{
		Model:      "gpt-4o",
		StopReason: "stop",
		Content:    []provider.Block{{Kind: provider.BlockText, Text: "sunny"}},
	}
	if err := p.Store(ctx, req, resp); err != nil {
		t.Fatalf("Store: %v", err)
	}

	got, hit, err := p.Lookup(ctx, req)
	if err != nil || !hit {
		t.Fatalf("expected hit, got hit=%v err=%v", hit, err)
	}
	if len(got.Content) != 1 || got.Content[0].Text != "sunny" {
		t.Fatalf("round-trip mismatch: %+v", got.Content)
	}
}

func TestToolPath_TenantIsolation(t *testing.T) {
	ctx := context.Background()
	p := New(newMemKV(), time.Minute)

	req := sampleReq()
	_ = p.Store(ctx, req, &provider.CanonicalResponse{Model: "gpt-4o", Content: []provider.Block{{Kind: provider.BlockText, Text: "x"}}})

	other := sampleReq()
	other.Tenant = "t2"
	if _, hit, err := p.Lookup(ctx, other); err != nil || hit {
		t.Fatalf("tenant t2 must not hit t1's entry: hit=%v err=%v", hit, err)
	}
}

func TestToolCallKey_OrderInvariant(t *testing.T) {
	ver := ToolVersion([]byte(`{"type":"object"}`))
	a, err := ToolCallKey("search", []byte(`{"q":"x","n":3}`), ver)
	if err != nil {
		t.Fatal(err)
	}
	b, err := ToolCallKey("search", []byte(` { "n" : 3 , "q" : "x" } `), ver)
	if err != nil {
		t.Fatal(err)
	}
	if a != b {
		t.Fatalf("key order / whitespace should not change the key:\n a=%s\n b=%s", a, b)
	}
}

func TestToolCallKey_VersionSensitive(t *testing.T) {
	a, _ := ToolCallKey("search", []byte(`{"q":"x"}`), "v1")
	b, _ := ToolCallKey("search", []byte(`{"q":"x"}`), "v2")
	if a == b {
		t.Fatalf("different tool versions must produce different keys")
	}
}

func TestToolVersion_SchemaSensitive(t *testing.T) {
	if ToolVersion([]byte(`{"a":1}`)) == ToolVersion([]byte(`{"a":2}`)) {
		t.Fatalf("different schemas must produce different versions")
	}
}
