// Package tool implements Pattern 2: the exact tool-result cache (PLAN.md §7.2).
//
// It is a zero-risk, byte-exact cache lane: a tool call with identical inputs
// against an unchanged tool definition always yields the same result, so the
// stored CanonicalResponse can be replayed verbatim. The lane keys off the
// canonical request hash (keying.CanonicalHash) namespaced per tenant, and also
// exposes the per-tool-call helpers (ToolVersion, ToolCallKey) the classifier
// and store layer use to key individual tool invocations.
//
// Args are canonicalized via JCS (RFC 8785) so that semantically identical
// arguments serialized with different key ordering or whitespace collapse to the
// same key. tool_version = SHA256(tool.Schema) auto-invalidates the cache when a
// tool's schema changes.
package tool

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/cache/jcs"
	"agentcache/internal/cache/keying"
	"agentcache/internal/provider"
	"agentcache/internal/store"
)

// Path is the exact tool-result cache, backed by a byte KV.
//
// It implements cache.Path. Name reports cache.PathTool.
type Path struct {
	kv  store.KV
	ttl time.Duration
	// ttlCtl, when set, derives a per-route store TTL from the configured base TTL
	// (M12 adaptive TTL). nil = static ttl. Read-only after wiring.
	ttlCtl cache.TTLController
}

// Compile-time assertion that Path satisfies the cache.Path contract.
var _ cache.Path = (*Path)(nil)

// New returns a tool-result cache backed by kv. Stored entries expire after ttl
// (a non-positive ttl is passed through to kv.Set, which may treat it as "no
// expiry" depending on the backend).
func New(kv store.KV, ttl time.Duration) *Path {
	return &Path{kv: kv, ttl: ttl}
}

// Name reports the cache path identity.
func (p *Path) Name() cache.Name { return cache.PathTool }

// SetTTLController installs an adaptive-TTL controller (M12). It must be called
// during wiring (read-only afterwards, not safe to change concurrently with
// Store). When unset the lane stores with the static configured TTL.
func (p *Path) SetTTLController(c cache.TTLController) { p.ttlCtl = c }

// effectiveTTL returns the per-route TTL for req, falling back to the static
// configured TTL when no controller is wired (the default).
func (p *Path) effectiveTTL(req *provider.CanonicalRequest) time.Duration {
	if p.ttlCtl == nil {
		return p.ttl
	}
	return p.ttlCtl.TTLFor(cache.Route{
		Path: cache.PathTool, Provider: string(req.Provider), Model: req.Model, Tenant: req.Tenant,
	}, p.ttl)
}

// key composes the storage key for req:
//
//	{tenant}:tool:{provider}:{model}:{hash}
//
// where hash = keying.RawHash(req) — the exact-tier key over the full request
// body, so no unmodeled field can cause a false hit. Tenant is first for
// isolation (PLAN.md §8 key schema).
func (p *Path) key(req *provider.CanonicalRequest) (string, error) {
	hash, err := keying.RawHash(req)
	if err != nil {
		return "", fmt.Errorf("tool cache: raw hash: %w", err)
	}
	return fmt.Sprintf("%s:%s:%s:%s:%s",
		req.Tenant, cache.PathTool, req.Provider, req.Model, hash), nil
}

// Lookup attempts to serve req from the cache.
//
// hit=false with a nil error is a clean miss. Real backend or decode failures
// are returned as errors.
func (p *Path) Lookup(ctx context.Context, req *provider.CanonicalRequest) (*provider.CanonicalResponse, bool, error) {
	k, err := p.key(req)
	if err != nil {
		return nil, false, err
	}
	raw, ok, err := p.kv.Get(ctx, k)
	if err != nil {
		return nil, false, fmt.Errorf("tool cache: get %q: %w", k, err)
	}
	if !ok {
		return nil, false, nil
	}
	var resp provider.CanonicalResponse
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, false, fmt.Errorf("tool cache: unmarshal %q: %w", k, err)
	}
	return &resp, true, nil
}

// Store records resp for future lookups of req.
//
// It does not set resp.CreatedUnix; the caller owns that field and is expected
// to have stamped it before calling Store (PLAN.md §4: CreatedUnix is set by the
// caller at store time).
func (p *Path) Store(ctx context.Context, req *provider.CanonicalRequest, resp *provider.CanonicalResponse) error {
	k, err := p.key(req)
	if err != nil {
		return err
	}
	b, err := json.Marshal(resp)
	if err != nil {
		return fmt.Errorf("tool cache: marshal response: %w", err)
	}
	if err := p.kv.Set(ctx, k, b, p.effectiveTTL(req)); err != nil {
		return fmt.Errorf("tool cache: set %q: %w", k, err)
	}
	return nil
}

// ToolVersion returns the hex SHA-256 of a tool's JSON Schema. It is used as the
// tool_version component of a tool-call key so that any change to the schema
// auto-invalidates previously cached results for that tool (PLAN.md §7.2).
//
// A nil/empty schema hashes deterministically to the SHA-256 of the empty byte
// string, so callers get a stable version for schemaless tools.
func ToolVersion(schema []byte) string {
	sum := sha256.Sum256(schema)
	return hex.EncodeToString(sum[:])
}

// ToolCallKey returns the hex SHA-256 of (toolName + jcs(args) + toolVersion),
// the exact-match key for a single tool invocation (PLAN.md §7.2).
//
// args are JCS-canonicalized (RFC 8785) so that arguments differing only in JSON
// object key order or insignificant whitespace produce the same key. toolVersion
// is typically ToolVersion(tool.Schema). Empty args canonicalize to JSON null.
func ToolCallKey(toolName string, args []byte, toolVersion string) (string, error) {
	canon, err := jcs.Canonicalize(args)
	if err != nil {
		return "", fmt.Errorf("tool cache: canonicalize args: %w", err)
	}
	h := sha256.New()
	// Writes to a hash.Hash never error; ignoring the returns is idiomatic.
	h.Write([]byte(toolName))
	h.Write(canon)
	h.Write([]byte(toolVersion))
	return hex.EncodeToString(h.Sum(nil)), nil
}
