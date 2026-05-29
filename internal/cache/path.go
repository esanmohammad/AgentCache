// Package cache defines the cache-path contract. Concrete paths live in
// subpackages (coalesce, tool, prefix, semantic). See PLAN.md §6–§7.
package cache

import (
	"context"

	"agentcache/internal/provider"
)

// Mode gates a path per (path, provider, tenant). See PLAN.md §6.
type Mode string

const (
	ModeOff    Mode = "off"    // always forward
	ModeShadow Mode = "shadow" // forward + log divergence
	ModeLive   Mode = "live"   // serve hits at/above threshold
)

// Name identifies a cache path.
type Name string

const (
	PathCoalesce Name = "coalesce"
	PathTool     Name = "tool"
	PathPrefix   Name = "prefix"
	PathSemantic Name = "semantic"
)

// Path is a cross-request cache lane keyed off the canonical request. Coalescing
// (in-flight dedup) is handled separately in the proxy handler via singleflight.
type Path interface {
	Name() Name
	// Lookup attempts to serve req from cache. hit=false is a clean miss.
	Lookup(ctx context.Context, req *provider.CanonicalRequest) (resp *provider.CanonicalResponse, hit bool, err error)
	// Store records resp for future lookups of req.
	Store(ctx context.Context, req *provider.CanonicalRequest, resp *provider.CanonicalResponse) error
}

// Decision is the classifier's verdict for a request.
type Decision struct {
	Path Name
	Mode Mode
	Key  string // optional, for logging/metrics
}
