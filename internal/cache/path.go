// Package cache defines the cache-path contract. Concrete paths live in
// subpackages (coalesce, tool, prefix, semantic). See PLAN.md §6–§7.
package cache

import (
	"context"
	"time"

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

// Scored is an optional Path capability: it reports the retrieval confidence of
// the candidate it would serve, even when that candidate is below the live serve
// threshold. The shadow/learning subsystem (PLAN.md §10) uses this score to
// calibrate thresholds and to compare a would-be hit against the real upstream
// response. Exact lanes with no meaningful similarity score need not implement it.
type Scored interface {
	Path
	// LookupScored returns the best candidate for req, its retrieval score (e.g.
	// cosine similarity), and whether any candidate exists. Unlike Lookup it does
	// NOT apply the serve threshold: hadCandidate reports whether the lane found
	// anything at all, and resp/score describe that best candidate so a shadow
	// comparison can be made regardless of the live gate.
	LookupScored(ctx context.Context, req *provider.CanonicalRequest) (resp *provider.CanonicalResponse, score float64, hadCandidate bool, err error)
}

// Decision is the classifier's verdict for a request.
type Decision struct {
	Path Name
	Mode Mode
	Key  string // optional, for logging/metrics
}

// Route describes the unit a per-entry TTL decision is scoped to. It mirrors
// shadow.Route but lives here so cache lanes can consult a TTL seam without
// importing shadow (shadow already imports cache; the reverse would cycle).
type Route struct {
	Path     Name
	Provider string
	Model    string
	Tenant   string
}

// TTLController derives a per-route store TTL from a lane's configured base TTL
// (M12 adaptive TTL, PLAN.md §10). Implementations MUST fail safe: return base
// unchanged when there is insufficient evidence to shrink it. A nil controller
// means "use the static configured TTL". Implemented by shadow.Engine. A TTL is
// a duration, never part of a key, so it has no tenant-isolation surface.
type TTLController interface {
	TTLFor(route Route, base time.Duration) time.Duration
}
