// Package classifier performs ordered, first-match cache-path selection for an
// inbound canonical request. For this milestone it chooses between exactly two
// lanes: the tool path (cache.PathTool) and the semantic path
// (cache.PathSemantic). See PLAN.md §6–§7.
//
// The selection is deliberately cheap and side-effect free: it inspects only
// the shape of the request (declared tools and the trailing message) and never
// touches the cache backends. The resulting cache.Decision carries the chosen
// path and its configured mode; the cache key is filled in downstream and is
// left empty here.
package classifier

import (
	"agentcache/internal/cache"
	"agentcache/internal/provider"
)

// Classifier maps a canonical request to a cache.Decision using an ordered,
// first-match rule set. It is configured once with a runtime mode registry and
// is safe for concurrent use: Classify only reads the registry.
type Classifier struct {
	// modes resolves the effective mode for the chosen (path, provider, tenant)
	// route. Drift auto-demote and the dashboard mutate it at runtime, so the
	// classifier must consult it per request rather than caching a static map.
	modes *cache.Modes
}

// New returns a Classifier that resolves each chosen path's mode from the given
// registry per (path, provider, tenant). A nil registry yields cache.ModeOff for
// every route.
func New(modes *cache.Modes) *Classifier {
	return &Classifier{modes: modes}
}

// Classify selects a cache path for req using a first-match rule:
//
//  1. If the request declares tools (len(req.Tools) > 0) and the conversation
//     shows recent tool activity (the last non-system message contains a
//     tool_use or tool_result block), choose cache.PathTool.
//  2. Otherwise choose cache.PathSemantic.
//
// The Decision's Mode is the configured mode for the chosen path, defaulting to
// cache.ModeOff when the path has no entry in the mode map. The Key field is
// left empty; it is populated by the caller after path-specific keying.
func (c *Classifier) Classify(req *provider.CanonicalRequest) cache.Decision {
	path := cache.PathSemantic
	if hasTools(req) && recentToolUse(req) {
		path = cache.PathTool
	}
	return cache.Decision{Path: path, Mode: c.mode(path, req)}
}

// mode returns the effective mode for the chosen path on req's route, or
// cache.ModeOff when no registry is configured.
func (c *Classifier) mode(name cache.Name, req *provider.CanonicalRequest) cache.Mode {
	if c.modes == nil {
		return cache.ModeOff
	}
	var prov, tenant string
	if req != nil {
		prov, tenant = string(req.Provider), req.Tenant
	}
	return c.modes.Mode(name, prov, tenant)
}

// hasTools reports whether the request declares at least one tool. A nil request
// is treated as having no tools.
func hasTools(req *provider.CanonicalRequest) bool {
	return req != nil && len(req.Tools) > 0
}

// recentToolUse reports whether the last non-system message in the conversation
// contains a tool_use or tool_result block. System content lives in
// CanonicalRequest.System and is not part of Messages, so the trailing message
// is the most recent conversational turn. A nil request or one with no qualifying
// message returns false.
func recentToolUse(req *provider.CanonicalRequest) bool {
	if req == nil {
		return false
	}
	for i := len(req.Messages) - 1; i >= 0; i-- {
		msg := req.Messages[i]
		if msg.Role == provider.RoleSystem {
			continue
		}
		// First non-system message scanning from the end: this is the "last
		// non-system message". Inspect its blocks and stop regardless of result.
		for _, b := range msg.Content {
			if b.Kind == provider.BlockToolUse || b.Kind == provider.BlockToolResult {
				return true
			}
		}
		return false
	}
	return false
}
