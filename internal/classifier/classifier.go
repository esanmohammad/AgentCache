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
// first-match rule set. It is configured once with a per-path mode map and is
// safe for concurrent use: Classify reads the map without mutating it.
type Classifier struct {
	// modes is the per-path mode lookup. A path absent from the map is treated
	// as cache.ModeOff (always forward upstream).
	modes map[cache.Name]cache.Mode
}

// New returns a Classifier that resolves each chosen path's mode from modes. A
// nil map is acceptable and yields cache.ModeOff for every path. The map is
// retained by reference; callers should not mutate it after construction.
func New(modes map[cache.Name]cache.Mode) *Classifier {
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
	if hasTools(req) && recentToolUse(req) {
		return cache.Decision{Path: cache.PathTool, Mode: c.mode(cache.PathTool)}
	}
	return cache.Decision{Path: cache.PathSemantic, Mode: c.mode(cache.PathSemantic)}
}

// mode returns the configured mode for name, or cache.ModeOff when name is not
// present in the mode map (including when the map itself is nil).
func (c *Classifier) mode(name cache.Name) cache.Mode {
	if m, ok := c.modes[name]; ok {
		return m
	}
	return cache.ModeOff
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
