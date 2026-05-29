package shadow

import "agentcache/internal/provider"

// Pattern 5 — tool-selection caching (PLAN.md §10).
//
// At an agent's decision point the model is shown a goal and a set of tools and
// must pick which tool (if any) to call. That decision is highly cacheable:
// the same goal against the same tools usually yields the same call. Pattern 5
// caches it as (goal embedding, tool-set) → decision and ships LIVE, but only
// under the M6 safety apparatus:
//
//   - Retrieval is the semantic tier, so a decision is served only when the goal
//     is similar enough (cosine ≥ threshold). The threshold is the LEARNED one
//     (Engine.ThresholdForReq wired via semantic.SetThresholdFunc), calibrated to
//     >99.5% match — so a goal that is merely vaguely similar falls below the bar
//     and is never served a possibly-wrong tool. This is the "wrong-tool below
//     threshold never served" guarantee.
//   - The corpus is namespaced by the available tool set (keying.ToolSetHash,
//     folded into the semantic nsKey), so a decision is structurally unreachable
//     when a different tool set is on offer — a second, independent guard against
//     recommending a tool the caller cannot invoke.
//   - A permanent shadow sample is retained on the live route and the drift
//     detector auto-demotes it to shadow if the served decisions start diverging
//     from real upstream decisions. Decisions are compared with the
//     CanonicalComparator, whose tool-call equality is JCS-canonicalized
//     (Pattern 2) so argument key-order/whitespace noise is not counted as drift.
//
// Pattern 5 needs no dedicated cache path: it is the semantic path applied to
// tool-selection requests, which the classifier already routes there (they
// declare tools but show no recent tool activity — the model is about to choose).
// This file provides the predicate used to recognise and meter those requests.

// IsToolSelection reports whether req is a tool-selection decision point: it
// offers at least one tool and its most recent non-system turn is NOT itself a
// tool_use/tool_result (which would mean the model is mid tool-loop rather than
// choosing). It mirrors the classifier's tool-vs-semantic split from the
// tool-selection side and is used for Pattern 5 metrics and gating decisions.
func IsToolSelection(req *provider.CanonicalRequest) bool {
	if req == nil || len(req.Tools) == 0 {
		return false
	}
	for i := len(req.Messages) - 1; i >= 0; i-- {
		m := req.Messages[i]
		if m.Role == provider.RoleSystem {
			continue
		}
		for _, b := range m.Content {
			if b.Kind == provider.BlockToolUse || b.Kind == provider.BlockToolResult {
				return false // mid tool-loop, not a selection point
			}
		}
		return true // tools available and the latest turn is a plain goal/turn
	}
	return true // tools available, no conversational turn yet
}
