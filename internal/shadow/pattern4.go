package shadow

import "agentcache/internal/provider"

// Pattern 4 — reasoning normalization (PLAN.md §10).
//
// Reasoning traces (Anthropic `thinking`, OpenAI `reasoning`/`reasoning_details`,
// Gemini "thought" parts) are the model's scratch work, not its answer. They are
// nondeterministic across otherwise-identical calls, so if they participated in
// cache keying or response comparison they would bust every cache and poison
// every shadow sample. AgentCache therefore strips reasoning from the KEYING
// canonical form and from divergence comparison, while always storing and
// replaying the FULL response so a served hit is byte-identical to a real one.
//
// The mechanism is spread across the layers that need it:
//   - Adapters parse provider reasoning into BlockReasoning (so it is modelled,
//     then strippable, rather than silently lost).
//   - keying drops BlockReasoning from the canonical hash.
//   - The semantic query text ignores reasoning blocks.
//   - CanonicalComparator drops reasoning before comparing answers.
//
// StripReasoning is the shared, explicit form of that rule for callers that want
// a reasoning-free CanonicalRequest (e.g. for logging a normalized key form or
// for Pattern 5 decision keying). It is pure: the input request and its block
// slices are never mutated.

// StripReasoning returns a shallow copy of req whose System and per-message
// content have every BlockReasoning removed. Slices are freshly allocated so the
// caller's request (which may be a shared store entry) is left untouched. A nil
// req returns nil.
func StripReasoning(req *provider.CanonicalRequest) *provider.CanonicalRequest {
	if req == nil {
		return nil
	}
	out := *req // copy value fields (Provider, Model, Params, Tenant, Raw, ...)
	out.System = withoutReasoning(req.System)
	if len(req.Messages) > 0 {
		msgs := make([]provider.Message, len(req.Messages))
		for i, m := range req.Messages {
			msgs[i] = provider.Message{Role: m.Role, Content: withoutReasoning(m.Content)}
		}
		out.Messages = msgs
	}
	return &out
}

// withoutReasoning returns a new slice containing every non-reasoning block of
// in, in order. It returns nil when in is empty or contains only reasoning, so
// the result round-trips through equality checks predictably.
func withoutReasoning(in []provider.Block) []provider.Block {
	if len(in) == 0 {
		return nil
	}
	out := make([]provider.Block, 0, len(in))
	for _, b := range in {
		if b.Kind == provider.BlockReasoning {
			continue
		}
		out = append(out, b)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
