package shadow

import (
	"bytes"
	"encoding/json"
	"strings"

	"agentcache/internal/cache/jcs"
	"agentcache/internal/provider"
)

// CanonicalComparator is the default Comparator (PLAN.md §10). It answers the
// only question that matters for divergence accounting: would serving the
// cached response in place of the real upstream response have been correct?
//
// "Correct" here means semantically equivalent, not byte-identical. Two real
// upstream calls for the same prompt routinely differ in ways that have nothing
// to do with the answer — token usage, the echoed model id, tool-call ids,
// timestamps, raw wire framing, even reasoning traces and incidental
// whitespace. Treating those as divergences would poison the shadow sample and
// make every learned threshold and drift signal meaningless. So this comparator
// deliberately ignores all of them and compares only the parts a downstream
// agent actually consumes: the stop reason and the ordered, reasoning-stripped
// sequence of answer blocks.
//
// CanonicalComparator carries no state and is therefore trivially safe for
// concurrent use.
type CanonicalComparator struct{}

// Compile-time proof that CanonicalComparator satisfies the Comparator contract
// other shadow components (the divergence logger, drift detector) depend on.
var _ Comparator = CanonicalComparator{}

// Match reports whether the cached response would have been a correct
// substitute for the real upstream response.
//
// Nil handling mirrors "absence of an answer": two absent responses are
// trivially equivalent, but an absent cached response can never stand in for a
// present real one (or vice versa), so exactly one nil is never a match.
//
// When both are present, Match requires (1) equal normalized StopReason and
// (2) an element-wise equal normalized block sequence. The block sequence is
// normalized by dropping BlockReasoning entirely — reasoning is the model's
// scratch work, not the answer (Pattern 4), and two correct answers may reason
// differently or not expose reasoning at all. The remaining blocks are compared
// in order with kind-specific, non-semantic-tolerant rules.
func (CanonicalComparator) Match(cached, real *provider.CanonicalResponse) bool {
	if cached == nil || real == nil {
		// Both nil -> equivalent; exactly one nil -> not.
		return cached == nil && real == nil
	}

	// StopReason is pre-normalized by the adapters to one of
	// stop|tool_use|length|safety, so a plain string compare is sufficient and
	// avoids re-deriving normalization rules here.
	if cached.StopReason != real.StopReason {
		return false
	}

	cb := answerBlocks(cached.Content)
	rb := answerBlocks(real.Content)
	if len(cb) != len(rb) {
		// A differing count of meaningful (non-reasoning) blocks is a genuine
		// structural divergence: the cached answer is missing or has extra
		// content the real one does not, so it could not be served safely.
		return false
	}
	for i := range cb {
		if !blocksMatch(cb[i], rb[i]) {
			return false
		}
	}
	return true
}

// answerBlocks projects a response's content onto the sequence that determines
// the answer, dropping BlockReasoning entirely (Pattern 4). It returns a new
// slice rather than mutating the input so callers' CanonicalResponses are left
// untouched — these may be shared store entries.
func answerBlocks(blocks []provider.Block) []provider.Block {
	out := make([]provider.Block, 0, len(blocks))
	for _, b := range blocks {
		if b.Kind == provider.BlockReasoning {
			continue
		}
		out = append(out, b)
	}
	return out
}

// blocksMatch compares two already-reasoning-stripped blocks for semantic
// equivalence using kind-specific rules. ToolID is never compared: provider
// tool-call ids are nondeterministic and carry no semantic weight.
func blocksMatch(c, r provider.Block) bool {
	if c.Kind != r.Kind {
		return false
	}
	switch c.Kind {
	case provider.BlockText:
		// Minor formatting drift (trailing newlines, doubled spaces, reflowed
		// whitespace) is an acceptable match; only meaningful text changes are
		// not. Collapsing whitespace captures exactly that tolerance.
		return collapse(c.Text) == collapse(r.Text)

	case provider.BlockToolUse:
		// A tool call is correct iff it targets the same tool with the same
		// arguments. Arguments are compared through JCS so key-order and
		// whitespace differences in the JSON do not count as divergences.
		if c.ToolName != r.ToolName {
			return false
		}
		return inputsMatch(c.Input, r.Input)

	case provider.BlockToolResult:
		// Tool results are textual payloads plus an error flag; both must agree.
		return collapse(c.Content) == collapse(r.Content) && c.IsError == r.IsError

	default:
		// Unknown / future kinds: compare conservatively on the fields that
		// could plausibly carry meaning, so an unrecognized kind never silently
		// matches on omission alone.
		return collapse(c.Text) == collapse(r.Text) &&
			c.ToolName == r.ToolName &&
			c.IsError == r.IsError
	}
}

// inputsMatch compares two tool-argument payloads for semantic JSON equality.
// It canonicalizes both through JCS so reordered keys and reformatted
// whitespace match. If either side fails to canonicalize (malformed or
// non-JSON input we still want to compare deterministically), it falls back to
// raw byte equality — strictly conservative, never a false match.
func inputsMatch(c, r json.RawMessage) bool {
	cc, cerr := jcs.Canonicalize(c)
	rc, rerr := jcs.Canonicalize(r)
	if cerr != nil || rerr != nil {
		return bytes.Equal(c, r)
	}
	return bytes.Equal(cc, rc)
}

// collapse normalizes whitespace so that text differing only in insignificant
// whitespace compares equal: runs of any whitespace become a single space and
// leading/trailing whitespace is dropped (strings.Fields semantics). This is
// the formatting tolerance that lets two equivalent answers match despite
// reflow or stray newlines.
func collapse(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
