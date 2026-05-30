// Package validity gates which upstream responses are safe to CACHE (PLAN_V2
// M15). A cache stores an answer and replays it to every identical request for
// the full TTL — so a response that is partial, refused, empty, or a soft error
// must never be cached, or one bad answer poisons the cache. The gate runs on
// every successful (2xx, parseable) upstream response BEFORE Store; a rejected
// response is still forwarded to the client (it was a fresh upstream answer) but
// not stored. The failure mode is forward-uncached — never a wrong served answer.
package validity

import (
	"regexp"
	"strings"

	"agentcache/internal/provider"
)

// Gate decides whether a canonical response may be cached. Each flag turns on one
// rejection rule; all-false admits everything (equivalent to no gate).
type Gate struct {
	RejectEmptyContent bool
	RejectTruncated    bool
	RejectSafety       bool
	RejectSoftError    bool
}

// New builds a Gate with the given rules.
func New(rejectEmpty, rejectTruncated, rejectSafety, rejectSoftError bool) *Gate {
	return &Gate{
		RejectEmptyContent: rejectEmpty,
		RejectTruncated:    rejectTruncated,
		RejectSafety:       rejectSafety,
		RejectSoftError:    rejectSoftError,
	}
}

// softErrorRe matches the JSON key shapes providers use when they wrap a failure
// in an HTTP 200 body (LiteLLM-style gateways, content-filter feedback). It is
// anchored to top-level error/feedback KEYS, not free text, so a legitimate
// answer that merely contains the word "error" is not falsely rejected.
var softErrorRe = regexp.MustCompile(`(?i)"errors?"\s*:\s*[\{\[]|"error"\s*:\s*"|"block_?reason"|"prompt_?feedback"`)

// Cacheable reports whether resp is safe to cache, and a short reason when not.
// A nil response is never cacheable.
func (g *Gate) Cacheable(resp *provider.CanonicalResponse) (ok bool, reason string) {
	if resp == nil {
		return false, "nil"
	}
	if g.RejectEmptyContent && !hasContent(resp.Content) {
		return false, "empty_content"
	}
	if g.RejectTruncated && resp.StopReason == "length" {
		return false, "truncated"
	}
	if g.RejectSafety && resp.StopReason == "safety" {
		return false, "safety"
	}
	if g.RejectSoftError && len(resp.Raw) > 0 && softErrorRe.Match(resp.Raw) {
		return false, "soft_error"
	}
	return true, ""
}

// hasContent reports whether resp carries usable assistant output: any tool_use
// block, or a text/reasoning block with non-whitespace text. An empty or
// whitespace-only completion is nothing worth pinning for a TTL.
func hasContent(blocks []provider.Block) bool {
	for _, b := range blocks {
		switch b.Kind {
		case provider.BlockToolUse:
			return true
		case provider.BlockText, provider.BlockReasoning:
			if strings.TrimSpace(b.Text) != "" {
				return true
			}
		}
	}
	return false
}
