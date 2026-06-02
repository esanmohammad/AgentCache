package semantic

import (
	"context"
	"strings"

	"agentcache/internal/provider"
)

// ServeVerifier is a second-stage, content-aware SERVE GATE for the semantic lane
// (PLAN_V2 Tier-0 #1). It runs only on a would-be LIVE hit that already cleared the
// cosine threshold (and the negation guard), and decides whether the cached answer
// genuinely applies to the query. It is a VETO: Verify returning false — or an error
// — turns the hit into a MISS, so the request forwards. Because it can only ever
// forward (never serve more), it can never CAUSE a false positive, only prevent one
// — preserving fail-toward-forwarding even if the verifier is wrong or unavailable.
//
// It exists because embedding cosine alone cannot separate entity-swap
// near-duplicates ("capital of Germany" scores >= a genuine reword of "...France");
// a content-aware judge (internal/verify.LLMJudge) catches what cosine cannot.
//
// Implementations must be safe for concurrent use. Verify is on the serve hot path
// (it runs per live hit), so a slow verifier directly adds to hit latency — the
// caller bounds it with the request context.
type ServeVerifier interface {
	// Verify reports whether the cached answer correctly answers query (true => safe
	// to serve). false or a non-nil error => veto (forward).
	Verify(ctx context.Context, query, answer string) (bool, error)
}

// answerText renders a cached response to the plain text a ServeVerifier judges:
// assistant text/reasoning blocks, tool-call names+args, and tool-result content,
// joined in order. It mirrors queryText (which renders the request side).
func answerText(resp *provider.CanonicalResponse) string {
	if resp == nil {
		return ""
	}
	var sb strings.Builder
	for _, b := range resp.Content {
		switch b.Kind {
		case provider.BlockText:
			sb.WriteString(b.Text)
			sb.WriteByte(' ')
		case provider.BlockToolUse:
			sb.WriteString(b.ToolName)
			sb.WriteByte(' ')
			sb.Write(b.Input)
			sb.WriteByte(' ')
		case provider.BlockToolResult:
			sb.WriteString(b.Content)
			sb.WriteByte(' ')
		}
	}
	return strings.TrimSpace(sb.String())
}
