// Package redact provides default-off, deterministic PII scrubbing at the cache
// Store boundary (M18). It exists so a deployer can cache aggressively without
// persisting personal data: the request is scrubbed BEFORE keying (so two requests
// differing only in PII share a cache key) and the response is scrubbed in a
// STORE-ONLY copy (so the client still receives the true upstream bytes, but the
// cache never holds PII).
//
// Redaction is DETERMINISTIC — the same input always yields the same output, hence
// a stable key — and it is LOSSY: it changes the keyspace (PII-distinct requests
// collide) and a served cached response carries placeholders, not the original
// caller's values. It is therefore off by default and opt-in per deployment.
package redact

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"

	"agentcache/internal/provider"
)

// Redactor scrubs PII from requests and responses. A nil Redactor is a no-op
// (callers guard for nil), so wiring is optional everywhere.
type Redactor interface {
	// ScrubRequest scrubs PII from req IN PLACE — its Raw body bytes and the text of
	// its System/Messages blocks — so a key derived afterward reflects the scrubbed
	// form. Must be called BEFORE keying. The upstream request (a separate snapshot)
	// is NOT affected, so the provider still sees the true request.
	ScrubRequest(req *provider.CanonicalRequest)
	// ScrubResponse returns a scrubbed COPY of resp (Raw, StreamChunks, and block
	// text) suitable for storing. The input is never mutated, so the client still
	// gets the true upstream bytes. A nil resp returns nil.
	ScrubResponse(resp *provider.CanonicalResponse) *provider.CanonicalResponse
}

// Default PII patterns. Deliberately conservative/anchored to limit collateral
// matches in structured bodies. All are case-insensitive where relevant.
var (
	emailRe = regexp.MustCompile(`[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}`)
	// E.164-ish and common separated forms; requires 10+ digits to avoid matching
	// short integers like token counts.
	phoneRe = regexp.MustCompile(`\+?\d[\d\-\s().]{8,}\d`)
	// 13–16 digit card numbers, optionally separated by spaces/dashes in groups.
	ccRe = regexp.MustCompile(`\b(?:\d[ \-]?){13,16}\b`)
	// IPv4 dotted-quad.
	ipRe = regexp.MustCompile(`\b(?:\d{1,3}\.){3}\d{1,3}\b`)
)

const defaultPlaceholder = "[REDACTED]"

// Scrubber is the default Redactor: a fixed, ordered set of regex replacements
// with a constant placeholder. Ordering is fixed (built-ins then custom in config
// order) so output is deterministic.
type Scrubber struct {
	patterns    []*regexp.Regexp
	placeholder string
}

var _ Redactor = (*Scrubber)(nil)

// New builds a Scrubber. The four booleans enable the built-in email/phone/credit-
// card/IPv4 patterns; custom is a list of additional regexes (compiled here, so a
// bad pattern fails at construction, not at request time). placeholder defaults to
// "[REDACTED]" when empty.
func New(emails, phones, creditCards, ips bool, custom []string, placeholder string) (*Scrubber, error) {
	if placeholder == "" {
		placeholder = defaultPlaceholder
	}
	var pats []*regexp.Regexp
	if emails {
		pats = append(pats, emailRe)
	}
	if phones {
		pats = append(pats, phoneRe)
	}
	if creditCards {
		pats = append(pats, ccRe)
	}
	if ips {
		pats = append(pats, ipRe)
	}
	for _, c := range custom {
		re, err := regexp.Compile(c)
		if err != nil {
			return nil, fmt.Errorf("redact: invalid custom pattern %q: %w", c, err)
		}
		pats = append(pats, re)
	}
	return &Scrubber{patterns: pats, placeholder: placeholder}, nil
}

// scrub applies every pattern in order to a plain string. Deterministic.
func (s *Scrubber) scrub(text string) string {
	for _, re := range s.patterns {
		text = re.ReplaceAllString(text, s.placeholder)
	}
	return text
}

// scrubJSON scrubs PII inside a JSON document by walking it and scrubbing only
// STRING leaf values, then re-marshalling — so the result stays VALID JSON and
// numbers are preserved exactly (json.Number via UseNumber, no float64 precision
// loss). This is what keeps a scrubbed req.Raw canonicalizable (RawHash keeps its
// full-body fidelity instead of silently falling back to CanonicalHash) and reaches
// PII nested in tool_use arguments. If raw is not valid JSON, it falls back to a
// plain-string scrub so non-JSON payloads (e.g. SSE chunks) are still scrubbed.
// Deterministic: string leaves scrub identically and json.Marshal sorts map keys.
func (s *Scrubber) scrubJSON(raw []byte) []byte {
	if len(raw) == 0 {
		return raw
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return []byte(s.scrub(string(raw)))
	}
	out, err := json.Marshal(s.scrubValue(v))
	if err != nil {
		return []byte(s.scrub(string(raw)))
	}
	return out
}

// scrubValue recursively scrubs string leaves; numbers (json.Number), bools, and
// null pass through untouched.
func (s *Scrubber) scrubValue(v any) any {
	switch t := v.(type) {
	case string:
		return s.scrub(t)
	case map[string]any:
		for k, val := range t {
			t[k] = s.scrubValue(val)
		}
		return t
	case []any:
		for i, val := range t {
			t[i] = s.scrubValue(val)
		}
		return t
	default:
		return v
	}
}

func (s *Scrubber) ScrubRequest(req *provider.CanonicalRequest) {
	if s == nil || req == nil {
		return
	}
	if len(req.Raw) > 0 {
		req.Raw = s.scrubJSON(req.Raw) // JSON-aware: stays valid so RawHash keeps fidelity
	}
	scrubBlocks(s, req.System)
	for i := range req.Messages {
		scrubBlocks(s, req.Messages[i].Content)
	}
}

func (s *Scrubber) ScrubResponse(resp *provider.CanonicalResponse) *provider.CanonicalResponse {
	if s == nil || resp == nil {
		return resp
	}
	cp := *resp // shallow copy; we rebuild every field we mutate so the original is untouched
	if len(resp.Raw) > 0 {
		cp.Raw = s.scrubJSON(resp.Raw) // canonical JSON body — keep it valid
	}
	if len(resp.StreamChunks) > 0 {
		// SSE wire chunks ("data: {...}\n\n") are not standalone JSON documents, so
		// scrub them as raw strings.
		cp.StreamChunks = make([][]byte, len(resp.StreamChunks))
		for i, ch := range resp.StreamChunks {
			cp.StreamChunks[i] = []byte(s.scrub(string(ch)))
		}
	}
	if len(resp.Content) > 0 {
		cp.Content = make([]provider.Block, len(resp.Content))
		copy(cp.Content, resp.Content)
		for i := range cp.Content {
			scrubBlockFields(s, &cp.Content[i])
		}
	}
	return &cp
}

// scrubBlocks scrubs every PII-bearing field of each block in place: Text and
// Content (tool_result payload) as strings, and Input (tool_use args) as JSON.
func scrubBlocks(s *Scrubber, blocks []provider.Block) {
	for i := range blocks {
		scrubBlockFields(s, &blocks[i])
	}
}

// scrubBlockFields scrubs Text, Content, and Input of a single block. These are
// the PII-dense fields in agent workloads (tool calls carry structured user data),
// so leaving them unscrubbed would persist PII in the stored response and the
// in-memory semantic corpus (which embeds Content/Input via queryText).
func scrubBlockFields(s *Scrubber, b *provider.Block) {
	if b.Text != "" {
		b.Text = s.scrub(b.Text)
	}
	if b.Content != "" {
		b.Content = s.scrub(b.Content)
	}
	if len(b.Input) > 0 {
		b.Input = s.scrubJSON(b.Input)
	}
}
