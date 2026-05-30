package redact

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"agentcache/internal/provider"
)

func mustScrubber(t *testing.T) *Scrubber {
	t.Helper()
	s, err := New(true, true, true, true, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestScrubDeterministicAndPatterns(t *testing.T) {
	s := mustScrubber(t)
	in := "reach alice@example.com or +1 555-123-4567, card 4111 1111 1111 1111, ip 10.0.0.1"
	out1 := s.scrub(in)
	out2 := s.scrub(in)
	if out1 != out2 {
		t.Errorf("scrub is not deterministic: %q != %q", out1, out2)
	}
	for _, leak := range []string{"alice@example.com", "555-123-4567", "4111 1111 1111 1111", "10.0.0.1"} {
		if strings.Contains(out1, leak) {
			t.Errorf("PII leaked through scrub: %q still in %q", leak, out1)
		}
	}
}

// TestScrubRequestKeyStability: two requests differing ONLY in PII must scrub to
// byte-identical Raw + block text, so they derive the SAME cache key (the point of
// redaction).
func TestScrubRequestKeyStability(t *testing.T) {
	s := mustScrubber(t)
	mk := func(email string) *provider.CanonicalRequest {
		return &provider.CanonicalRequest{
			Raw:      []byte(`{"messages":[{"role":"user","content":"my email is ` + email + `"}]}`),
			Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Block{{Kind: provider.BlockText, Text: "my email is " + email}}}},
		}
	}
	a := mk("alice@example.com")
	b := mk("bob@elsewhere.org")
	s.ScrubRequest(a)
	s.ScrubRequest(b)
	if !bytes.Equal(a.Raw, b.Raw) {
		t.Errorf("PII-only-different requests must scrub to identical Raw:\n a=%s\n b=%s", a.Raw, b.Raw)
	}
	if a.Messages[0].Content[0].Text != b.Messages[0].Content[0].Text {
		t.Errorf("block text not stabilized: %q vs %q", a.Messages[0].Content[0].Text, b.Messages[0].Content[0].Text)
	}
	if strings.Contains(string(a.Raw), "alice@example.com") {
		t.Error("request Raw still carries PII after scrub")
	}
}

// TestScrubResponseClientFidelity: ScrubResponse returns a scrubbed COPY; the
// original (what the client receives) is never mutated.
func TestScrubResponseClientFidelity(t *testing.T) {
	s := mustScrubber(t)
	orig := &provider.CanonicalResponse{
		Raw:          []byte("we emailed alice@example.com"),
		Content:      []provider.Block{{Kind: provider.BlockText, Text: "we emailed alice@example.com"}},
		StreamChunks: [][]byte{[]byte("data: alice@example.com\n\n")},
	}
	cp := s.ScrubResponse(orig)

	// Original untouched — the client still gets the true upstream bytes.
	if !bytes.Contains(orig.Raw, []byte("alice@example.com")) {
		t.Error("ScrubResponse mutated the original Raw")
	}
	if !strings.Contains(orig.Content[0].Text, "alice@example.com") {
		t.Error("ScrubResponse mutated the original Content")
	}
	if !bytes.Contains(orig.StreamChunks[0], []byte("alice@example.com")) {
		t.Error("ScrubResponse mutated the original StreamChunks")
	}
	// Copy is scrubbed everywhere.
	if bytes.Contains(cp.Raw, []byte("alice@example.com")) {
		t.Error("copy Raw not scrubbed")
	}
	if strings.Contains(cp.Content[0].Text, "alice@example.com") {
		t.Error("copy Content not scrubbed")
	}
	if bytes.Contains(cp.StreamChunks[0], []byte("alice@example.com")) {
		t.Error("copy StreamChunks not scrubbed")
	}
}

func TestNewRejectsBadCustomPattern(t *testing.T) {
	if _, err := New(false, false, false, false, []string{"(unclosed"}, ""); err == nil {
		t.Error("a bad custom regex must fail at construction")
	}
}

func TestNilScrubberIsNoop(t *testing.T) {
	var s *Scrubber // nil
	req := &provider.CanonicalRequest{Raw: []byte("alice@example.com")}
	s.ScrubRequest(req) // must not panic
	if !bytes.Contains(req.Raw, []byte("alice@example.com")) {
		t.Error("nil scrubber should be a no-op")
	}
	if got := s.ScrubResponse(&provider.CanonicalResponse{Raw: []byte("x")}); got == nil || string(got.Raw) != "x" {
		t.Error("nil scrubber ScrubResponse should return resp unchanged")
	}
}

// TestScrubReachesToolFields: PII in tool_use Input and tool_result Content (not
// just Text) must be scrubbed in both request and response. Regression for the M18
// review finding that these PII-dense fields were skipped.
func TestScrubReachesToolFields(t *testing.T) {
	s := mustScrubber(t)
	req := &provider.CanonicalRequest{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Block{
			{Kind: provider.BlockToolUse, Input: []byte(`{"email":"bob@x.com","n":4111111111111111}`)},
			{Kind: provider.BlockToolResult, Content: "result for jane@acme.com"},
		}}},
	}
	s.ScrubRequest(req)
	in := string(req.Messages[0].Content[0].Input)
	if strings.Contains(in, "bob@x.com") {
		t.Errorf("tool_use Input email not scrubbed: %s", in)
	}
	if !json.Valid(req.Messages[0].Content[0].Input) {
		t.Errorf("scrubbed tool_use Input is not valid JSON: %s", in)
	}
	if strings.Contains(req.Messages[0].Content[1].Content, "jane@acme.com") {
		t.Errorf("tool_result Content not scrubbed: %s", req.Messages[0].Content[1].Content)
	}

	resp := &provider.CanonicalResponse{Content: []provider.Block{
		{Kind: provider.BlockToolUse, Input: []byte(`{"to":"dave@example.com"}`)},
		{Kind: provider.BlockToolResult, Content: "emailed erin@example.com"},
	}}
	cp := s.ScrubResponse(resp)
	if strings.Contains(string(cp.Content[0].Input), "dave@example.com") {
		t.Errorf("response tool_use Input not scrubbed: %s", cp.Content[0].Input)
	}
	if strings.Contains(cp.Content[1].Content, "erin@example.com") {
		t.Errorf("response tool_result Content not scrubbed: %s", cp.Content[1].Content)
	}
	// Original untouched.
	if !strings.Contains(string(resp.Content[0].Input), "dave@example.com") {
		t.Error("ScrubResponse mutated the original tool Input")
	}
}

// TestScrubRawStaysValidJSON: scrubbing a body with a bare-number value (a CC-like
// integer) must keep req.Raw VALID JSON (so RawHash keeps full-body fidelity rather
// than silently degrading to CanonicalHash). The number is preserved exactly.
func TestScrubRawStaysValidJSON(t *testing.T) {
	s := mustScrubber(t)
	req := &provider.CanonicalRequest{
		Raw: []byte(`{"max_tokens":1024,"card":4111111111111111,"note":"call alice@example.com"}`),
	}
	s.ScrubRequest(req)
	if !json.Valid(req.Raw) {
		t.Fatalf("scrubbed Raw must stay valid JSON, got: %s", req.Raw)
	}
	if strings.Contains(string(req.Raw), "alice@example.com") {
		t.Errorf("string PII not scrubbed in Raw: %s", req.Raw)
	}
	// The bare number is preserved exactly (UseNumber: no float64 mangling).
	if !strings.Contains(string(req.Raw), "4111111111111111") {
		t.Errorf("bare number not preserved exactly: %s", req.Raw)
	}
}
