package provider

import (
	"encoding/json"
	"testing"
)

// decodeAnthropicRoot decodes an injected outbound body into a generic map so
// tests can assert structural placement of cache_control without depending on
// JSON key order (map re-marshalling sorts keys).
func decodeAnthropicRoot(t *testing.T, b []byte) map[string]json.RawMessage {
	t.Helper()
	var root map[string]json.RawMessage
	if err := json.Unmarshal(b, &root); err != nil {
		t.Fatalf("output is not valid JSON: %v\n%s", err, b)
	}
	return root
}

// lastBlockCacheControl returns the cache_control marker on the last element of a
// JSON block array (system or message content), or nil if the field is missing,
// not an array, empty, or the last block carries no cache_control.
func lastBlockCacheControl(t *testing.T, field json.RawMessage) map[string]any {
	t.Helper()
	var arr []map[string]json.RawMessage
	if err := json.Unmarshal(field, &arr); err != nil {
		t.Fatalf("field is not a block array: %v\n%s", err, field)
	}
	if len(arr) == 0 {
		return nil
	}
	cc, ok := arr[len(arr)-1]["cache_control"]
	if !ok {
		return nil
	}
	var m map[string]any
	if err := json.Unmarshal(cc, &m); err != nil {
		t.Fatalf("cache_control is not an object: %v", err)
	}
	return m
}

func TestAnthropicInjectStringSystem(t *testing.T) {
	raw := []byte(`{"model":"claude-3-5-sonnet-20241022","system":"long stable preamble","messages":[{"role":"user","content":"hi"}]}`)
	out := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 12)

	root := decodeAnthropicRoot(t, out)
	cc := lastBlockCacheControl(t, root["system"])
	if cc == nil {
		t.Fatalf("string system was not converted to a cache_control-bearing block array: %s", out)
	}
	if cc["type"] != "ephemeral" {
		t.Errorf("cache_control type = %v, want ephemeral", cc["type"])
	}
	// The original system text must survive the string->array conversion.
	var sys []map[string]any
	_ = json.Unmarshal(root["system"], &sys)
	if len(sys) != 1 || sys[0]["text"] != "long stable preamble" || sys[0]["type"] != "text" {
		t.Errorf("converted system block lost its text/type: %s", root["system"])
	}
}

func TestAnthropicInjectArraySystemLastBlock(t *testing.T) {
	raw := []byte(`{"model":"m","system":[{"type":"text","text":"a"},{"type":"text","text":"b"}],"messages":[]}`)
	out := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 20)

	root := decodeAnthropicRoot(t, out)
	// cache_control lands on the LAST system block, not the first.
	var sys []map[string]json.RawMessage
	if err := json.Unmarshal(root["system"], &sys); err != nil {
		t.Fatalf("system not an array: %v", err)
	}
	if len(sys) != 2 {
		t.Fatalf("system block count changed: %d", len(sys))
	}
	if _, ok := sys[0]["cache_control"]; ok {
		t.Errorf("cache_control wrongly placed on the FIRST system block")
	}
	if _, ok := sys[1]["cache_control"]; !ok {
		t.Errorf("cache_control missing from the LAST system block: %s", root["system"])
	}
	// The original blocks' text is preserved.
	if string(sys[0]["text"]) != `"a"` || string(sys[1]["text"]) != `"b"` {
		t.Errorf("system block text mutated: %s", root["system"])
	}
}

func TestAnthropicInjectFallsBackToFirstMessage(t *testing.T) {
	// No system field: the marker falls back to the first message's content.
	raw := []byte(`{"model":"m","messages":[{"role":"user","content":"a long stable user preamble"},{"role":"assistant","content":"ok"}]}`)
	out := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 25)

	root := decodeAnthropicRoot(t, out)
	var msgs []map[string]json.RawMessage
	if err := json.Unmarshal(root["messages"], &msgs); err != nil {
		t.Fatalf("messages not an array: %v", err)
	}
	if len(msgs) != 2 {
		t.Fatalf("message count changed: %d", len(msgs))
	}
	// First message's string content wrapped into a cache_control-bearing block.
	if cc := lastBlockCacheControl(t, msgs[0]["content"]); cc == nil {
		t.Errorf("first message content not marked: %s", msgs[0]["content"])
	}
	// The SECOND message is untouched (still a plain string).
	if string(msgs[1]["content"]) != `"ok"` {
		t.Errorf("second message content was modified: %s", msgs[1]["content"])
	}
}

func TestAnthropicInjectArrayMessageContentLastBlock(t *testing.T) {
	raw := []byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]}]}`)
	out := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 30)

	root := decodeAnthropicRoot(t, out)
	var msgs []map[string]json.RawMessage
	_ = json.Unmarshal(root["messages"], &msgs)
	var content []map[string]json.RawMessage
	if err := json.Unmarshal(msgs[0]["content"], &content); err != nil {
		t.Fatalf("content not an array: %v", err)
	}
	if _, ok := content[0]["cache_control"]; ok {
		t.Errorf("cache_control wrongly on first content block")
	}
	if _, ok := content[len(content)-1]["cache_control"]; !ok {
		t.Errorf("cache_control missing on last content block: %s", msgs[0]["content"])
	}
}

func TestAnthropicInjectTTL(t *testing.T) {
	raw := []byte(`{"model":"m","system":"s","messages":[]}`)

	// Default (empty ttl): a bare {"type":"ephemeral"} with no ttl key.
	out := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 1)
	cc := lastBlockCacheControl(t, decodeAnthropicRoot(t, out)["system"])
	if _, hasTTL := cc["ttl"]; hasTTL {
		t.Errorf("empty ttl should emit no ttl key, got %v", cc)
	}

	// Explicit ttl is carried through.
	ad := NewAnthropic("")
	ad.SetCacheControlTTL("1h")
	out = ad.InjectPrefixCache(&CanonicalRequest{Raw: raw}, 1)
	cc = lastBlockCacheControl(t, decodeAnthropicRoot(t, out)["system"])
	if cc["ttl"] != "1h" {
		t.Errorf("ttl = %v, want 1h", cc["ttl"])
	}
}

// TestAnthropicInjectPreservesUnmodeledFields proves the raw-JSON approach keeps
// fields the typed anRequest struct would drop — including a client-supplied
// cache_control on an UNTOUCHED block and an entirely unmodeled top-level field.
func TestAnthropicInjectPreservesUnmodeledFields(t *testing.T) {
	raw := []byte(`{"model":"m","metadata":{"user_id":"u1"},"tools":[{"name":"t","cache_control":{"type":"ephemeral"}}],"system":[{"type":"text","text":"s"}],"messages":[]}`)
	out := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 5)

	root := decodeAnthropicRoot(t, out)
	if string(root["metadata"]) != `{"user_id":"u1"}` {
		t.Errorf("unmodeled metadata field dropped/mutated: %s", root["metadata"])
	}
	// The client's pre-existing cache_control on the tool survives.
	var tools []map[string]json.RawMessage
	if err := json.Unmarshal(root["tools"], &tools); err != nil {
		t.Fatalf("tools dropped: %v", err)
	}
	if _, ok := tools[0]["cache_control"]; !ok {
		t.Errorf("client cache_control on tool was dropped: %s", root["tools"])
	}
	// And our marker landed on the system block.
	if lastBlockCacheControl(t, root["system"]) == nil {
		t.Errorf("our cache_control marker missing from system")
	}
}

// TestAnthropicInjectFailSafe: malformed JSON, and a body with no markable field,
// both forward the original bytes unchanged rather than corrupting the request.
func TestAnthropicInjectFailSafe(t *testing.T) {
	bad := []byte(`{not valid json`)
	if got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: bad}, 3); string(got) != string(bad) {
		t.Errorf("malformed JSON must forward unchanged, got %s", got)
	}
	// Valid JSON but nothing to mark (no system, empty messages) -> unchanged.
	none := []byte(`{"model":"m","messages":[]}`)
	if got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: none}, 3); string(got) != string(none) {
		t.Errorf("no markable field must forward unchanged, got %s", got)
	}
}

// TestAnthropicInjectNullArrayElementDoesNotPanic: a JSON null as the last block
// of a system/content array must NOT panic (nil-map assignment) — it falls
// through, leaving the body unchanged. Regression for the M16 review blocker.
func TestAnthropicInjectNullArrayElementDoesNotPanic(t *testing.T) {
	// null last system block, and no other markable field -> unchanged, no panic.
	sysNull := []byte(`{"model":"m","system":[{"type":"text","text":"a"},null],"messages":[]}`)
	if got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: sysNull}, 9); string(got) != string(sysNull) {
		t.Errorf("null last system block must forward unchanged, got %s", got)
	}
	// null last content block in the first message, no system -> unchanged.
	msgNull := []byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"x"},null]}]}`)
	if got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: msgNull}, 9); string(got) != string(msgNull) {
		t.Errorf("null last content block must forward unchanged, got %s", got)
	}
}

// TestAnthropicInjectRespectsBreakpointCap: with 4 client markers already present
// (2 tools + 2 system), the injector must NOT add a 5th (which Anthropic 400s).
func TestAnthropicInjectRespectsBreakpointCap(t *testing.T) {
	raw := []byte(`{"model":"m",` +
		`"tools":[{"name":"t1","cache_control":{"type":"ephemeral"}},{"name":"t2","cache_control":{"type":"ephemeral"}}],` +
		`"system":[{"type":"text","text":"s0","cache_control":{"type":"ephemeral"}},{"type":"text","text":"s1","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[{"role":"user","content":"hi"}]}`)
	got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 20)
	if string(got) != string(raw) {
		t.Errorf("at 4 breakpoints the injector must no-op, got a modified body:\n%s", got)
	}
	// Three existing markers leaves room for exactly one more.
	raw3 := []byte(`{"model":"m",` +
		`"tools":[{"name":"t1","cache_control":{"type":"ephemeral"}},{"name":"t2","cache_control":{"type":"ephemeral"}}],` +
		`"system":[{"type":"text","text":"s0","cache_control":{"type":"ephemeral"}},{"type":"text","text":"s1"}],` +
		`"messages":[]}`)
	got3 := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw3}, 20)
	root := decodeAnthropicRoot(t, got3)
	if cnt := countAnthropicBreakpoints(root); cnt != 4 {
		t.Errorf("with room for one more, total breakpoints = %d, want 4", cnt)
	}
}

// TestAnthropicInjectDoesNotClobberClientMarker: when the target (last) block
// already carries a client cache_control, the injector must leave it untouched
// (preserving its ttl) and fall through rather than overwrite it.
func TestAnthropicInjectDoesNotClobberClientMarker(t *testing.T) {
	// Last system block already marked with ttl:1h; the injector (ttl="") must NOT
	// downgrade it. It falls through to the first message content instead.
	raw := []byte(`{"model":"m","system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral","ttl":"1h"}}],"messages":[{"role":"user","content":"a stable user preamble"}]}`)
	got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 20)

	root := decodeAnthropicRoot(t, got)
	var sys []map[string]json.RawMessage
	_ = json.Unmarshal(root["system"], &sys)
	var cc map[string]any
	_ = json.Unmarshal(sys[0]["cache_control"], &cc)
	if cc["ttl"] != "1h" {
		t.Errorf("client's ttl:1h on the system block was clobbered: %v", cc)
	}
	// The marker fell through to the first message content.
	var msgs []map[string]json.RawMessage
	_ = json.Unmarshal(root["messages"], &msgs)
	if lastBlockCacheControl(t, msgs[0]["content"]) == nil {
		t.Errorf("injection should have fallen through to the first message content: %s", root["messages"])
	}
}

// TestAnthropicInjectSkipsNonCacheableBlockType: a thinking block (which the API
// rejects cache_control on) as the last block must be skipped (fall through).
func TestAnthropicInjectSkipsNonCacheableBlockType(t *testing.T) {
	// First (and only) message ends in a thinking block; no system. The thinking
	// block must NOT be marked -> body unchanged.
	raw := []byte(`{"model":"m","messages":[{"role":"assistant","content":[{"type":"text","text":"x"},{"type":"thinking","thinking":"...","signature":"s"}]}]}`)
	got := NewAnthropic("").InjectPrefixCache(&CanonicalRequest{Raw: raw}, 20)
	if string(got) != string(raw) {
		t.Errorf("a thinking last-block must not be marked (API forbids it):\n%s", got)
	}
}
