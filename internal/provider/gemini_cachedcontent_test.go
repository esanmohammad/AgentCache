package provider

import (
	"encoding/json"
	"testing"
)

// TestBuildCachedContent: only the stable prefix (systemInstruction + tools) is
// cached, never the per-request contents; the model is normalized to models/<id>;
// and an already-explicitly-cached request is not re-cached.
func TestBuildCachedContent(t *testing.T) {
	a := NewGemini("")

	raw := []byte(`{"systemInstruction":{"parts":[{"text":"you are helpful"}]},` +
		`"tools":[{"functionDeclarations":[{"name":"lookup"}]}],` +
		`"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`)
	body, ok := a.BuildCachedContent(raw, "gemini-3-flash", "3600s")
	if !ok {
		t.Fatal("BuildCachedContent ok=false, want true (system + tools present)")
	}
	var cc map[string]any
	if err := json.Unmarshal(body, &cc); err != nil {
		t.Fatalf("create body not valid JSON: %v", err)
	}
	if cc["model"] != "models/gemini-3-flash" {
		t.Errorf("model = %v, want models/gemini-3-flash", cc["model"])
	}
	if _, ok := cc["systemInstruction"]; !ok {
		t.Error("create body dropped the systemInstruction")
	}
	if _, ok := cc["tools"]; !ok {
		t.Error("create body dropped the tools")
	}
	if cc["ttl"] != "3600s" {
		t.Errorf("ttl = %v, want 3600s", cc["ttl"])
	}
	if _, ok := cc["contents"]; ok {
		t.Errorf("create body must NOT contain per-request contents: %s", body)
	}

	// Nothing cacheable (no system, no tools).
	if _, ok := a.BuildCachedContent([]byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`), "m", "3600s"); ok {
		t.Error("BuildCachedContent should be ok=false with no system + no tools")
	}
	// Already references a cachedContent resource -> never re-cache.
	if _, ok := a.BuildCachedContent([]byte(`{"cachedContent":"cachedContents/x","systemInstruction":{"parts":[{"text":"s"}]}}`), "m", "3600s"); ok {
		t.Error("BuildCachedContent must not re-cache a request that already uses explicit caching")
	}
}

// TestInjectCachedContent: referencing a resource sets cachedContent and STRIPS the
// system + tools it now provides, while keeping contents + generationConfig intact.
func TestInjectCachedContent(t *testing.T) {
	a := NewGemini("")
	raw := []byte(`{"systemInstruction":{"parts":[{"text":"sys"}]},` +
		`"tools":[{"functionDeclarations":[{"name":"f"}]}],` +
		`"contents":[{"role":"user","parts":[{"text":"q"}]}],` +
		`"generationConfig":{"temperature":0.2}}`)
	out, err := a.InjectCachedContent(raw, "cachedContents/abc")
	if err != nil {
		t.Fatalf("InjectCachedContent: %v", err)
	}
	var wire gemRequest
	if err := json.Unmarshal(out, &wire); err != nil {
		t.Fatalf("rewritten body invalid: %v", err)
	}
	if wire.CachedContent != "cachedContents/abc" {
		t.Errorf("cachedContent = %q, want cachedContents/abc", wire.CachedContent)
	}
	if wire.SystemInstruction != nil {
		t.Error("systemInstruction must be stripped (now supplied by the resource)")
	}
	if len(wire.Tools) != 0 {
		t.Error("tools must be stripped (now supplied by the resource)")
	}
	if len(wire.Contents) != 1 {
		t.Errorf("contents must be preserved, got %d", len(wire.Contents))
	}
	if wire.GenerationConfig == nil {
		t.Error("generationConfig must be preserved")
	}

	// Empty resource name -> unchanged.
	if same, _ := a.InjectCachedContent(raw, ""); string(same) != string(raw) {
		t.Error("InjectCachedContent with empty name must return the body unchanged")
	}
}

// TestInjectCachedContentPreservesUnknownFields is the load-bearing correctness
// check: the typed gemRequest does NOT model every Gemini field (safetySettings,
// toolConfig, …), so InjectCachedContent must edit a field map rather than
// round-trip the struct — otherwise it would silently DROP those fields from the
// OUTBOUND request, changing its semantics (e.g. removing safety settings).
func TestInjectCachedContentPreservesUnknownFields(t *testing.T) {
	a := NewGemini("")
	raw := []byte(`{"systemInstruction":{"parts":[{"text":"s"}]},` +
		`"tools":[{"functionDeclarations":[{"name":"f"}]}],` +
		`"contents":[{"role":"user","parts":[{"text":"q"}]}],` +
		`"safetySettings":[{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"}],` +
		`"toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}}`)
	out, err := a.InjectCachedContent(raw, "cachedContents/abc")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(out, &m); err != nil {
		t.Fatalf("rewritten body invalid: %v", err)
	}
	if _, ok := m["safetySettings"]; !ok {
		t.Error("safetySettings was DROPPED from the outbound body (struct round-trip bug)")
	}
	if _, ok := m["toolConfig"]; !ok {
		t.Error("toolConfig was DROPPED from the outbound body (struct round-trip bug)")
	}
	if _, ok := m["systemInstruction"]; ok {
		t.Error("systemInstruction must be stripped")
	}
	if _, ok := m["tools"]; ok {
		t.Error("tools must be stripped")
	}
	if m["cachedContent"] != "cachedContents/abc" {
		t.Errorf("cachedContent = %v, want cachedContents/abc", m["cachedContent"])
	}
}

// TestBuildCachedContentEmptySystem: a null/empty systemInstruction (and no tools)
// is not cacheable.
func TestBuildCachedContentEmptySystem(t *testing.T) {
	a := NewGemini("")
	for _, raw := range []string{
		`{"systemInstruction":null,"contents":[{"role":"user","parts":[{"text":"q"}]}]}`,
		`{"tools":[],"contents":[{"role":"user","parts":[{"text":"q"}]}]}`,
	} {
		if _, ok := a.BuildCachedContent([]byte(raw), "m", "3600s"); ok {
			t.Errorf("BuildCachedContent should be ok=false for empty system/tools: %s", raw)
		}
	}
}

// TestCachedContentsURL: the create endpoint is derived from the upstream base.
func TestCachedContentsURL(t *testing.T) {
	if got := NewGemini("https://gen.example.com").CachedContentsURL(); got != "https://gen.example.com/v1beta/cachedContents" {
		t.Errorf("CachedContentsURL = %q", got)
	}
}

// TestInjectCachedContentKeyingUnaffected: the canonical request used for keying is
// parsed from the ORIGINAL body, so injecting a cachedContent reference into the
// outbound body must not change how the original parses (the handler keys on req,
// never on the injected body). This guards the cache-key invariant.
func TestInjectCachedContentKeyingUnaffected(t *testing.T) {
	a := NewGemini("")
	raw := []byte(`{"systemInstruction":{"parts":[{"text":"sys"}]},"contents":[{"role":"user","parts":[{"text":"q"}]}]}`)
	before, err := a.ParseRequest(raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.InjectCachedContent(raw, "cachedContents/abc"); err != nil {
		t.Fatal(err)
	}
	// raw is untouched by InjectCachedContent (it unmarshals into a fresh struct),
	// so re-parsing the same bytes yields an identical canonical request.
	after, err := a.ParseRequest(raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(before.System) != len(after.System) || len(before.Messages) != len(after.Messages) {
		t.Error("InjectCachedContent mutated the original request bytes (keying would break)")
	}
}
