// Package keying derives deterministic cache keys from a CanonicalRequest.
// The keying canonical form (PLAN.md §4): reasoning blocks stripped (Pattern 4),
// tool Input and Tool.Schema JCS-canonicalized, tenant prepended, deterministic
// JSON -> SHA-256.
package keying

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"

	"agentcache/internal/cache/jcs"
	"agentcache/internal/provider"
)

// RawHash returns the hex SHA-256 of the JCS-canonicalized raw request body.
//
// This is the EXACT-tier key (coalescing + tool path). Unlike CanonicalHash it
// captures EVERY field of the request — including provider-specific knobs the
// canonical model does not yet represent (e.g. Gemini responseSchema/toolConfig,
// Responses nested config) — so two semantically distinct requests can never
// collide into a false cache hit. JCS canonicalization still absorbs JSON
// key-ordering and insignificant-whitespace differences. It falls back to
// CanonicalHash when the raw body is absent (synthetic requests) or is not
// JSON-canonicalizable.
func RawHash(req *provider.CanonicalRequest) (string, error) {
	if len(req.Raw) == 0 {
		return CanonicalHash(req)
	}
	canon, err := jcs.Canonicalize(req.Raw)
	if err != nil {
		return CanonicalHash(req)
	}
	sum := sha256.Sum256(canon)
	return hex.EncodeToString(sum[:]), nil
}

// ToolSetHash returns a stable hex SHA-256 over the SET of tools available to a
// request — each tool's name plus its JCS-canonicalized JSON-Schema — order
// independent (tools are sorted by name first). It is the Pattern 5 tool-set
// fingerprint (PLAN.md §10): a tool-selection decision is only valid for the
// exact set of tools the model could choose from, so the semantic cache
// namespaces tool-bearing requests by this hash. Two otherwise-identical goals
// offered different tools therefore never share a cached decision — the
// structural guard against serving a tool the caller cannot invoke.
//
// A request with no tools returns the empty-set hash (a fixed constant), so
// tool-less traffic all shares one namespace exactly as before.
func ToolSetHash(req *provider.CanonicalRequest) string {
	type nt struct{ name, schema string }
	items := make([]nt, 0, len(req.Tools))
	for _, t := range req.Tools {
		schema := ""
		if len(t.Schema) > 0 {
			if cs, err := jcs.Canonicalize(t.Schema); err == nil {
				schema = string(cs)
			} else {
				schema = string(t.Schema)
			}
		}
		items = append(items, nt{name: t.Name, schema: schema})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].name != items[j].name {
			return items[i].name < items[j].name
		}
		return items[i].schema < items[j].schema
	})
	// Hash a LENGTH-PREFIXED encoding of the raw name + canonical-schema bytes — NOT
	// json.Marshal, which lossily replaces invalid UTF-8 with U+FFFD and would collide
	// two distinct (invalid-UTF-8) tool names onto one fingerprint. Length-prefixing
	// every field (and the set size) keeps the digest injective over the tool SET for
	// ANY byte content, honoring the keying invariant unconditionally (found by
	// FuzzNsKeyIsolation). The leading count fixes the empty-set hash to a stable
	// constant. fmt %s writes raw bytes verbatim (no UTF-8 coercion).
	h := sha256.New()
	fmt.Fprintf(h, "%d:", len(items))
	for _, it := range items {
		fmt.Fprintf(h, "%d:%s%d:%s", len(it.name), it.name, len(it.schema), it.schema)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// ExactKey is the isolation-salted exact key: the length-prefixed (tenant,
// provider, model) tuple joined with the body RawHash. It is what in-flight
// coalescing (and any other exact-equality keyed structure) must use instead of
// the bare RawHash, because RawHash hashes ONLY the request body — which omits
// the tenant entirely and, for providers that carry the model in the URL path
// (Gemini), omits the model too. Keying on the body alone would let two tenants
// (or two models) with identical bodies share one in-flight upstream call,
// violating tenant/model isolation. Length-prefixing keeps the join injective
// regardless of which bytes appear in the (client-controlled) model.
func ExactKey(req *provider.CanonicalRequest) (string, error) {
	hash, err := RawHash(req)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%d:%s%d:%s%d:%s#%s",
		len(req.Tenant), req.Tenant,
		len(req.Provider), req.Provider,
		len(req.Model), req.Model,
		hash), nil
}

// CanonicalHash returns the hex SHA-256 of the keying canonical form of req.
// It strips reasoning and JCS-canonicalizes tool inputs (the semantic-tier and
// fallback key). For the exact tier prefer RawHash.
func CanonicalHash(req *provider.CanonicalRequest) (string, error) {
	form, err := canonicalForm(req)
	if err != nil {
		return "", err
	}
	b, err := json.Marshal(form)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// keyForm is the deterministic projection used for hashing. Field order is
// fixed by the struct, so json.Marshal is deterministic.
type keyForm struct {
	Tenant   string             `json:"tenant"`
	Provider provider.Provider  `json:"provider"`
	Model    string             `json:"model"`
	System   []provider.Block   `json:"system,omitempty"`
	Messages []provider.Message `json:"messages"`
	Tools    []provider.Tool    `json:"tools,omitempty"`
	Params   provider.Params    `json:"params"`
}

func canonicalForm(req *provider.CanonicalRequest) (keyForm, error) {
	kf := keyForm{
		Tenant:   req.Tenant,
		Provider: req.Provider,
		Model:    req.Model,
		System:   cleanBlocks(req.System),
		Params:   req.Params,
	}
	msgs := make([]provider.Message, 0, len(req.Messages))
	for _, m := range req.Messages {
		blocks := cleanBlocks(m.Content)
		if blocks == nil {
			blocks = []provider.Block{}
		}
		msgs = append(msgs, provider.Message{Role: m.Role, Content: blocks})
	}
	kf.Messages = msgs

	if len(req.Tools) > 0 {
		tools := make([]provider.Tool, 0, len(req.Tools))
		for _, t := range req.Tools {
			ct := provider.Tool{Name: t.Name, Description: t.Description}
			if len(t.Schema) > 0 {
				cs, err := jcs.Canonicalize(t.Schema)
				if err != nil {
					return kf, err
				}
				ct.Schema = cs
			}
			tools = append(tools, ct)
		}
		kf.Tools = tools
	}
	return kf, nil
}

// cleanBlocks drops reasoning blocks and JCS-canonicalizes tool inputs.
func cleanBlocks(in []provider.Block) []provider.Block {
	if len(in) == 0 {
		return nil
	}
	out := make([]provider.Block, 0, len(in))
	for _, b := range in {
		if b.Kind == provider.BlockReasoning {
			continue // Pattern 4: reasoning is not part of the key
		}
		if len(b.Input) > 0 {
			if cs, err := jcs.Canonicalize(b.Input); err == nil {
				b.Input = cs
			}
		}
		out = append(out, b)
	}
	return out
}
