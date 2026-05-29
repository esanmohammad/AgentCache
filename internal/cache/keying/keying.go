// Package keying derives deterministic cache keys from a CanonicalRequest.
// The keying canonical form (PLAN.md §4): reasoning blocks stripped (Pattern 4),
// tool Input and Tool.Schema JCS-canonicalized, tenant prepended, deterministic
// JSON -> SHA-256.
package keying

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"

	"agentcache/internal/cache/jcs"
	"agentcache/internal/provider"
)

// CanonicalHash returns the hex SHA-256 of the keying canonical form of req.
// It is the key used for in-flight coalescing and as a building block for
// exact-match paths.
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
