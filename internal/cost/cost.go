// Package cost estimates the dollar value of cache hits (PLAN.md §15). Prices are
// loaded from a LiteLLM-format model_prices JSON and reloaded on the configured
// interval via RefreshLoop (fail-safe: a bad reload keeps the prior prices), and
// seeded with the table verified in PLAN.md §0a so the proxy reports useful
// numbers out of the box. Never hardcode prices in adapters — they live here.
package cost

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"sync"
	"time"

	"agentcache/internal/provider"
)

// Price holds per-TOKEN costs in USD for one model. The seed table and the
// LiteLLM file are both per-token (LiteLLM's *_cost_per_token fields); the §0a
// per-million figures are divided by 1e6 when seeding.
type Price struct {
	InputPerToken      float64
	OutputPerToken     float64
	CacheReadPerToken  float64
	CacheWritePerToken float64
}

// Engine resolves model prices and computes savings. Safe for concurrent use.
type Engine struct {
	mu     sync.RWMutex
	prices map[string]Price
}

// perM converts a per-million-token price to per-token.
func perM(v float64) float64 { return v / 1e6 }

// seed is the §0a fallback table (May 2026 verified, per-million USD). It is the
// last resort when no prices file is loaded or a model is absent from it.
func seed() map[string]Price {
	return map[string]Price{
		// Anthropic (PLAN §0a): Opus 4.8/4.7 $5/$25, Sonnet 4.6 $3/$15, Haiku 4.5 $1/$5.
		"claude-opus-4-8":   {InputPerToken: perM(5), OutputPerToken: perM(25)},
		"claude-opus-4-7":   {InputPerToken: perM(5), OutputPerToken: perM(25)},
		"claude-sonnet-4-6": {InputPerToken: perM(3), OutputPerToken: perM(15)},
		"claude-haiku-4-5":  {InputPerToken: perM(1), OutputPerToken: perM(5)},
		// OpenAI (representative LiteLLM values).
		"gpt-4o":      {InputPerToken: perM(2.5), OutputPerToken: perM(10)},
		"gpt-4o-mini": {InputPerToken: perM(0.15), OutputPerToken: perM(0.6)},
		"gpt-5":       {InputPerToken: perM(1.25), OutputPerToken: perM(10)},
		// Gemini tier (representative).
		"gemini-3-flash":         {InputPerToken: perM(0.075), OutputPerToken: perM(0.3)},
		"gemini-3.1-pro-preview": {InputPerToken: perM(1.25), OutputPerToken: perM(5)},
		"gemini-2.5-flash":       {InputPerToken: perM(0.3), OutputPerToken: perM(2.5)},
		"gemini-2.0-flash":       {InputPerToken: perM(0.1), OutputPerToken: perM(0.4)},
		// OpenCode Zen (OpenAI-compatible) open models — representative per-token
		// equivalents (the Go subscription is flat-rate; these let $-saved render).
		"kimi-k2.6":         {InputPerToken: perM(0.15), OutputPerToken: perM(2.5)},
		"glm-5.1":           {InputPerToken: perM(0.15), OutputPerToken: perM(2.0)},
		"qwen3.6-plus":      {InputPerToken: perM(0.1), OutputPerToken: perM(1.0)},
		"deepseek-v4-flash": {InputPerToken: perM(0.1), OutputPerToken: perM(1.0)},
	}
}

// NewEngine returns an engine seeded with the §0a fallback table.
func NewEngine() *Engine {
	return &Engine{prices: seed()}
}

// liteLLMEntry is the subset of the LiteLLM model_prices_and_context_window.json
// schema this engine consumes.
type liteLLMEntry struct {
	InputCostPerToken           *float64 `json:"input_cost_per_token"`
	OutputCostPerToken          *float64 `json:"output_cost_per_token"`
	CacheReadInputTokenCost     *float64 `json:"cache_read_input_token_cost"`
	CacheCreationInputTokenCost *float64 `json:"cache_creation_input_token_cost"`
}

// parseFile reads and decodes a LiteLLM-format JSON price file into a price map
// WITHOUT touching the live table. Parsing into a temp map first is what makes a
// refresh fail-safe: a bad/partial file never clobbers good prices. A
// "sample_spec" key (LiteLLM ships one) and entries without an input cost are
// skipped. Already-per-token values are used as-is.
func (e *Engine) parseFile(path string) (map[string]Price, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cost: read prices %q: %w", path, err)
	}
	var raw map[string]liteLLMEntry
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, fmt.Errorf("cost: parse prices %q: %w", path, err)
	}
	out := make(map[string]Price, len(raw))
	for model, ent := range raw {
		if model == "sample_spec" || ent.InputCostPerToken == nil {
			continue
		}
		p := Price{InputPerToken: *ent.InputCostPerToken}
		if ent.OutputCostPerToken != nil {
			p.OutputPerToken = *ent.OutputCostPerToken
		}
		if ent.CacheReadInputTokenCost != nil {
			p.CacheReadPerToken = *ent.CacheReadInputTokenCost
		}
		if ent.CacheCreationInputTokenCost != nil {
			p.CacheWritePerToken = *ent.CacheCreationInputTokenCost
		}
		out[model] = p
	}
	return out, nil
}

// overlay merges parsed prices into the live table under the lock; entries in m
// win, models only in the seed table are retained.
func (e *Engine) overlay(m map[string]Price) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for model, p := range m {
		e.prices[model] = p
	}
}

// LoadFile overlays prices from a LiteLLM-format JSON file onto the seed table.
func (e *Engine) LoadFile(path string) error {
	m, err := e.parseFile(path)
	if err != nil {
		return err
	}
	e.overlay(m)
	return nil
}

// RefreshLoop reloads prices from path every `every` until ctx is cancelled,
// keeping the proxy's $-saved figures current without a restart. It is fail-safe:
// a tick that cannot parse the file logs via onErr and leaves the live prices
// untouched (parse into a temp map, overlay only on success). A path of "" or a
// non-positive interval starts no goroutine. Call once at boot with the
// process-lifetime context.
func (e *Engine) RefreshLoop(ctx context.Context, path string, every time.Duration, onErr func(error), onOK func()) {
	if path == "" || every <= 0 {
		return
	}
	go func() {
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				m, err := e.parseFile(path)
				if err != nil {
					if onErr != nil {
						onErr(err)
					}
					continue
				}
				e.overlay(m)
				if onOK != nil {
					onOK()
				}
			}
		}
	}()
}

// versionSuffix matches a trailing date/version qualifier that providers append
// to a base model id (e.g. "-2024-08-06", "-20241022", "-latest", "-preview").
var versionSuffix = regexp.MustCompile(`-(\d{4}-\d{2}-\d{2}|\d{8}|latest|preview)$`)

// Price returns the price for model. It tries the exact id first, then a base
// form with a trailing date/version suffix stripped — providers return versioned
// ids (gpt-4o-2024-08-06, claude-opus-4-8-20260101) that would otherwise never
// match the bare aliases in the seed table. ok=false when still unknown.
func (e *Engine) Price(model string) (Price, bool) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if p, ok := e.prices[model]; ok {
		return p, true
	}
	if base := versionSuffix.ReplaceAllString(model, ""); base != model {
		if p, ok := e.prices[base]; ok {
			return p, true
		}
	}
	return Price{}, false
}

// SavedUSD estimates the dollar cost a cache hit avoided. A served-from-cache
// request makes NO upstream call, so the saving is the full price the client
// would have paid for that call: input tokens × input price + output tokens ×
// output price (the gross avoided cost). The per-model cache-read/write prices
// are parsed and retained for a future refinement that would net out the
// provider's own prompt-cache discount on the avoided call; this estimate
// intentionally reports the gross figure. Returns 0 for an unknown model (no
// estimate rather than a wrong one).
func (e *Engine) SavedUSD(model string, u provider.Usage) float64 {
	p, ok := e.Price(model)
	if !ok {
		return 0
	}
	return float64(u.InputTokens)*p.InputPerToken + float64(u.OutputTokens)*p.OutputPerToken
}

// SavedTokens is the token count a cache hit avoided sending/receiving upstream.
func SavedTokens(u provider.Usage) int { return u.InputTokens + u.OutputTokens }
