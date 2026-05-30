package config

import "fmt"

// Warnings returns human-readable notices for config that advertises a
// capability the running binary does not actually provide (M13). It is pure and
// log-only — never an error — so a misconfiguration is surfaced loudly at boot
// rather than failing silently. embedderName is the active embedder's kind (e.g.
// "bag" for the lexical baseline).
func Warnings(cfg Config, embedderName string) []string {
	var w []string
	if cfg.Embedder.Path != "" && embedderName == "bag" {
		w = append(w, fmt.Sprintf(
			"embedder.path=%q is set but no real embedder is built; the lexical bag baseline is in use (ONNX MiniLM is roadmap)",
			cfg.Embedder.Path))
	}
	if cfg.Embedder.Model != "" && embedderName == "bag" {
		w = append(w, fmt.Sprintf(
			"embedder.model=%q is advisory only; the bag baseline ignores it", cfg.Embedder.Model))
	}
	if cfg.Cost.PricesPath == "" && cfg.Cost.Refresh.D() > 0 {
		w = append(w, "cost.refresh is set but cost.prices_path is empty; there is nothing to refresh")
	}
	// routes.prefix.mode=live is now a working mode (M16): on a confirmed prefix the
	// Anthropic adapter injects a native cache_control breakpoint, while OpenAI and
	// Gemini prefix caching is AUTOMATIC upstream, so their adapters inject nothing
	// (the prefix_confirmed >> prefix_injected metric gap is expected, not a bug).
	// Explicit Gemini cachedContent (gemini_min_explicit_tokens) is a roadmap item —
	// warn if the operator set the explicit threshold expecting it to act today.
	if cfg.Routes.Prefix.Mode == ModeLive && cfg.Routes.Prefix.GeminiMinExplicit > 0 {
		w = append(w, "routes.prefix.gemini_min_explicit_tokens is set but explicit Gemini cachedContent injection is not built; this binary relies on Gemini's automatic implicit prefix caching instead")
	}
	return w
}
