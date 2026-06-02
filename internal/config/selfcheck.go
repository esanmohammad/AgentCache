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
	// The remote backend (M14) is the only one that calls embedder.endpoint; if it is
	// set under any other embedder it is silently ignored, which is worth surfacing.
	if cfg.Embedder.Endpoint != "" && embedderName != string(EmbedderRemote) {
		w = append(w, fmt.Sprintf(
			"embedder.endpoint=%q is set but the active embedder is %q, not %q; the endpoint is ignored",
			cfg.Embedder.Endpoint, embedderName, EmbedderRemote))
	}
	if cfg.Cost.PricesPath == "" && cfg.Cost.Refresh.D() > 0 {
		w = append(w, "cost.refresh is set but cost.prices_path is empty; there is nothing to refresh")
	}
	// routes.prefix.mode=live is a working mode (M16): on a confirmed prefix the
	// Anthropic adapter injects a native cache_control breakpoint, while OpenAI and
	// Gemini IMPLICIT prefix caching is AUTOMATIC upstream, so their adapters inject
	// nothing (the prefix_confirmed >> prefix_injected metric gap is expected). Gemini
	// EXPLICIT cachedContent (M23) IS built, but is opt-in via gemini_explicit_cache
	// (billable + outbound calls) and only acts in live mode.
	if cfg.Routes.Prefix.GeminiExplicitCache && cfg.Routes.Prefix.Mode != ModeLive {
		w = append(w, "routes.prefix.gemini_explicit_cache is set but routes.prefix.mode is not live; the explicit Gemini cachedContent lane only injects when the prefix route is live")
	}
	// gemini_min_explicit_tokens is advisory (a sizing hint); it acts only when
	// gemini_explicit_cache is also set, and Default() ships a value — so no warning
	// for it (it would fire on every default boot).
	return w
}
