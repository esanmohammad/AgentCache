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
	if cfg.Routes.Prefix.Mode == ModeLive {
		w = append(w, "routes.prefix.mode=live but the prefix lane is detection-only today; native-cache injection (cache_control / cachedContent) is roadmap")
	}
	return w
}
