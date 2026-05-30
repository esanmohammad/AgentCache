package config

import (
	"strings"
	"testing"
	"time"
)

func TestWarnings(t *testing.T) {
	tests := []struct {
		name     string
		mutate   func(*Config)
		embedder string
		want     string // substring expected in some warning; "" = expect none
	}{
		{
			name:     "onnx path with bag embedder",
			mutate:   func(c *Config) { c.Embedder.Path = "./models/minilm.onnx" },
			embedder: "bag",
			want:     "embedder.path",
		},
		{
			name:     "refresh set but no prices path",
			mutate:   func(c *Config) { c.Cost.PricesPath = ""; c.Cost.Refresh = Duration(time.Hour) },
			embedder: "bag",
			want:     "cost.refresh",
		},
		{
			// Prefix-live is a working mode now (M16: Anthropic cache_control is
			// injected). The only remaining prefix warning is for EXPLICIT Gemini
			// cachedContent, which is not built — and Default() sets the threshold.
			name:     "prefix live with gemini explicit threshold warns it is not built",
			mutate:   func(c *Config) { c.Routes.Prefix.Mode = ModeLive },
			embedder: "bag",
			want:     "gemini_min_explicit_tokens",
		},
		{
			// Prefix-live WITHOUT the explicit Gemini threshold is clean — Anthropic
			// injection + automatic OpenAI/Gemini caching need no warning.
			name: "prefix live without gemini explicit is clean",
			mutate: func(c *Config) {
				c.Embedder.Path = ""
				c.Embedder.Model = ""
				c.Cost.PricesPath = "x.json"
				c.Routes.Prefix.Mode = ModeLive
				c.Routes.Prefix.GeminiMinExplicit = 0
			},
			embedder: "bag",
			want:     "",
		},
		{
			name: "clean config yields no warnings",
			mutate: func(c *Config) {
				c.Embedder.Path = ""
				c.Embedder.Model = ""
				c.Cost.PricesPath = "x.json"
				c.Cost.Refresh = Duration(time.Hour)
				c.Routes.Prefix.Mode = ModeOff
			},
			embedder: "bag",
			want:     "",
		},
		{
			name: "real embedder silences the bag warnings",
			mutate: func(c *Config) {
				c.Embedder.Path = "./models/minilm.onnx"
				c.Routes.Prefix.Mode = ModeOff
				c.Cost.PricesPath = "x"
			},
			embedder: "onnx",
			want:     "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := Default()
			tt.mutate(&c)
			got := Warnings(c, tt.embedder)
			if tt.want == "" {
				if len(got) != 0 {
					t.Fatalf("want no warnings, got %v", got)
				}
				return
			}
			joined := strings.Join(got, "\n")
			if !strings.Contains(joined, tt.want) {
				t.Fatalf("warnings %v do not contain %q", got, tt.want)
			}
		})
	}
}
