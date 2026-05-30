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
			// Enabling the explicit Gemini cachedContent lane (M23) without live mode
			// warns it will not inject (it only acts on a confirmed prefix in live mode).
			name: "gemini explicit cache enabled but prefix not live",
			mutate: func(c *Config) {
				c.Embedder.Path = ""
				c.Embedder.Model = ""
				c.Cost.PricesPath = "x.json"
				c.Routes.Prefix.Mode = ModeShadow
				c.Routes.Prefix.GeminiExplicitCache = true
			},
			embedder: "bag",
			want:     "gemini_explicit_cache",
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
